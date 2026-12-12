"""Phase 1 workflow for the house sales dataset supplied in archive.zip."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "archive.zip"
ARTIFACTS = ROOT / "artifacts"
MODELS = ROOT / "models"
TARGET = "price"
RANDOM_STATE = 42
TEST_SIZE = 0.20

# `street` is an almost unique address field, so it is excluded to avoid a
# high-cardinality memorization feature. `country` is constant in this file.
DROP_FEATURES = ["street", "country", "date"]
NUMERIC_FEATURES = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "waterfront", "view", "condition", "sqft_above", "sqft_basement",
    "yr_built", "yr_renovated", "sale_year", "sale_month",
]
CATEGORICAL_FEATURES = ["city", "statezip"]


def load_dataset(archive_path: str | Path = ARCHIVE) -> pd.DataFrame:
    """Read data.csv from the supplied zip without unpacking the archive."""
    archive_path = Path(archive_path)
    if not archive_path.exists():
        raise FileNotFoundError(f"Dataset archive not found: {archive_path}")
    with zipfile.ZipFile(archive_path) as archive:
        if "data.csv" not in archive.namelist():
            raise ValueError(f"Expected data.csv in {archive_path}; found {archive.namelist()}")
        frame = pd.read_csv(archive.open("data.csv"))
    required = {TARGET, *NUMERIC_FEATURES[:12], *CATEGORICAL_FEATURES, "date"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    return frame


def inspect_dataset(frame: pd.DataFrame, output_dir: str | Path = ARTIFACTS) -> dict:
    """Print a compact data audit and save target/feature inspection plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sale_date = pd.to_datetime(frame["date"], errors="coerce")
    report = {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "duplicate_rows": int(frame.duplicated().sum()),
        "missing_cells": int(frame.isna().sum().sum()),
        "nonpositive_prices": int((frame[TARGET] <= 0).sum()),
        "date_parse_failures": int(sale_date.isna().sum()),
        "constant_columns": [c for c in frame.columns if frame[c].nunique(dropna=False) <= 1],
        "target_skew": float(frame[TARGET].skew()),
    }
    print(f"Shape: {frame.shape[0]:,} rows x {frame.shape[1]:,} columns")
    print(f"Duplicate rows: {report['duplicate_rows']}; missing cells: {report['missing_cells']}")
    print(f"Rows with nonpositive price (excluded from log-target modeling): {report['nonpositive_prices']}")
    print(f"Target summary:\n{frame[TARGET].describe().to_string()}")
    print(f"Target skew: {report['target_skew']:.3f}")
    print(f"Feature types:\n{frame.dtypes.value_counts().to_string()}")
    print(f"Constant columns: {report['constant_columns']}")

    positive_prices = frame.loc[frame[TARGET] > 0, TARGET]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    positive_prices.hist(bins=50, ax=axes[0])
    axes[0].set(title="Sale price (positive rows)", xlabel="Price", ylabel="Count")
    np.log1p(positive_prices).hist(bins=50, ax=axes[1])
    axes[1].set(title="log1p(sale price)", xlabel="Log price", ylabel="Count")
    fig.tight_layout()
    fig.savefig(output_dir / "target_distributions.png", dpi=150)
    plt.close(fig)

    clean = frame.loc[frame[TARGET] > 0]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(clean["sqft_living"], clean[TARGET], alpha=0.35, s=12)
    ax.set(title="Living area vs. sale price", xlabel="Living area (sq ft)", ylabel="Sale price")
    fig.tight_layout()
    fig.savefig(output_dir / "living_area_vs_price.png", dpi=150)
    plt.close(fig)
    with (output_dir / "data_audit.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    return report


def prepare_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare Ames-independent features and the log1p target for this dataset."""
    usable = frame.loc[frame[TARGET] > 0].copy()
    sale_date = pd.to_datetime(usable["date"], errors="coerce")
    usable["sale_year"] = sale_date.dt.year
    usable["sale_month"] = sale_date.dt.month
    X = usable.drop(columns=[TARGET, *DROP_FEATURES], errors="ignore")
    y = np.log1p(usable[TARGET].astype(float)).rename("log_price")
    return X, y


def make_pipeline() -> Pipeline:
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    prep = ColumnTransformer(
        [
            ("numeric", numeric_pipe, NUMERIC_FEATURES),
            ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline([("prep", prep), ("model", LinearRegression())])


def train_compare_and_save(frame: pd.DataFrame) -> tuple[pd.DataFrame, Pipeline]:
    """Compare linear, tuned Ridge, and tuned Lasso; evaluate then save the winner."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    X, y = prepare_features(frame)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    specs = {
        "Linear Regression": (LinearRegression(), None),
        "Ridge": (Ridge(), {"model__alpha": np.logspace(-3, 3, 19)}),
        "Lasso": (Lasso(max_iter=30000, random_state=RANDOM_STATE), {"model__alpha": np.logspace(-4, 1, 18)}),
    }

    rows = []
    fitted_by_name: dict[str, Pipeline] = {}
    actual = np.expm1(y_test)
    for name, (estimator, param_grid) in specs.items():
        pipeline = make_pipeline()
        pipeline.set_params(model=estimator)
        if param_grid:
            search = GridSearchCV(
                pipeline,
                param_grid,
                scoring="neg_root_mean_squared_error",
                cv=cv,
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            fitted = search.best_estimator_
            alpha = float(search.best_params_["model__alpha"])
            cv_rmse_log = float(-search.best_score_)
        else:
            fitted = pipeline.fit(X_train, y_train)
            alpha = None
            cv_scores = cross_val_score(
                make_pipeline().set_params(model=estimator),
                X_train,
                y_train,
                scoring="neg_root_mean_squared_error",
                cv=cv,
                n_jobs=-1,
            )
            cv_rmse_log = float(-cv_scores.mean())

        predicted = np.expm1(fitted.predict(X_test))
        rows.append(
            {
                "model": name,
                "alpha": alpha,
                "cv_rmse_log": cv_rmse_log,
                "test_rmse": float(mean_squared_error(actual, predicted) ** 0.5),
                "test_mae": float(mean_absolute_error(actual, predicted)),
                "test_r2": float(r2_score(actual, predicted)),
                "negative_price_predictions": int((predicted < 0).sum()),
            }
        )
        fitted_by_name[name] = fitted
        print(f"Finished {name}" + (f" (alpha={alpha:g})" if alpha is not None else ""))

    # Select using training-only cross-validation. Holdout metrics are reported
    # for evaluation and are never used to choose the final estimator.
    results = pd.DataFrame(rows).sort_values("cv_rmse_log").reset_index(drop=True)
    results.to_csv(ARTIFACTS / "phase1_model_results.csv", index=False)
    print("\nModels ranked by training CV RMSE (log-price scale); holdout metrics use original price units:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))

    best_row = results.iloc[0]
    best_name = str(best_row["model"])
    best_alpha = best_row["alpha"]
    final_model = make_pipeline()
    if best_name == "Linear Regression":
        final_model.set_params(model=LinearRegression())
    elif best_name == "Ridge":
        final_model.set_params(model=Ridge(alpha=float(best_alpha)))
    else:
        final_model.set_params(model=Lasso(alpha=float(best_alpha), max_iter=30000, random_state=RANDOM_STATE))
    final_model.fit(X, y)
    joblib.dump(final_model, MODELS / "house_price_model.joblib")

    metadata = {
        "dataset_archive": ARCHIVE.name,
        "dataset_member": "data.csv",
        "dataset_rows": int(len(frame)),
        "rows_used": int(len(X)),
        "target": TARGET,
        "target_transform": "log1p; prediction API should apply expm1",
        "dropped_features": DROP_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "split": {"test_size": TEST_SIZE, "random_state": RANDOM_STATE},
        "selected_model": best_name,
        "selected_alpha": None if pd.isna(best_alpha) else float(best_alpha),
        "holdout_metrics": {key: (None if pd.isna(value) else float(value)) for key, value in best_row.items() if key.startswith("test_")},
        "selection_metric": "5-fold CV RMSE on log1p(price), training split only",
        "final_fit": "CV-selected estimator refitted on all rows with positive prices after holdout evaluation",
    }
    with (MODELS / "house_price_model_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print(f"\nSaved model: {MODELS / 'house_price_model.joblib'}")
    return results, final_model


def run_phase1(archive_path: str | Path = ARCHIVE) -> tuple[pd.DataFrame, Pipeline]:
    frame = load_dataset(archive_path)
    inspect_dataset(frame)
    return train_compare_and_save(frame)


if __name__ == "__main__":
    run_phase1()
