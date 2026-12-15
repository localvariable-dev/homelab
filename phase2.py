"""Phase 2 diagnostics and interpretation for the Phase 1 house price model."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from phase1 import (
    ARTIFACTS,
    MODELS,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    load_dataset,
    make_pipeline,
    prepare_features,
)


def _selected_alpha(results: pd.DataFrame, model_name: str) -> float:
    row = results.loc[results["model"] == model_name]
    if row.empty or pd.isna(row.iloc[0]["alpha"]):
        raise ValueError(f"Could not read the Phase 1 selected alpha for {model_name}; rerun phase1.py first")
    return float(row.iloc[0]["alpha"])


def _plot_predictions(actual: np.ndarray, predicted: np.ndarray, output_dir: Path) -> None:
    lower = float(min(actual.min(), predicted.min()))
    upper = float(max(actual.max(), predicted.max()))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(actual, predicted, alpha=0.45, s=18)
    ax.plot([lower, upper], [lower, upper], color="darkorange", linestyle="--", label="Ideal: predicted = actual")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(title="Holdout: predicted vs. actual price", xlabel="Actual price ($)", ylabel="Predicted price ($)")
    ax.text(0.02, 0.98, "Log axes show the central cluster and large-price cases", transform=ax.transAxes, va="top", fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "phase2_predicted_vs_actual.png", dpi=160)
    plt.close(fig)


def _plot_residuals(predicted: np.ndarray, residuals: np.ndarray, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(predicted, residuals, alpha=0.45, s=18)
    ax.axhline(0, color="darkorange", linestyle="--", linewidth=1.5)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=100_000)
    ax.set(title="Holdout residuals vs. predicted price", xlabel="Predicted price ($, log scale)", ylabel="Residual: actual - predicted ($, symmetric log scale)")
    ax.text(0.02, 0.98, "Symmetric log axis retains large errors and detail near zero", transform=ax.transAxes, va="top", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "phase2_residuals_vs_predicted.png", dpi=160)
    plt.close(fig)


def _coefficient_table(pipeline, label: str) -> pd.DataFrame:
    feature_names = pipeline.named_steps["prep"].get_feature_names_out()
    coefficients = np.asarray(pipeline.named_steps["model"].coef_).reshape(-1)
    if len(feature_names) != len(coefficients):
        raise ValueError(f"Feature/coef count mismatch for {label}: {len(feature_names)} != {len(coefficients)}")
    return pd.DataFrame({"feature": feature_names, "coefficient": coefficients}).sort_values(
        "coefficient", ascending=False, key=lambda values: values.abs()
    )


def run_phase2() -> dict:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    results_file = ARTIFACTS / "phase1_model_results.csv"
    if not results_file.exists():
        raise FileNotFoundError("Run phase1.py first so the selected Ridge/Lasso alphas are available")
    phase1_results = pd.read_csv(results_file)
    ridge_alpha = _selected_alpha(phase1_results, "Ridge")
    lasso_alpha = _selected_alpha(phase1_results, "Lasso")

    frame = load_dataset()
    X, y = prepare_features(frame)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    # Refit the chosen regularized models on the training partition only, using
    # Phase 1's selected alphas. The held-out partition remains diagnostic data.
    ridge_pipeline = make_pipeline().set_params(model=Ridge(alpha=ridge_alpha))
    lasso_pipeline = make_pipeline().set_params(
        model=Lasso(alpha=lasso_alpha, max_iter=30000, random_state=RANDOM_STATE)
    )
    ridge_pipeline.fit(X_train, y_train)
    lasso_pipeline.fit(X_train, y_train)

    actual = np.expm1(y_test.to_numpy())
    ridge_predicted = np.expm1(ridge_pipeline.predict(X_test))
    residuals = actual - ridge_predicted
    abs_errors = np.abs(residuals)

    # Prepare a readable error table. Avoid including street addresses in reports.
    error_rows = X_test.reset_index(drop=True).copy()
    error_rows.insert(0, "actual_price", actual)
    error_rows.insert(1, "predicted_price", ridge_predicted)
    error_rows.insert(2, "residual_actual_minus_predicted", residuals)
    error_rows.insert(3, "absolute_error", abs_errors)
    error_rows = error_rows.sort_values("absolute_error", ascending=False).reset_index(drop=True)
    error_rows.head(10).to_csv(ARTIFACTS / "phase2_largest_errors.csv", index=False)
    error_rows.to_csv(ARTIFACTS / "phase2_holdout_predictions.csv", index=False)

    _plot_predictions(actual, ridge_predicted, ARTIFACTS)
    _plot_residuals(ridge_predicted, residuals, ARTIFACTS)

    ridge_coefficients = _coefficient_table(ridge_pipeline, "Ridge")
    lasso_coefficients = _coefficient_table(lasso_pipeline, "Lasso")
    ridge_coefficients.to_csv(ARTIFACTS / "phase2_ridge_coefficients.csv", index=False)
    lasso_coefficients.to_csv(ARTIFACTS / "phase2_lasso_coefficients.csv", index=False)
    nonzero_lasso = lasso_coefficients.loc[lasso_coefficients["coefficient"] != 0].copy()
    zero_lasso = lasso_coefficients.loc[lasso_coefficients["coefficient"] == 0].copy()
    nonzero_lasso.to_csv(ARTIFACTS / "phase2_lasso_nonzero_coefficients.csv", index=False)
    zero_lasso.to_csv(ARTIFACTS / "phase2_lasso_zeroed_features.csv", index=False)

    metrics = {
        "diagnostic_model": "Ridge",
        "ridge_alpha_from_phase1": ridge_alpha,
        "lasso_alpha_from_phase1": lasso_alpha,
        "holdout_rows": int(len(X_test)),
        "holdout_rmse_dollars": float(mean_squared_error(actual, ridge_predicted) ** 0.5),
        "holdout_mae_dollars": float(mean_absolute_error(actual, ridge_predicted)),
        "holdout_r2": float(r2_score(actual, ridge_predicted)),
        "largest_holdout_actual_price": float(actual.max()),
        "largest_absolute_holdout_error": float(abs_errors.max()),
        "lasso_encoded_features_total": int(len(lasso_coefficients)),
        "lasso_coefficients_zeroed": int(len(zero_lasso)),
        "lasso_coefficients_nonzero": int(len(nonzero_lasso)),
        "numeric_coefficient_unit": "log1p(price) change per 1 standard deviation of the numeric feature",
        "categorical_coefficient_note": "log1p(price) association for the encoded category indicator; not a causal effect",
        "reproducibility": {
            "archive": "archive.zip:data.csv",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_test_split": "fixed random holdout; diagnostics use the same split as Phase 1",
            "missing_values": "none found in input file; pipeline imputers remain in place",
            "nonpositive_prices_excluded": int((frame[TARGET] <= 0).sum()),
            "street_excluded": True,
            "country_excluded_as_constant": True,
            "alpha_source": "phase1_model_results.csv; tuning was performed only inside training folds",
        },
    }
    with (ARTIFACTS / "phase2_diagnostics_summary.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("Holdout Ridge diagnostics (original price units):")
    print(f"RMSE: ${metrics['holdout_rmse_dollars']:,.2f}; MAE: ${metrics['holdout_mae_dollars']:,.2f}; R²: {metrics['holdout_r2']:.4f}")
    print(f"Holdout maximum actual price: ${metrics['largest_holdout_actual_price']:,.2f}")
    print(f"Lasso zeroed {metrics['lasso_coefficients_zeroed']} of {metrics['lasso_encoded_features_total']} encoded features")
    print("\nTen largest absolute Ridge errors:")
    print(error_rows.head(10)[["actual_price", "predicted_price", "residual_actual_minus_predicted", "absolute_error", "sqft_living", "bedrooms", "city", "statezip"]].to_string(index=False))
    print("\nStrongest Ridge positive coefficients:")
    print(ridge_coefficients.nlargest(10, "coefficient").to_string(index=False))
    print("\nStrongest Ridge negative coefficients:")
    print(ridge_coefficients.nsmallest(10, "coefficient").to_string(index=False))
    print("\nStrongest nonzero Lasso positive coefficients:")
    print(nonzero_lasso.nlargest(10, "coefficient").to_string(index=False))
    print("\nStrongest nonzero Lasso negative coefficients:")
    print(nonzero_lasso.nsmallest(10, "coefficient").to_string(index=False))
    print(f"\nSaved diagnostics and coefficient tables under {ARTIFACTS}")
    return metrics


if __name__ == "__main__":
    run_phase2()
