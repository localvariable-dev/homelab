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

