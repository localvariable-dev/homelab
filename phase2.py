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
