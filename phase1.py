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
