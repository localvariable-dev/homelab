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
