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
