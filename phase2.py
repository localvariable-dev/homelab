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
