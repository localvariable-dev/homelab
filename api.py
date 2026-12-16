"""FastAPI service for the saved house price model and web interface."""

from __future__ import annotations

import json
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "app" / "static"
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "house_price_model.joblib"))
METADATA_PATH = Path(os.getenv("MODEL_METADATA_PATH", ROOT / "models" / "house_price_model_metadata.json"))
