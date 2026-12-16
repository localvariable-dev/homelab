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


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bedrooms: float = Field(gt=0, le=20)
    bathrooms: float = Field(gt=0, le=15)
    sqft_living: int = Field(gt=0, le=50000)
    sqft_lot: int = Field(gt=0, le=2_000_000)
    floors: float = Field(gt=0, le=10)
    waterfront: int = Field(ge=0, le=1)
    view: int = Field(ge=0, le=4)
    condition: int = Field(ge=1, le=5)
    sqft_above: int = Field(gt=0, le=50000)
    sqft_basement: int = Field(ge=0, le=50000)
    yr_built: int = Field(ge=1800, le=2100)
    yr_renovated: int = Field(ge=0, le=2100, description="Use 0 if never renovated")
    city: str = Field(min_length=1, max_length=80)
    statezip: str = Field(pattern=r"^WA \d{5}$")
    sale_month: Literal[5, 6, 7]


@asynccontextmanager
async def lifespan(application: FastAPI):
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")
    application.state.model = joblib.load(MODEL_PATH)
    application.state.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    prep = application.state.model.named_steps["prep"]
    encoder = prep.named_transformers_["categorical"].named_steps["encoder"]
    application.state.locations = {
        "cities": [str(value) for value in encoder.categories_[0]],
        "statezips": [str(value) for value in encoder.categories_[1]],
    }
    yield


app = FastAPI(
    title="House Price Predictor API",
    version="1.0.0",
    description="A FastAPI service for the saved historical King County house price regression pipeline.",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health", tags=["system"])
def health() -> dict:
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}


@app.get("/api/options", tags=["model"])
def options() -> dict:
    """Return categories learned from training so the UI can use valid values."""
    locations = app.state.locations
    return {
        **locations,
        "sale_months": [
            {"value": 5, "label": "May 2014"},
            {"value": 6, "label": "June 2014"},
            {"value": 7, "label": "July 2014"},
        ],
    }


@app.get("/api/model-info", tags=["model"])
