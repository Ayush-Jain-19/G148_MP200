"""FastAPI prediction service for MP200 ATM Cash Demand."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.mp200.config import load_params


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON strings."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_data = getattr(record, "extra_data", None)
        if isinstance(extra_data, dict):
            payload.update(extra_data)
        return json.dumps(payload)


def _setup_json_logger() -> logging.Logger:
    logger = logging.getLogger("mp200.api")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    return logger


logger = _setup_json_logger()

app = FastAPI(
    title="MP200 ATM Cash Demand API",
    version="1.0.0",
    description="Predict daily ATM cash withdrawals (in thousand INR) for Kochi Cooperative Bank.",
)


class PredictionRequest(BaseModel):
    """Input schema enforcing the client's two validation rules."""

    nearby_shops: float = Field(..., le=250, description="Shops within 500m (must be <= 250)")
    days_to_salary: int = Field(..., description="Days until the 1st of the month")
    footfall_index: float = Field(..., description="Street footfall index")
    distance_to_market_km: float = Field(..., ge=0, description="Distance to main market in km (must be >= 0)")
    avg_ticket_rs: float = Field(..., description="Average withdrawal last week in rupees")
    other_atms_1km: int = Field(..., description="Other ATMs within 1 km")
    atm_type: str = Field(..., description="ATM location type (bank_branch, mall, standalone)")
    area: str = Field(..., description="Area category (Market, Residential, Highway)")


class PredictionResponse(BaseModel):
    """Prediction response payload."""

    prediction: float


_CACHED_MODEL: Any = None


def get_model() -> Any:
    """Load and cache the champion model artifact defined in params.yaml."""
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        params = load_params()
        model_path = Path(params["mlflow"]["model_artifact_path"])
        _CACHED_MODEL = joblib.load(model_path)
    return _CACHED_MODEL


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness and readiness probe endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    """Predict daily cash withdrawal for an ATM record."""
    start = time.perf_counter()
    model = get_model()
    row = pd.DataFrame([request.model_dump()])
    pred_value = float(model.predict(row)[0])
    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

    logger.info(
        "prediction_served",
        extra={
            "extra_data": {
                "event": "prediction",
                "area": request.area,
                "atm_type": request.atm_type,
                "prediction": round(pred_value, 4),
                "latency_ms": latency_ms,
            }
        },
    )
    return PredictionResponse(prediction=round(pred_value, 4))
