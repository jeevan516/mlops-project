"""Prediction API for the green taxi trip-duration model.

The model predicts the duration of a completed trip, so trip_distance is the
taximeter distance, not an estimate known at pickup.
"""

import csv
import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field
from starlette.responses import Response

from src.config import FEATURES, METADATA_PATH, MODEL_PATH, REQUEST_LOG_PATH

LOG_PATH = Path(os.getenv("REQUEST_LOG_PATH", REQUEST_LOG_PATH))
DRIFT_WINDOW = int(os.getenv("DRIFT_WINDOW", "500"))

PREDICTION_REQUESTS = Counter(
    "api_prediction_requests_total", "Prediction requests handled by the API."
)
PREDICTION_LATENCY = Histogram(
    "api_prediction_latency_seconds",
    "Latency of prediction requests in seconds.",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
)
PREDICTED_DURATION = Histogram(
    "api_predicted_duration_minutes",
    "Predicted trip duration in minutes.",
    buckets=(2, 5, 8, 10, 12, 15, 20, 25, 30, 40, 60, 100),
)
INPUT_DISTANCE = Histogram(
    "api_input_trip_distance_miles",
    "Trip distance received in prediction requests.",
    buckets=(0.5, 1, 2, 3, 5, 8, 12, 20, 40, 100),
)
DRIFT_SHARE = Gauge(
    "api_drift_share", "Share of input columns Evidently flags as drifted."
)
DRIFT_COLUMN_SCORE = Gauge(
    "api_drift_column_score", "Evidently drift score per input column.", ["column"]
)
DRIFT_ROWS = Gauge("api_drift_current_rows", "Requests in the last drift window.")

LOG_LOCK = threading.Lock()
logger = logging.getLogger(__name__)

app = FastAPI(title="Green Taxi Trip Duration API", version="1.0.0")


class PredictionRequest(BaseModel):
    """One completed trip. Distance is the taximeter distance in miles."""

    PULocationID: int = Field(..., ge=1, le=265, examples=[74])
    DOLocationID: int = Field(..., ge=1, le=265, examples=[42])
    trip_distance: float = Field(
        ..., ge=0.1, le=100, allow_inf_nan=False, examples=[1.9]
    )


def _load_model() -> tuple[Any, dict[str, Any]]:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Model missing. Run `uv run python -m src.train` first."
        )
    return joblib.load(MODEL_PATH), json.loads(METADATA_PATH.read_text())


MODEL, MODEL_METADATA = _load_model()


def _append_log(row: dict[str, Any]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_LOCK:
        new_file = not LOG_PATH.exists()
        with LOG_PATH.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=row.keys())
            if new_file:
                writer.writeheader()
            writer.writerow(row)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_version": MODEL_METADATA["model_version"],
        "rmse": MODEL_METADATA["rmse"],
    }


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(payload: PredictionRequest) -> dict[str, Any]:
    """Predict trip duration in minutes and log the request for monitoring."""
    try:
        start = perf_counter()
        record = {
            "PULocationID": str(payload.PULocationID),
            "DOLocationID": str(payload.DOLocationID),
            "trip_distance": payload.trip_distance,
        }
        minutes = float(MODEL.predict([record])[0])
        _append_log(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                **record,
                "prediction": minutes,
            }
        )
        PREDICTION_REQUESTS.inc()
        PREDICTED_DURATION.observe(max(minutes, 0))
        INPUT_DISTANCE.observe(payload.trip_distance)
        PREDICTION_LATENCY.observe(perf_counter() - start)
        return {
            "predicted_duration_minutes": round(minutes, 2),
            "model_version": MODEL_METADATA["model_version"],
        }
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction unavailable") from exc


@app.post("/monitoring/drift")
def drift() -> dict[str, Any]:
    """Run Evidently on the last DRIFT_WINDOW logged requests, update the gauges."""
    from src.monitoring import load_current, run_drift, write_report

    if not LOG_PATH.exists():
        raise HTTPException(status_code=409, detail="No requests logged yet")
    try:
        snapshot, summary = run_drift(load_current(LOG_PATH, last=DRIFT_WINDOW))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    write_report(snapshot, "api_drift_report")
    DRIFT_SHARE.set(summary["drift_share"])
    DRIFT_ROWS.set(summary["rows_current"])
    for column in FEATURES:
        DRIFT_COLUMN_SCORE.labels(column=column).set(summary["columns"][column]["score"])
    return summary
