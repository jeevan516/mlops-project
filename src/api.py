"""Prediction API for the green taxi trip-duration model.

The model predicts the duration of a completed trip, so trip_distance is the
taximeter distance, not an estimate known at pickup.
"""

import csv
import json
import logging
import os
import threading
from datetime import UTC, datetime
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
DRIFT_SHARE = Gauge("api_drift_share", "Share of input columns Evidently flags as drifted.")
DRIFT_COLUMN_SCORE = Gauge(
    "api_drift_column_score", "Evidently drift score per input column.", ["column"]
)
DRIFT_ROWS = Gauge("api_drift_current_rows", "Requests in the last drift window.")
DRIFT_DETECTED = Gauge(
    "api_drift_detected",
    "1 when Evidently flags at least one drifted input column in the last window, else 0.",
)
DRIFTED_COLUMNS = Gauge("api_drift_columns_drifted", "Input columns Evidently flags as drifted.")
PREDICTION_ERRORS = Counter("api_prediction_errors_total", "Prediction requests that failed.")
HTTP_REQUESTS = Counter(
    "api_http_requests_total",
    "HTTP requests by endpoint, method and status.",
    ["endpoint", "method", "status"],
)
HTTP_LATENCY = Histogram(
    "api_http_request_duration_seconds",
    "HTTP request latency by endpoint.",
    ["endpoint", "method"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
MODEL_INFO = Gauge(
    "api_model_info",
    "The model being served (value is always 1).",
    ["model", "version", "trained_at"],
)
MODEL_RMSE = Gauge("api_model_test_rmse_minutes", "Test RMSE of the served model, in minutes.")

LOG_LOCK = threading.Lock()
logger = logging.getLogger(__name__)

app = FastAPI(title="Green Taxi Trip Duration API", version="1.1.0")


@app.middleware("http")
async def http_metrics(request, call_next):
    """Count and time every request. Unknown paths share one label (no label explosion)."""
    route = request.scope.get("route")
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route") or route
        endpoint = getattr(route, "path", None) or "other"
        if endpoint != "/metrics":
            HTTP_REQUESTS.labels(endpoint, request.method, str(status)).inc()
            HTTP_LATENCY.labels(endpoint, request.method).observe(perf_counter() - start)


class PredictionRequest(BaseModel):
    """One completed trip. Distance is the taximeter distance in miles."""

    PULocationID: int = Field(..., ge=1, le=265, examples=[74])
    DOLocationID: int = Field(..., ge=1, le=265, examples=[42])
    trip_distance: float = Field(..., ge=0.1, le=100, allow_inf_nan=False, examples=[1.9])


def _load_model() -> tuple[Any, dict[str, Any]]:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Model missing. Run `uv run python -m src.train` first.")
    return joblib.load(MODEL_PATH), json.loads(METADATA_PATH.read_text())


MODEL, MODEL_METADATA = _load_model()
MODEL_INFO.labels(
    model=str(MODEL_METADATA.get("model_type", "linear")),
    version=str(MODEL_METADATA.get("model_version", "unknown")),
    trained_at=str(MODEL_METADATA.get("trained_at", "unknown")),
).set(1)
MODEL_RMSE.set(float(MODEL_METADATA.get("rmse", 0)))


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
        "model_type": MODEL_METADATA.get("model_type", "linear"),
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
                "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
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
            "model_type": MODEL_METADATA.get("model_type", "linear"),
        }
    except Exception as exc:
        PREDICTION_ERRORS.inc()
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
    DRIFT_DETECTED.set(1 if (summary.get("drifted_columns") or 0) > 0 else 0)
    DRIFTED_COLUMNS.set(summary.get("drifted_columns") or 0)
    DRIFT_ROWS.set(summary["rows_current"])
    for column in FEATURES:
        DRIFT_COLUMN_SCORE.labels(column=column).set(summary["columns"][column]["score"])
    return summary
