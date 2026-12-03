"""Shared paths and constants."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

YEAR = 2024
MONTH = 1
COLOR = "green"
DATA_FILE = f"{COLOR}_tripdata_{YEAR}-{MONTH:02d}.parquet"
DATA_URL = f"https://d37ci6vzurychx.cloudfront.net/trip-data/{DATA_FILE}"
DATA_PATH = ROOT_DIR / "data" / DATA_FILE
DATA_DVC_PATH = ROOT_DIR / "data" / f"{DATA_FILE}.dvc"

FEATURES = ["PULocationID", "DOLocationID", "trip_distance"]
TARGET = "duration"

# MODEL_DIR / REPORT_DIR can be overridden (tests point them at a temporary folder).
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT_DIR / "models"))
MODEL_PATH = MODEL_DIR / "model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
REFERENCE_PATH = MODEL_DIR / "reference.parquet"
METRICS_PATH = ROOT_DIR / "reports" / "train_metrics.json"

REQUEST_LOG_PATH = ROOT_DIR / "monitoring" / "requests.csv"
REPORT_DIR = Path(os.getenv("REPORT_DIR", ROOT_DIR / "monitoring" / "reports"))

EXPERIMENT_NAME = "green-taxi-monitoring"
REGISTERED_MODEL_NAME = "green-taxi-ride-duration"
