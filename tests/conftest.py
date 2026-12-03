"""Test setup: a tiny model trained on synthetic trips, in a temporary folder.

The API loads its model when it is imported, so MODEL_DIR, REPORT_DIR and REQUEST_LOG_PATH
are pointed at a temporary folder here, before any test imports src.api. Tests never need
the real TLC data, the DVC pipeline or MLflow.
"""

import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

_TMP = Path(tempfile.mkdtemp(prefix="mlops-tests-"))
os.environ["MODEL_DIR"] = str(_TMP / "models")
os.environ["REPORT_DIR"] = str(_TMP / "reports")
os.environ["REQUEST_LOG_PATH"] = str(_TMP / "requests.csv")


def synthetic_trips(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Trips whose duration grows with distance, zone IDs as strings (like preprocess)."""
    rng = np.random.default_rng(seed)
    distance = rng.uniform(0.3, 12, n).round(2)
    return pd.DataFrame(
        {
            "PULocationID": rng.choice(["74", "75", "43", "166"], n),
            "DOLocationID": rng.choice(["42", "41", "236", "75"], n),
            "trip_distance": distance,
            "duration": 3 + 3.2 * distance + rng.normal(0, 1.5, n),
        }
    )


def _write_model() -> None:
    model_dir = Path(os.environ["MODEL_DIR"])
    model_dir.mkdir(parents=True, exist_ok=True)
    df = synthetic_trips()
    X = df.drop(columns=["duration"])
    pipeline = make_pipeline(DictVectorizer(), LinearRegression())
    pipeline.fit(X.to_dict(orient="records"), df["duration"])
    joblib.dump(pipeline, model_dir / "model.joblib")
    X.to_parquet(model_dir / "reference.parquet")
    (model_dir / "model_metadata.json").write_text(
        json.dumps({"model_version": "test", "rmse": 1.5})
    )


_write_model()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from src.api import LOG_PATH, app

    if LOG_PATH.exists():
        LOG_PATH.unlink()  # every test starts with an empty request log
    return TestClient(app)
