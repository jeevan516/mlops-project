import os
from pathlib import Path

import pytest

from src.monitoring import load_current, run_drift, write_report
from tests.conftest import synthetic_trips

REFERENCE = Path(os.environ["MODEL_DIR"]) / "reference.parquet"
FEATURES = ["PULocationID", "DOLocationID", "trip_distance"]


def test_same_distribution_does_not_drift():
    current = synthetic_trips(n=300, seed=1)[FEATURES]
    _, summary = run_drift(current, reference_path=REFERENCE)
    assert summary["drifted_columns"] == 0
    assert summary["rows_current"] == 300


def test_shifted_batch_drifts():
    current = synthetic_trips(n=300, seed=2)[FEATURES]
    current["trip_distance"] = current["trip_distance"] * 4
    current["PULocationID"] = "132"
    _, summary = run_drift(current, reference_path=REFERENCE)
    # distance (x4) and pickup zone (one zone only) both moved; the dropoff zone did not
    assert summary["drifted_columns"] >= 2
    assert summary["drift_share"] >= 2 / 3


def test_too_few_rows_is_refused():
    with pytest.raises(ValueError):
        run_drift(synthetic_trips(n=5)[FEATURES], reference_path=REFERENCE)


def test_load_current_keeps_zone_ids_as_strings(tmp_path):
    log = tmp_path / "requests.csv"
    synthetic_trips(n=30).assign(prediction=1.0).to_csv(log, index=False)
    df = load_current(log, last=10)
    assert len(df) == 10
    assert list(df.columns) == FEATURES
    assert df["PULocationID"].map(type).eq(str).all()


def test_write_report_creates_html():
    snapshot, _ = run_drift(synthetic_trips(n=50, seed=3)[FEATURES], reference_path=REFERENCE)
    path = write_report(snapshot, "test_report")
    assert path.exists() and path.suffix == ".html"
