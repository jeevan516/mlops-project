import pandas as pd

from src.config import FEATURES, TARGET
from src.preprocess import preprocess


def _raw(minutes: list[float], distances: list[float]) -> pd.DataFrame:
    start = pd.Timestamp("2024-01-01 08:00")
    return pd.DataFrame(
        {
            "lpep_pickup_datetime": [start] * len(minutes),
            "lpep_dropoff_datetime": [start + pd.Timedelta(minutes=m) for m in minutes],
            "PULocationID": [74] * len(minutes),
            "DOLocationID": [42] * len(minutes),
            "trip_distance": distances,
            "fare_amount": [10.0] * len(minutes),
        }
    )


def test_duration_in_minutes_and_columns():
    out = preprocess(_raw([12.5], [2.0]))
    assert list(out.columns) == FEATURES + [TARGET]
    assert out[TARGET].iloc[0] == 12.5


def test_drops_duration_outliers():
    out = preprocess(_raw([0.5, 1, 60, 61], [2.0] * 4))
    assert sorted(out[TARGET]) == [1, 60]


def test_drops_distance_outliers():
    out = preprocess(_raw([10] * 4, [0.0, 0.1, 100, 150]))
    assert sorted(out["trip_distance"]) == [0.1, 100]


def test_zone_ids_become_strings():
    out = preprocess(_raw([10], [2.0]))
    assert out["PULocationID"].iloc[0] == "74"
    assert out["DOLocationID"].iloc[0] == "42"


def test_input_is_not_modified():
    raw = _raw([10], [2.0])
    preprocess(raw)
    assert TARGET not in raw.columns
