"""Preprocessing taken from the notebook, unchanged in behaviour."""

import pandas as pd

from src.config import FEATURES, TARGET


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Compute duration in minutes, drop outliers, make zone IDs categorical strings."""
    df = df.copy()
    df[TARGET] = (
        df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"]
    ).dt.total_seconds() / 60
    df = df[(df[TARGET] >= 1) & (df[TARGET] <= 60)]
    df = df[df["trip_distance"].between(0.1, 100)]
    df[["PULocationID", "DOLocationID"]] = df[["PULocationID", "DOLocationID"]].astype(
        str
    )
    return df[FEATURES + [TARGET]]
