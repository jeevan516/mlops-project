"""Evidently drift computation on the API request log."""

from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.config import FEATURES, REFERENCE_PATH, REPORT_DIR, REQUEST_LOG_PATH

MIN_ROWS = 20
# Zone IDs have ~250 levels. With the default Jensen-Shannon test (threshold 0.1)
# a clean 2000-row sample of the training month already flags drift, so zones use
# PSI with the common 0.25 "significant shift" threshold instead.
CAT_METHOD = "psi"
CAT_THRESHOLD = 0.25


def load_current(
    log_path: Path = REQUEST_LOG_PATH, last: int | None = None
) -> pd.DataFrame:
    """Read the request log (inputs only, zone IDs as strings)."""
    df = pd.read_csv(log_path, dtype={"PULocationID": str, "DOLocationID": str})
    df = df[FEATURES]
    return df.tail(last) if last else df


def run_drift(current: pd.DataFrame, reference_path: Path = REFERENCE_PATH):
    """Return the Evidently snapshot and a small summary dict."""
    if len(current) < MIN_ROWS:
        raise ValueError(
            f"Need at least {MIN_ROWS} logged requests, have {len(current)}"
        )
    reference = pd.read_parquet(reference_path)[FEATURES]
    snapshot = Report(
        metrics=[DataDriftPreset(cat_method=CAT_METHOD, cat_threshold=CAT_THRESHOLD)]
    ).run(
        reference_data=reference, current_data=current
    )
    drifted, share, columns = None, None, {}
    for metric in snapshot.dict()["metrics"]:
        name = metric["metric_name"]
        if name.startswith("DriftedColumnsCount"):
            drifted = int(metric["value"]["count"])
            share = float(metric["value"]["share"])
        elif name.startswith("ValueDrift"):
            config = metric["config"]
            columns[config["column"]] = {
                "score": float(metric["value"]),
                "threshold": config.get("threshold"),
                "method": config.get("method"),
            }
    summary = {
        "rows_reference": len(reference),
        "rows_current": len(current),
        "drifted_columns": drifted,
        "drift_share": share,
        "columns": columns,
    }
    return snapshot, summary


def write_report(snapshot, name: str = "data_drift_report") -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"{name}.html"
    snapshot.save_html(str(path))
    return path
