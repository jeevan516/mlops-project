"""Error of the trained model on slices of the held-out test split (for docs/model-card.md).

uv run python -m src.slice_metrics      -> reports/slice_metrics.json
Uses the same cleaning, split and seed as src.train, and the model in models/.
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split

from src.config import MODEL_PATH, ROOT_DIR, TARGET
from src.train import RANDOM_STATE, TEST_SIZE, load_dataset

OUT_PATH = ROOT_DIR / "reports" / "slice_metrics.json"
DISTANCE_BINS = [0, 1, 2, 5, 10, 100]
DISTANCE_LABELS = ["<1 mi", "1-2 mi", "2-5 mi", "5-10 mi", ">10 mi"]


def _scores(y_true, y_pred) -> dict:
    return {
        "rows": int(len(y_true)),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
    }


def slice_metrics(df: pd.DataFrame, model) -> dict:
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=RANDOM_STATE, test_size=TEST_SIZE
    )
    pred = model.predict(X_test.to_dict(orient="records"))
    out = {
        "overall": _scores(y_test, pred),
        "mean_baseline": _scores(y_test, np.full(len(y_test), y_train.mean())),
        "by_distance": {},
        "top_pickup_zones": {},
    }
    bands = pd.cut(
        X_test["trip_distance"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS, include_lowest=True
    )
    for label in DISTANCE_LABELS:
        mask = (bands == label).to_numpy()
        if mask.any():
            out["by_distance"][label] = _scores(y_test[mask], pred[mask])
    for zone in X_test["PULocationID"].value_counts().head(3).index:
        mask = (X_test["PULocationID"] == zone).to_numpy()
        out["top_pickup_zones"][zone] = _scores(y_test[mask], pred[mask])
    return out


def main() -> None:
    result = slice_metrics(load_dataset(), joblib.load(MODEL_PATH))
    OUT_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
