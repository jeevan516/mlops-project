"""Candidate models and how they are compared. Pure functions: no MLflow, no files.

Every candidate sees the same features (pickup zone, dropoff zone, taximeter distance), the
same cleaning and the same 80/20 split with the same seed. The served model is the one with
the lowest RMSE on the held-out 20%.
"""

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline, make_pipeline

RANDOM_STATE = 42

# Fixed, modest settings (no tuning on the test split): enough trees to learn the
# distance curve and zone effects, shallow enough to stay fast on one month of data.
LGBM_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
    "deterministic": True,
    "force_row_wise": True,
    "n_jobs": 1,
    "verbose": -1,
}

CANDIDATES = ("linear", "lightgbm")


def build_pipeline(kind: str) -> Pipeline:
    """One-hot zones + distance (DictVectorizer), then the regressor."""
    if kind == "linear":
        return make_pipeline(DictVectorizer(), LinearRegression())
    if kind == "lightgbm":
        return make_pipeline(DictVectorizer(), LGBMRegressor(**LGBM_PARAMS))
    raise ValueError(f"unknown model kind {kind!r}; expected one of {CANDIDATES}")


def scores(y_true, y_pred) -> dict[str, float]:
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def compare(X_train, X_test, y_train, y_test, kinds=CANDIDATES) -> dict:
    """Fit every candidate, score it on the test split, pick the lowest RMSE.

    Returns {"baseline": scores, "models": {kind: {"pipeline", "scores"}}, "served": kind}.
    """
    train_records = X_train.to_dict(orient="records")
    test_records = X_test.to_dict(orient="records")
    baseline = scores(y_test, np.full(len(y_test), float(np.mean(y_train))))
    models = {}
    for kind in kinds:
        pipeline = build_pipeline(kind)
        pipeline.fit(train_records, y_train)
        predictions = pipeline.predict(test_records)
        models[kind] = {"pipeline": pipeline, "scores": scores(y_test, predictions)}
    served = min(models, key=lambda k: models[k]["scores"]["rmse"])
    return {"baseline": baseline, "models": models, "served": served}
