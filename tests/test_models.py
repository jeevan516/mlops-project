"""Candidate models: both train on the same split, the lowest test RMSE is served."""

import pytest
from sklearn.model_selection import train_test_split

from src.models import CANDIDATES, build_pipeline, compare, scores
from tests.conftest import synthetic_trips


def _split(n=600):
    df = synthetic_trips(n=n, seed=1)
    X, y = df.drop(columns=["duration"]), df["duration"]
    return train_test_split(X, y, random_state=42, test_size=0.2)


def test_compare_scores_every_candidate_and_baseline():
    result = compare(*_split())
    assert set(result["models"]) == set(CANDIDATES)
    for entry in result["models"].values():
        assert set(entry["scores"]) == {"rmse", "mae", "r2"}
        # both models learn the distance effect: far better than predicting the mean
        assert entry["scores"]["rmse"] < result["baseline"]["rmse"]
    assert result["baseline"]["r2"] == pytest.approx(0, abs=0.05)


def test_served_model_has_the_lowest_rmse():
    result = compare(*_split())
    best = min(result["models"].values(), key=lambda e: e["scores"]["rmse"])
    assert result["models"][result["served"]] is best


def test_lightgbm_is_deterministic():
    X_train, X_test, y_train, _ = _split()
    preds = []
    for _ in range(2):
        model = build_pipeline("lightgbm")
        model.fit(X_train.to_dict(orient="records"), y_train)
        preds.append(model.predict(X_test.to_dict(orient="records")))
    assert (preds[0] == preds[1]).all()


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError, match="unknown model kind"):
        build_pipeline("xgboost")


def test_scores_on_a_perfect_prediction():
    assert scores([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == {"rmse": 0.0, "mae": 0.0, "r2": 1.0}
