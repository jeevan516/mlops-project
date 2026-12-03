import pandas as pd

PAYLOAD = {"PULocationID": 74, "DOLocationID": 42, "trip_distance": 1.9}


def test_health_reports_model(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": "test", "rmse": 1.5}


def test_predict_returns_minutes(client):
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "test"
    assert 0 < body["predicted_duration_minutes"] < 60


def test_longer_trip_predicts_longer(client):
    short = client.post("/predict", json=PAYLOAD).json()["predicted_duration_minutes"]
    long = client.post("/predict", json={**PAYLOAD, "trip_distance": 9}).json()[
        "predicted_duration_minutes"
    ]
    assert long > short


def test_predict_logs_the_request(client):
    from src.api import LOG_PATH

    client.post("/predict", json=PAYLOAD)
    log = pd.read_csv(LOG_PATH)
    assert len(log) == 1
    assert {"timestamp", "PULocationID", "DOLocationID", "trip_distance", "prediction"} <= set(
        log.columns
    )


def test_rejects_invalid_input(client):
    for bad in (
        {**PAYLOAD, "trip_distance": -1},
        {**PAYLOAD, "trip_distance": 500},
        {**PAYLOAD, "PULocationID": 0},
        {**PAYLOAD, "DOLocationID": 300},
        {"PULocationID": 74},
    ):
        assert client.post("/predict", json=bad).status_code == 422, bad


def test_metrics_exposes_counters(client):
    client.post("/predict", json=PAYLOAD)
    text = client.get("/metrics").text
    for name in (
        "api_prediction_requests_total",
        "api_prediction_latency_seconds",
        "api_predicted_duration_minutes",
        "api_input_trip_distance_miles",
    ):
        assert name in text


def test_drift_needs_requests_first(client):
    assert client.post("/monitoring/drift").status_code == 409


def test_drift_after_enough_requests(client):
    for _ in range(25):
        client.post("/predict", json=PAYLOAD)
    r = client.post("/monitoring/drift")
    assert r.status_code == 200
    summary = r.json()
    assert summary["rows_current"] == 25
    assert set(summary["columns"]) == {"PULocationID", "DOLocationID", "trip_distance"}
    assert "api_drift_share" in client.get("/metrics").text
