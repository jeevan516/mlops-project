import pandas as pd

PAYLOAD = {"PULocationID": 74, "DOLocationID": 42, "trip_distance": 1.9}


def test_health_reports_model(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "model_version": "test",
        "model_type": "linear",
        "rmse": 1.5,
    }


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
    text = client.get("/metrics").text
    assert "api_drift_share" in text
    assert "api_drift_detected" in text and "api_drift_columns_drifted" in text


def test_metrics_expose_model_info_and_http_metrics(client):
    client.post("/predict", json={"PULocationID": 74, "DOLocationID": 42, "trip_distance": 2.0})
    client.get("/health")
    text = client.get("/metrics").text
    assert 'api_model_info{model="linear",trained_at="unknown",version="test"} 1.0' in text
    assert "api_model_test_rmse_minutes 1.5" in text
    assert 'api_http_requests_total{endpoint="/predict",method="POST",status="200"}' in text
    assert (
        'api_http_request_duration_seconds_bucket{endpoint="/health",le="0.001",method="GET"}'
        in text
    )
    assert "api_prediction_errors_total" in text


def test_http_metrics_count_validation_errors_and_unknown_paths(client):
    client.post("/predict", json={"PULocationID": 0, "DOLocationID": 42, "trip_distance": 2.0})
    client.get("/no-such-page")
    text = client.get("/metrics").text
    assert 'api_http_requests_total{endpoint="/predict",method="POST",status="422"}' in text
    assert 'api_http_requests_total{endpoint="other",method="GET",status="404"}' in text


def test_prediction_error_is_counted(client, monkeypatch):
    import src.api as api

    class Broken:
        def predict(self, _):
            raise RuntimeError("boom")

    before = api.PREDICTION_ERRORS._value.get()
    monkeypatch.setattr(api, "MODEL", Broken())
    r = client.post("/predict", json={"PULocationID": 74, "DOLocationID": 42, "trip_distance": 2.0})
    assert r.status_code == 500
    assert api.PREDICTION_ERRORS._value.get() == before + 1
