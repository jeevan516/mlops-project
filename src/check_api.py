"""Smoke test: health, a valid prediction, a rejected request, and the drift endpoint.

uv run python -m src.check_api
No server needed. It uses a temporary request log, so monitoring history is untouched.
"""

import os
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    os.environ["REQUEST_LOG_PATH"] = os.path.join(tmp, "requests.csv")

    from fastapi.testclient import TestClient

    from src.api import app

    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200 and health.json()["status"] == "ok", health.text

    payload = {"PULocationID": 74, "DOLocationID": 42, "trip_distance": 1.9}
    ok = client.post("/predict", json=payload)
    assert ok.status_code == 200, ok.text
    minutes = ok.json()["predicted_duration_minutes"]
    assert 0 < minutes < 120, minutes
    print("prediction:", ok.json())

    bad = client.post("/predict", json={**payload, "trip_distance": -1})
    assert bad.status_code == 422, bad.text

    assert client.post("/monitoring/drift").status_code == 409  # too few rows yet
    for _ in range(25):
        client.post("/predict", json=payload)
    drift = client.post("/monitoring/drift")
    assert drift.status_code == 200, drift.text
    print("drift share:", drift.json()["drift_share"])

    assert "api_prediction_requests_total" in client.get("/metrics").text
    print("API smoke check passed")
