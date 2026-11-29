# Green Taxi Trip Duration: MLOps Project

The supplied notebook (`01-train-ml-model.ipynb`) trains a linear regression on one month of NYC green taxi trips (January 2024) to predict trip duration in minutes from pickup zone, dropoff zone and distance. I turned it into a small MLOps workflow: training code in `src/`, data versioned with DVC, runs tracked in MLflow, a GitHub Actions retraining job, a FastAPI prediction API, and monitoring with Prometheus, Grafana and Evidently.

The model predicts the duration of a completed trip, so `trip_distance` is the taximeter distance, not an estimate known at pickup. The API replays historical trips.

The `solution/` folder (Iris) is the template's reference and is untouched. More detail and measurements are in [PROJECT-NOTES.md](PROJECT-NOTES.md).

```mermaid
flowchart TD
    A["green_tripdata_2024-01.parquet (DVC)"] --> B["dvc repro: src/train.py"]
    B --> C["MLflow run + registered model"]
    B --> D["models/model.joblib, reference.parquet"]
    D --> E["FastAPI /predict"]
    E --> F["Prometheus /metrics"]
    E --> G["monitoring/requests.csv"]
    F --> H["Grafana dashboard"]
    G --> I["Evidently drift report"]
    I --> F
```

## Layout

| Path | What it is |
|---|---|
| `src/train.py`, `src/preprocess.py` | Training and cleaning, moved out of the notebook |
| `src/fetch_data.py` | Downloads the TLC file and checks it against the DVC md5 |
| `src/api.py` | FastAPI app: `/predict`, `/health`, `/metrics`, `/monitoring/drift` |
| `src/monitoring.py`, `src/generate_report.py` | Evidently drift on the request log |
| `src/send_requests.py` | Sends a baseline or a deliberately shifted batch to the API |
| `src/check_api.py` | Smoke test, used in CI |
| `dvc.yaml`, `data/*.dvc` | DVC stage and data pointer (repo root) |
| `docker-compose.yaml`, `portainer-stack.yaml`, `Dockerfile` | MLflow, API, Prometheus, Grafana |
| `monitoring/` | Prometheus config, Grafana provisioning and dashboard, Evidently reports |
| `.github/workflows/train.yaml` | Retraining workflow |

## Run it

Needs uv and Docker Desktop. All ports are on 127.0.0.1.

```bash
uv sync --locked
docker compose build
docker compose up -d                       # MLflow, API, Prometheus, Grafana
uv run python -m src.fetch_data            # get the data, verify md5
echo "MLFLOW_TRACKING_URI=http://127.0.0.1:5031" > .env
PYTHONUTF8=1 uv run dvc repro              # train, log to MLflow, write models/
docker restart mlops-project-api-1         # API reads models/ at startup
uv run python -m src.send_requests --n 2000             # baseline batch
curl -X POST 127.0.0.1:8097/monitoring/drift            # Evidently -> Prometheus gauges
uv run python -m src.send_requests --n 1000 --shifted   # shifted batch
curl -X POST 127.0.0.1:8097/monitoring/drift
uv run python -m src.generate_report --name shifted_report --last 1000
```

Without Docker: `uv run python -m src.train` logs to a local `mlflow.db`, and `uv run python -m src.check_api` runs the smoke test.

| Service | URL |
|---|---|
| MLflow | <http://127.0.0.1:5031> |
| API docs | <http://127.0.0.1:8097/docs> |
| Prometheus targets | <http://127.0.0.1:9111/targets> |
| Grafana (admin / admin) | <http://127.0.0.1:3011> (dashboard "Green Taxi Duration API") |

Example request:

```bash
curl -X POST http://127.0.0.1:8097/predict -H "Content-Type: application/json" \
  -d '{"PULocationID": 74, "DOLocationID": 42, "trip_distance": 1.9}'
# {"predicted_duration_minutes":10.54,"model_version":"1"}
```

The Docker images are tagged `mlops-project-api:latest` (used by both `api` and `mlflow`), `prom/prometheus:v3.15.0` and `grafana/grafana:13.2.3`. `portainer-stack.yaml` is the same stack without `build:`; its header says how to use it.

## Results

- Test RMSE: 5.07 minutes (41,908 train rows, 10,478 test rows, seed 42).
- Baseline batch of 2,000 held-out trips against the training reference: 0 of 3 columns drifted.
- Shifted batch of 1,000 (distance x2.5, pickups from three zones): 3 of 3 drifted. Reports: `monitoring/reports/baseline_report.html` and `shifted_report.html`.

## CI

`train.yaml` runs on pushes to main, pull requests and manual dispatch: `uv sync --locked`, fetch the data and verify the DVC md5, `uv run dvc repro` (training logged to a local MLflow store), print metrics, run the API smoke check, upload the model and MLflow store as an artifact. The DVC data has no remote, so CI downloads the same public TLC file and checks its hash.
