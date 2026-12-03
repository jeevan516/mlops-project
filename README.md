# Green Taxi Trip Duration: MLOps Workflow

[![CI](https://github.com/jeevan516/mlops-project/actions/workflows/ci.yml/badge.svg)](https://github.com/jeevan516/mlops-project/actions/workflows/ci.yml)
[![Train](https://github.com/jeevan516/mlops-project/actions/workflows/train.yaml/badge.svg)](https://github.com/jeevan516/mlops-project/actions/workflows/train.yaml)
[![CD](https://github.com/jeevan516/mlops-project/actions/workflows/cd.yml/badge.svg)](https://github.com/jeevan516/mlops-project/actions/workflows/cd.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![uv](https://img.shields.io/badge/deps-uv-purple)

A notebook that predicts how long an NYC green taxi trip took, turned into a small but complete MLOps workflow:
the training data is pinned with DVC, every run is tracked and registered in MLflow, GitHub Actions retrains the
model and blocks regressions, a FastAPI service serves it, and Evidently, Prometheus and Grafana watch what the API
is asked. The API image is published to GitHub Container Registry with an SBOM and build provenance.

> **Scope.** The model predicts the duration of a **completed** trip: `trip_distance` is the taximeter distance,
> not something known at pickup. The API replays historical trips.

## Results

Held-out 20% of January 2024 (10,478 trips, seed 42):

| Model | RMSE (min) | MAE (min) |
|---|---|---|
| Predict the training mean | 8.76 | 6.44 |
| **Linear regression (served)** | **5.07** | **3.45** |

| Monitoring check (Evidently) | Rows | Columns drifted |
|---|---|---|
| Replay of held-out trips | 2,000 | 0 of 3 |
| Shifted batch (distance x2.5, three pickup zones) | 1,000 | 3 of 3 |

Error by trip length, honest limits and the data are in the [model card](docs/model-card.md). How the numbers
were measured, and what went wrong on the way, is in [PROJECT-NOTES.md](PROJECT-NOTES.md).

## Architecture

```mermaid
flowchart LR
    TLC[(TLC parquet<br/>Jan 2024)] -->|md5 check| DVC[DVC stage<br/>src/train.py]
    DVC --> MLF[(MLflow<br/>run + registry<br/>alias production)]
    DVC --> ART[models/<br/>model, metadata,<br/>reference sample]
    ART -->|mounted| API[FastAPI<br/>/predict /metrics]
    API --> LOG[request log]
    LOG --> EV[Evidently drift]
    EV -->|gauges| API
    API --> PROM[Prometheus]
    PROM --> GRAF[Grafana]
    GHA{{GitHub Actions}} -->|retrain + gate| DVC
    GHA -->|image| GHCR[(GHCR)]
```

Components, the request path and the decisions behind them: [docs/architecture.md](docs/architecture.md) and
[docs/adr/](docs/adr/README.md).

## Quick start

Needs [uv](https://docs.astral.sh/uv/) 0.13.5+ and Docker. On Windows without `make`, run the command shown
in the [Makefile](Makefile) for each target.

```bash
make setup             # uv sync --locked
make check             # ruff + pytest (no data needed: tests use a tiny synthetic model)
make up                # MLflow, API, Prometheus, Grafana
make train             # download + verify data, dvc repro, log to MLflow
make restart-api       # the API reads models/ at start-up
make traffic           # replay 2,000 held-out trips
make drift             # Evidently -> Prometheus gauges
make traffic-shifted && make drift
```

| Service | URL |
|---|---|
| API docs | <http://127.0.0.1:8097/docs> |
| MLflow | <http://127.0.0.1:5031> |
| Prometheus targets | <http://127.0.0.1:9111/targets> |
| Grafana (admin / admin, local only) | <http://127.0.0.1:3011> (dashboard "Green Taxi Duration API") |

```bash
curl -X POST http://127.0.0.1:8097/predict -H "Content-Type: application/json" \
  -d '{"PULocationID": 74, "DOLocationID": 42, "trip_distance": 1.9}'
# {"predicted_duration_minutes":10.54,"model_version":"1"}
```

Or pull the published image: `docker pull ghcr.io/jeevan516/mlops-project-api:latest` (see
[docs/deployment.md](docs/deployment.md)).

## Repository layout

```text
src/                 fetch_data, preprocess, train, api, monitoring, slice_metrics, send_requests, check_api
tests/               preprocessing, API (TestClient) and drift tests on a synthetic model
data/                DVC pointer for the TLC file (the parquet itself is not in git)
models/              DVC output: model.joblib, model_metadata.json, reference.parquet (not in git)
reports/             train_metrics.json (DVC metric, in git), slice_metrics.json
monitoring/          Prometheus config, Grafana provisioning + dashboard, Evidently reports
docs/                architecture, model card, deployment, decision records (adr/)
.github/workflows/   ci.yml (lint + tests), train.yaml (retrain + gate), cd.yml (image to GHCR)
docker-compose.yaml  local stack; portainer-stack.yaml is the same without build:
dvc.yaml, dvc.lock   the training stage
solution/            the template's Iris reference solution, untouched
```

## Engineering practices

- **Reproducible training:** locked dependencies (`uv.lock`), a pinned Python, a DVC stage, a fixed seed, and the
  training file checked against its DVC md5 before use.
- **Tracked and registered:** every run logs params, RMSE, the data md5 and the GitHub run ID to MLflow and registers
  a model version under the `production` alias.
- **Regression gate:** `train.yaml` retrains from scratch on every push and pull request, and fails if RMSE is more
  than 2% worse than the metric committed with that code.
- **Tests:** 18 tests (preprocessing, API, drift) with a 90% coverage floor in CI; ruff lint and format checks.
- **Delivery:** `cd.yml` publishes `ghcr.io/jeevan516/mlops-project-api` tagged with the commit SHA, with an SBOM and
  provenance attestation, and a Grype vulnerability scan.
- **Validated input and safe defaults:** Pydantic ranges on every field; all ports on 127.0.0.1.

## Known limits

- One month of data, a random split (not by time), and a linear model on three inputs. Error grows with distance
  (RMSE 3.3 under 2 miles, 11.8 over 10 miles).
- Monitoring watches inputs only: true durations are unknown at request time, so live accuracy is not measured.
- Drift runs when `POST /monitoring/drift` is called; there is no scheduler or alert that retrains automatically.
- The published image needs a `models/` folder mounted to serve predictions ([ADR-0003](docs/adr/0003-model-mounted-not-baked.md)).
- No public demo: everything listens on localhost ([ADR-0005](docs/adr/0005-localhost-only-ports.md)).

## Mapping to the assignment

The task is in [project-description.md](project-description.md).

| Deliverable | Where |
|---|---|
| Training code outside the notebook | [src/train.py](src/train.py), [src/preprocess.py](src/preprocess.py) |
| Training data versioned with DVC | [dvc.yaml](dvc.yaml), [data/green_tripdata_2024-01.parquet.dvc](data/green_tripdata_2024-01.parquet.dvc) |
| Runs and artifacts tracked with MLflow | `src/train.py`; experiment `green-taxi-monitoring`, model `green-taxi-ride-duration` |
| Retraining automated with GitHub Actions | [.github/workflows/train.yaml](.github/workflows/train.yaml) |
| Model served through an API | [src/api.py](src/api.py) |
| Monitoring with Evidently, Prometheus and Grafana | [src/monitoring.py](src/monitoring.py), [monitoring/](monitoring/) |
| Baseline and shifted traffic | [src/send_requests.py](src/send_requests.py), reports in `monitoring/reports/` |
