# Deployment

Everything runs on one PC with Docker Desktop. Every port is published on `127.0.0.1` only.

## Services

| Service | Image | Port | Notes |
|---|---|---|---|
| mlflow | `mlops-project-api:latest` | 5031 | sqlite backend + proxied artifacts in the `mlflow-data` volume; 2 workers, 2 GB limit |
| api | `mlops-project-api:latest` (or `ghcr.io/jeevan516/mlops-project-api`) | 8097 | mounts `./models` read-only and `./monitoring` for the request log |
| prometheus | `prom/prometheus:v3.15.0` | 9111 | scrapes `api:8097/metrics` every 5 s |
| grafana | `grafana/grafana:13.2.3` | 3011 | provisioned datasource and dashboard; login admin / admin (local only) |

## Option 1: docker compose

```bash
make up                 # docker compose up -d --build
make train              # fetch data, dvc repro (logs to MLflow on :5031 when .env says so)
make restart-api        # the API reads models/ at start-up
make traffic && make drift
make down               # volumes are kept
```

Set `MLFLOW_TRACKING_URI=http://127.0.0.1:5031` in `.env` to log local training runs to the stack's MLflow.

## Option 2: Portainer

`portainer-stack.yaml` is the same stack without `build:`. Its header lists the steps: build the image once
(`docker compose build api`), train once so `./models` exists, then add the stack in Portainer with the name
`mlops-project` (so it reuses the existing volumes).

## Option 3: the published image

After a push to `main`, `cd.yml` publishes the API image to GitHub Container Registry:

```bash
docker pull ghcr.io/jeevan516/mlops-project-api:latest
docker run --rm -p 127.0.0.1:8097:8097 \
  -v "$PWD/models:/app/models:ro" -v "$PWD/monitoring:/app/monitoring" \
  ghcr.io/jeevan516/mlops-project-api:latest
```

The image carries code and locked dependencies, not the model (see
[ADR-0003](adr/0003-model-mounted-not-baked.md)). Each image is tagged with the full commit SHA, has an SBOM and
build provenance attached, and is scanned with Grype (report only).

## After retraining

DVC recreates `models/`, which leaves a running container holding the old, deleted folder. Restart the API
(`make restart-api`). `GET /health` shows the model version and RMSE it loaded.
