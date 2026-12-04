# Architecture

The system has two halves: an **offline** path that turns one month of TLC data into a versioned model,
and an **online** path that serves the model and watches what it is asked.

```mermaid
flowchart LR
    subgraph offline["Offline: training (dvc repro)"]
        TLC[(TLC green taxi<br/>Jan 2024 parquet)] -->|fetch_data: md5 check| DATA[data/*.parquet<br/>DVC-tracked]
        DATA --> PRE[preprocess.py<br/>duration 1-60 min, distance 0.1-100 mi]
        PRE --> TRAIN[train.py<br/>linear + LightGBM side by side<br/>80/20 split, seed 42<br/>lower RMSE is served]
        TRAIN --> MLF[(MLflow<br/>run, skops model,<br/>registry alias 'production')]
        TRAIN --> ART[models/<br/>model.joblib, metadata,<br/>reference.parquet]
        TRAIN --> MET[reports/train_metrics.json<br/>in git]
    end
    subgraph online["Online: docker compose (127.0.0.1)"]
        ART -->|mounted read-only| API[FastAPI :8097<br/>/predict /health /metrics]
        API --> LOG[monitoring/requests.csv]
        LOG -->|POST /monitoring/drift| EV[Evidently<br/>DataDriftPreset]
        EV -->|gauges| API
        API -->|scrape /metrics| PROM[Prometheus :9111]
        PROM --> GRAF[Grafana :3011<br/>8-panel dashboard]
    end
    subgraph cicd["GitHub Actions"]
        CI[ci.yml: ruff + pytest] --- TRY[train.yaml: fetch, dvc repro,<br/>regression gate, smoke test]
        TRY --- CD[cd.yml: image to GHCR<br/>SBOM + provenance + scan]
    end
```

## Components

| Component | Code | Role |
|---|---|---|
| Data fetch | `src/fetch_data.py` | Downloads the public TLC file and refuses it if its md5 differs from `data/*.parquet.dvc` |
| Preprocessing | `src/preprocess.py` | Duration in minutes, outlier filters, zone IDs as categorical strings (same behaviour as the notebook) |
| Training | `src/train.py`, `src/models.py`, `dvc.yaml` | One DVC stage; trains linear regression and LightGBM on the same split, logs each (params, RMSE/MAE/R², skops model, data md5) to its own MLflow run, registers the better one and points alias `production` at it |
| Serving | `src/api.py` | Validated input (zones 1-265, distance 0.1-100 mi); every prediction is appended to the request log |
| Drift | `src/monitoring.py` | Evidently on the last `DRIFT_WINDOW` requests vs a 5,000-row reference sampled from the training split |
| Metrics | `src/api.py` | Request counter, latency / prediction / distance histograms, drift share and per-column drift gauges |
| Dashboards | `monitoring/grafana/` | Provisioned datasource and the "Green Taxi Duration API" dashboard |

## Data flow of one prediction

1. Client posts `{PULocationID, DOLocationID, trip_distance}` to `/predict`.
2. Pydantic validates the ranges; invalid input gets `422`.
3. The pipeline predicts minutes; the row and the prediction are appended to `monitoring/requests.csv`
   under a lock (the API runs several threads).
4. Counters and histograms are updated; Prometheus scrapes `/metrics` every 5 s.
5. `POST /monitoring/drift` (run by hand or a scheduler) recomputes drift on the latest window and sets the gauges
   Grafana shows.

## Decisions

The reasons behind the main choices are recorded as short ADRs in [adr/](adr/).
