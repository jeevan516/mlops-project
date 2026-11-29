# MLOps Project: project notes

_Last updated: 29 Nov 2026_

## Project
Turn the supplied green taxi notebook (linear regression, trip duration in minutes from pickup zone, dropoff zone and distance, January 2024) into a small, reproducible MLOps workflow. Scope note: the model uses completed trips, so `trip_distance` is the taximeter distance. The API replays historical trips.

## What I built
- **Training code** in `src/` (`preprocess.py`, `train.py`, `config.py`). Same cleaning, split (seed 42, 80/20) and pipeline (`DictVectorizer` + `LinearRegression`) as the notebook. I did not rerun the notebook, so the metric is from my code only.
- **DVC** at the repo root: `data/green_tripdata_2024-01.parquet.dvc` (md5 `33f3af0093a4bea95512fbd0df7f1b84`, 1.36 MB) and a `train` stage in `dvc.yaml` with the model folder as output and `reports/train_metrics.json` as a git-tracked metric. There is no DVC remote.
- **MLflow**: experiment `green-taxi-monitoring`, params, `rmse`, the skops model, tags including the data md5, and the registered model `green-taxi-ride-duration` with alias `production`. The Docker stack runs an MLflow server on 5031 with proxied artifacts; locally training logs to it through `.env`. In CI it logs to a local sqlite file.
- **API** (`src/api.py`): `POST /predict` (validated zone IDs 1-265, distance 0.1-100 miles), `/health`, `/metrics`, and `POST /monitoring/drift`. Every prediction is appended to `monitoring/requests.csv`.
- **Prometheus metrics**: request counter, latency histogram, predicted-duration histogram, input-distance histogram, and gauges for the Evidently drift share and per-column drift score.
- **Grafana**: one provisioned dashboard, "Green Taxi Duration API", 8 panels (requests served, req/s, latency p95 and average, average predicted duration, average input distance, drift share gauge, drift score per column, rows in drift window).
- **Evidently**: `DataDriftPreset` on the three inputs, reference = 5,000 rows sampled from the training split (saved at training time as `models/reference.parquet`), current = the last 1,000 logged requests. HTML reports and JSON summaries are in `monitoring/reports/`.
- **CI**: `.github/workflows/train.yaml`.

## Steps and measurements
1. Training on 52,386 cleaned rows (41,908 train, 10,478 test): **RMSE 5.07 minutes**. A cold first run took about 6 minutes because of slow Python imports and a `uv export` MLflow runs when it logs a model. A warm run took 37 seconds.
2. API example: pickup 74, dropoff 42, 1.9 miles gives 10.54 minutes.
3. Baseline batch: 2,000 held-out test trips, sent in about 2 minutes. Prometheus showed 2,000 on `api_prediction_requests_total` and a p95 latency of about 0.2 s over the batch window (the box was busy, so this is not a clean latency number).
4. Shifted batch: 1,000 test trips with distance x2.5 (capped at 100) and pickups limited to zones 132, 138 and 1.
5. Drift results (Evidently, PSI for zones with threshold 0.25, Wasserstein for distance):

| Batch | Rows | trip_distance | PULocationID | DOLocationID | Drifted |
|---|---|---|---|---|---|
| Baseline | 2,000 | 0.03 | 0.09 | 0.15 | 0 of 3 |
| Shifted | 1,000 | 1.66 | 14.0 | 0.29 | 3 of 3 |

The dropoff zone was not changed on purpose. Its score of 0.29 on the shifted batch is sampling noise: the 1,000-row baseline window already scored 0.23 against the 0.25 threshold. Zones have about 250 levels, so small samples are noisy. I would read the pickup zone and distance as the real signal.
6. Memory: API about 250 MB, Grafana about 280 MB, Prometheus about 30 MB, MLflow about 0.8 GB after start.

## Problems and fixes
- **Default drift test flagged a clean batch.** With Jensen-Shannon (threshold 0.1) on zone IDs, a 500-row and a 2,000-row sample of the training month both reported drift (score 0.13 to 0.26). I switched categorical columns to PSI with 0.25 and wrote that in `src/monitoring.py`.
- **`dvc repro` failed on Windows**: MLflow prints an emoji and the pipe uses cp1252. Fix: `PYTHONUTF8=1`. The failed attempt had already logged a run and registered version 1, so I recreated my own MLflow volume to get a clean history.
- **`dvc repro` after deleting `dvc.lock` did nothing**: DVC restored the outputs from its run cache. `--force` retrains.
- **DVC ignored the metrics file**: metrics are cached and git-ignored by default. I set `cache: false` so the metric is in git.
- **Bind mount went stale**: DVC recreates `models/`, so the API container kept the old (deleted) folder. Restart the API container after training.
- **MLflow memory**: the server with 4 workers used 2.1 GB. I set `--workers 1` and a 1.5 GB limit; with a 1 GB limit it thrashed at startup.
- **CI data**: the data has no DVC remote, and I did not want to commit a 1.4 MB binary or add cloud credentials. CI downloads the same public TLC file and fails if its md5 differs from the one in the `.dvc` file, so the training input is still pinned.
- I generated the first baseline report from the wrong window (it included the shifted rows) and regenerated it with `--first 2000`.

## What I would do next
- Add a DVC remote (S3 or similar) so CI uses `dvc pull` instead of a download.
- Log the drift summary to MLflow and trigger retraining from the drift gauge with a Prometheus alert.
- Use a larger reference and several months of data; compare a February batch as natural drift.
- Add ground truth (real trip duration) to the request log to monitor error, not only inputs.
- Run the drift computation outside the API process so a large window does not block a prediction worker.
