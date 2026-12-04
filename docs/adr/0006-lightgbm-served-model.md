# 0006: LightGBM replaces linear regression as the served model

**Status:** accepted

## Situation

The notebook's linear regression assumes duration grows in a straight line with distance and that a zone adds the
same minutes to every trip. The model card showed where that breaks: RMSE 11.8 on trips over 10 miles.

## Decision

`src/train.py` trains both candidates on the same features, cleaning and seeded 80/20 split, logs each to its own
MLflow run, and serves the one with the lower test RMSE. LightGBM uses fixed, untuned settings (400 trees, learning
rate 0.05, 63 leaves, `deterministic=True`, one thread) so the result is repeatable and the test split is not used
for tuning.

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear regression | 5.07 | 3.45 | 0.67 |
| LightGBM | 4.54 | 2.95 | 0.73 |

LightGBM is better in every trip-length band and in the three busiest pickup zones.

## Consequences

- The committed metric in `reports/train_metrics.json` drops from 5.0688 to 4.5449, so the regression gate
  ([0004](0004-metric-in-git-regression-gate.md)) now protects the better number.
- The image needs `lightgbm` (in `uv.lock`). The skops artifact in MLflow lists LightGBM's classes as trusted types.
- If a future change makes linear regression win again, it is served automatically; the `model_type` in
  `models/model_metadata.json`, `/health` and the `api_model_info` metric shows which one is live.
