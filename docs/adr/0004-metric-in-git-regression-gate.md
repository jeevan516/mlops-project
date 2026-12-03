# 0004: Training metric in git, used as a regression gate

**Status:** accepted

## Situation

DVC caches metric files and git-ignores them by default, so `reports/train_metrics.json` did not show up in git, and
there was nothing to compare a retrained model with.

## Decision

The metric is declared with `cache: false` in `dvc.yaml`, so it is committed. `train.yaml` retrains from scratch,
then compares the new RMSE with the committed one and fails when it is more than 2% worse.

## Consequences

- Every commit records the RMSE it produced, and `git log -p reports/train_metrics.json` is the model's history.
- The gate only catches regressions caused by code or dependency changes on the same month of data. A different
  month would need a new baseline.
