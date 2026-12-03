# 0001: Zone drift uses PSI 0.25

**Status:** accepted

## Situation

Evidently's default test for categorical columns is Jensen-Shannon distance with threshold 0.1. Pickup and dropoff
zones have about 250 levels. Two clean samples of the training month itself (500 and 2,000 rows) were flagged as
drifted, with scores from 0.13 to 0.26. A monitor that alarms on its own training data is useless.

## Decision

Categorical columns use the Population Stability Index with 0.25, the usual "significant shift" threshold.
`trip_distance` keeps Evidently's default numeric test. The choice and its reason are written in `src/monitoring.py`.

## Consequences

- The replay of 2,000 held-out trips shows 0 of 3 columns drifted; the shifted batch shows 3 of 3.
- Small windows are still noisy: a clean 1,000-row window scored 0.23 on the dropoff zone, close to the threshold.
  Pickup zone and distance are the reliable signals; decisions should use windows of 1,000+ requests.
