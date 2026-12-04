# Model card: green taxi trip duration

## Summary

| | |
|---|---|
| Task | Regression: duration of a **completed** NYC green taxi trip, in minutes |
| Model | scikit-learn pipeline: `DictVectorizer` (one-hot zones) + `LGBMRegressor` (400 trees, 63 leaves, seed 42) |
| Inputs | `PULocationID`, `DOLocationID` (zone IDs as categories), `trip_distance` (taximeter miles) |
| Training data | TLC green taxi, January 2024 (`green_tripdata_2024-01.parquet`, md5 `33f3af00…7f1b84`) |
| Registry | MLflow model `green-taxi-ride-duration`, alias `production` |
| Owner | Jeevan Dutta |

## Intended use and scope

Historical replay and a teaching example of an MLOps workflow. `trip_distance` is the distance the meter measured
during the trip, so the model is **not** a pickup-time estimator: a real booking app would not know that number
in advance.

## Data and cleaning

- 52,386 trips after cleaning (`src/preprocess.py`): duration 1-60 minutes, distance 0.1-100 miles.
- Random 80/20 split with seed 42: 41,908 training rows, 10,478 test rows.
- The training month is fixed and pinned by its md5 (DVC metadata + `src/fetch_data.py`).

## Performance (held-out 20%)

| Model | RMSE (min) | MAE (min) | R² |
|---|---|---|---|
| Predict the training mean | 8.76 | 6.44 | 0.00 |
| Linear regression | 5.07 | 3.45 | 0.67 |
| **LightGBM (served)** | **4.54** | **2.95** | **0.73** |

The test target has a mean of 13.5 and a median of 11.4 minutes.

### Slices

Produced by `uv run python -m src.slice_metrics` (`reports/slice_metrics.json`).

| Trip distance | Test rows | RMSE | MAE |
|---|---|---|---|
| < 1 mi | 1,807 | 2.62 (linear 3.54) | 1.58 |
| 1-2 mi | 3,874 | 2.93 (linear 3.30) | 2.06 |
| 2-5 mi | 3,529 | 4.83 (linear 5.32) | 3.44 |
| 5-10 mi | 1,020 | 7.83 (linear 8.29) | 5.84 |
| > 10 mi | 248 | 10.18 (linear 11.77) | 8.15 |

| Pickup zone (most frequent) | Test rows | RMSE |
|---|---|---|
| 74 | 2,324 | 3.77 |
| 75 | 1,625 | 4.19 |
| 43 | 570 | 3.74 |

The error grows with distance: long trips depend on traffic and route, which three inputs cannot capture.
Only 12% of test trips are longer than 5 miles, so the overall RMSE is dominated by short urban trips.

## Monitoring

Inputs are monitored, not accuracy: true durations are unknown at request time. Evidently compares the last
`DRIFT_WINDOW` requests with 5,000 training rows (PSI 0.25 for zones, Wasserstein for distance). A replay of 2,000
held-out trips drifted on 0 of 3 columns; a deliberately shifted batch of 1,000 (distance x2.5, three pickup zones)
on 2 of 3 in the latest run: distance and pickup zone, the two shifted inputs (an earlier run also
flagged the unchanged dropoff zone at 0.29 vs 0.25; details in [PROJECT-NOTES.md](../PROJECT-NOTES.md)).

## Limits

- One month of data; no seasonality, weather, holidays or time of day.
- LightGBM learns a curved distance effect and zone interactions, but only from three inputs; its settings are
  fixed, not tuned (tuning on this test split would flatter the numbers).
- Zones have about 250 levels, so rare zone pairs have few or no training examples, and small drift windows are noisy
  (a clean 1,000-row window already scored 0.23 against the 0.25 threshold on the dropoff zone).
- Random split, not a time split: the test trips come from the same days as the training trips, which flatters the
  error compared with predicting a later month.
