# Model card: green taxi trip duration

## Summary

| | |
|---|---|
| Task | Regression: duration of a **completed** NYC green taxi trip, in minutes |
| Model | scikit-learn pipeline: `DictVectorizer` (one-hot zones) + `LinearRegression` |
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

| Model | RMSE (min) | MAE (min) |
|---|---|---|
| Predict the training mean | 8.76 | 6.44 |
| **Linear regression (served)** | **5.07** | **3.45** |

The test target has a mean of 13.5 and a median of 11.4 minutes.

### Slices

Produced by `uv run python -m src.slice_metrics` (`reports/slice_metrics.json`).

| Trip distance | Test rows | RMSE | MAE |
|---|---|---|---|
| < 1 mi | 1,807 | 3.54 | 2.83 |
| 1-2 mi | 3,874 | 3.30 | 2.37 |
| 2-5 mi | 3,529 | 5.32 | 3.74 |
| 5-10 mi | 1,020 | 8.29 | 6.16 |
| > 10 mi | 248 | 11.77 | 9.57 |

| Pickup zone (most frequent) | Test rows | RMSE |
|---|---|---|
| 74 | 2,324 | 3.98 |
| 75 | 1,625 | 4.49 |
| 43 | 570 | 4.43 |

The error grows with distance: long trips depend on traffic and route, which three inputs cannot capture.
Only 12% of test trips are longer than 5 miles, so the overall RMSE is dominated by short urban trips.

## Monitoring

Inputs are monitored, not accuracy: true durations are unknown at request time. Evidently compares the last
`DRIFT_WINDOW` requests with 5,000 training rows (PSI 0.25 for zones, Wasserstein for distance). A replay of 2,000
held-out trips drifted on 0 of 3 columns; a deliberately shifted batch of 1,000 (distance x2.5, three pickup zones)
on 3 of 3 (details in [PROJECT-NOTES.md](../PROJECT-NOTES.md)).

## Limits

- One month of data; no seasonality, weather, holidays or time of day.
- Linear model: the relation between distance and duration is assumed straight and the same in every zone pair.
- Zones have about 250 levels, so rare zone pairs have few or no training examples, and small drift windows are noisy
  (a clean 1,000-row window already scored 0.23 against the 0.25 threshold on the dropoff zone).
- Random split, not a time split: the test trips come from the same days as the training trips, which flatters the
  error compared with predicting a later month.
