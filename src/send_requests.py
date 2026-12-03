"""Replay January trips against the API: a baseline batch or a shifted one.

uv run python -m src.send_requests --n 500
uv run python -m src.send_requests --n 500 --shifted
"""

import argparse

import requests
from sklearn.model_selection import train_test_split

from src.config import TARGET
from src.train import RANDOM_STATE, TEST_SIZE, load_dataset


def build_batch(n: int, shifted: bool):
    """Take n rows of the held-out test split; optionally shift them."""
    df = load_dataset()
    _, test = train_test_split(df, random_state=RANDOM_STATE, test_size=TEST_SIZE)
    batch = test.sample(n, random_state=7).drop(columns=[TARGET]).reset_index(drop=True)
    if shifted:
        # Long trips from a few pickup zones: 2.5x distance, airport-like pickups.
        batch["trip_distance"] = (batch["trip_distance"] * 2.5).clip(upper=100)
        zones = ["132", "138", "1"]
        batch["PULocationID"] = [zones[i % len(zones)] for i in range(len(batch))]
    return batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--shifted", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:8097")
    args = parser.parse_args()

    batch = build_batch(args.n, args.shifted)
    ok = 0
    with requests.Session() as session:
        for row in batch.to_dict(orient="records"):
            payload = {
                "PULocationID": int(row["PULocationID"]),
                "DOLocationID": int(row["DOLocationID"]),
                "trip_distance": float(row["trip_distance"]),
            }
            response = session.post(f"{args.url}/predict", json=payload, timeout=10)
            response.raise_for_status()
            ok += 1
    print(f"sent {ok} {'shifted' if args.shifted else 'baseline'} requests")


if __name__ == "__main__":
    main()
