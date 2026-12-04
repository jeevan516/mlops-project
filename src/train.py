"""Train the taxi trip-duration candidates, track them with MLflow, save the best one.

Run from the repository root: `uv run python -m src.train`

Two candidates (linear regression and LightGBM, see src/models.py) are trained on the same
features and the same split. Each gets its own MLflow run; the one with the lowest test RMSE
is registered (alias `production`) and written to models/ for the API.
"""

import json
import os
from datetime import UTC, datetime

import joblib
import mlflow
import pandas as pd
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.model_selection import train_test_split

from src.config import (
    COLOR,
    DATA_PATH,
    EXPERIMENT_NAME,
    FEATURES,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    MONTH,
    REFERENCE_PATH,
    REGISTERED_MODEL_NAME,
    TARGET,
    YEAR,
)
from src.fetch_data import md5_of
from src.models import LGBM_PARAMS, RANDOM_STATE, compare
from src.preprocess import preprocess

TEST_SIZE = 0.2
REFERENCE_ROWS = 5000
MODEL_LABELS = {"linear": "linear regression", "lightgbm": "LightGBM"}
SKOPS_TRUSTED_TYPES = [
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMRegressor",
]


def load_dataset() -> pd.DataFrame:
    return preprocess(pd.read_parquet(DATA_PATH))


def split(df: pd.DataFrame):
    y = df[TARGET]
    X = df.drop(columns=[TARGET])
    return train_test_split(X, y, random_state=RANDOM_STATE, test_size=TEST_SIZE)


def register(client: MlflowClient, model_info, run_id: str, kind: str) -> str:
    try:
        client.create_registered_model(
            name=REGISTERED_MODEL_NAME,
            tags={"framework": "scikit-learn"},
            description="Model to predict ride duration in NYC",
        )
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    version = client.create_model_version(
        name=REGISTERED_MODEL_NAME,
        source=model_info.model_uri,
        model_id=model_info.model_id,
        run_id=run_id,
        tags={"model_type": kind},
    )
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "production", version.version)
    return version.version


def main() -> None:
    load_dotenv()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_dataset()
    data_md5 = md5_of(DATA_PATH)
    X_train, X_test, y_train, y_test = split(df)
    result = compare(X_train, X_test, y_train, y_test)
    served = result["served"]

    common_tags = {
        "dataset": f"{COLOR}-taxi",
        "year": YEAR,
        "month": MONTH,
        "features": FEATURES,
        "target": TARGET,
        "data_md5": data_md5,
        "github_run_id": os.getenv("GITHUB_RUN_ID", "local"),
    }
    served_run_id, version = None, None
    for kind, entry in result["models"].items():
        with mlflow.start_run(run_name=kind) as run:
            mlflow.set_tags({**common_tags, "model": MODEL_LABELS[kind], "served": kind == served})
            params = {
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "rows_after_cleaning": len(df),
            }
            if kind == "lightgbm":
                params.update({f"lgbm_{k}": v for k, v in LGBM_PARAMS.items()})
            mlflow.log_params(params)
            mlflow.log_metrics(entry["scores"])
            mlflow.log_metrics({f"baseline_{k}": v for k, v in result["baseline"].items()})
            model_info = mlflow.sklearn.log_model(
                sk_model=entry["pipeline"],
                name="mlflow-model",
                serialization_format="skops",
                # LightGBM's own classes: created by this script, safe to load back.
                skops_trusted_types=SKOPS_TRUSTED_TYPES,
            )
            if kind == served:
                served_run_id = run.info.run_id
                version = register(MlflowClient(), model_info, served_run_id, kind)

    best = result["models"][served]
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best["pipeline"], MODEL_PATH)
    X_train.sample(min(REFERENCE_ROWS, len(X_train)), random_state=RANDOM_STATE).to_parquet(
        REFERENCE_PATH
    )
    metadata = {
        "model_name": REGISTERED_MODEL_NAME,
        "model_type": served,
        "model_version": version,
        "mlflow_run_id": served_run_id,
        "feature_columns": FEATURES,
        "rmse": best["scores"]["rmse"],
        "mae": best["scores"]["mae"],
        "r2": best["scores"]["r2"],
        "rows_train": len(X_train),
        "rows_test": len(X_test),
        "data_md5": data_md5,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    METRICS_PATH.parent.mkdir(exist_ok=True)
    # "rmse" is the served model's RMSE: the regression gate in train.yaml compares it.
    metrics = {
        "rmse": best["scores"]["rmse"],
        "served": served,
        "baseline": result["baseline"],
        **{kind: entry["scores"] for kind, entry in result["models"].items()},
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    for kind, entry in result["models"].items():
        s = entry["scores"]
        print(f"{kind:9s} rmse={s['rmse']:.4f} mae={s['mae']:.4f} r2={s['r2']:.4f}")
    b = result["baseline"]
    print(f"baseline  rmse={b['rmse']:.4f} mae={b['mae']:.4f} r2={b['r2']:.4f}")
    print(f"served: {served} (registered v{version})")


if __name__ == "__main__":
    main()
