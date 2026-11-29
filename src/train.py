"""Train the taxi trip-duration model, track it with MLflow, save the artifact.

Run from the repository root: `uv run python -m src.train`
"""

import json
import os
from datetime import datetime, timezone

import joblib
import mlflow
import pandas as pd
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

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
from src.preprocess import preprocess

RANDOM_STATE = 42
TEST_SIZE = 0.2
REFERENCE_ROWS = 5000


def load_dataset() -> pd.DataFrame:
    return preprocess(pd.read_parquet(DATA_PATH))


def train_and_evaluate(df: pd.DataFrame):
    """Fit the pipeline on 80% of the data and score it on the other 20%."""
    y = df[TARGET]
    X = df.drop(columns=[TARGET])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=RANDOM_STATE, test_size=TEST_SIZE
    )
    pipeline = make_pipeline(DictVectorizer(), LinearRegression())
    pipeline.fit(X_train.to_dict(orient="records"), y_train)
    y_pred = pipeline.predict(X_test.to_dict(orient="records"))
    rmse = root_mean_squared_error(y_test, y_pred)
    return pipeline, rmse, X_train, X_test


def register(client: MlflowClient, model_info, run_id: str) -> str:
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
    )
    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME, "production", version.version
    )
    return version.version


def main() -> None:
    load_dotenv()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_dataset()
    data_md5 = md5_of(DATA_PATH)

    with mlflow.start_run() as run:
        mlflow.set_tags(
            {
                "model": "linear regression",
                "dataset": f"{COLOR}-taxi",
                "year": YEAR,
                "month": MONTH,
                "features": FEATURES,
                "target": TARGET,
                "data_md5": data_md5,
                "github_run_id": os.getenv("GITHUB_RUN_ID", "local"),
            }
        )
        mlflow.log_params(
            {
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "rows_after_cleaning": len(df),
            }
        )
        pipeline, rmse, X_train, X_test = train_and_evaluate(df)
        mlflow.log_metric("rmse", rmse)
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline, name="mlflow-model", serialization_format="skops"
        )
        version = register(MlflowClient(), model_info, run.info.run_id)

        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(pipeline, MODEL_PATH)
        X_train.sample(
            min(REFERENCE_ROWS, len(X_train)), random_state=RANDOM_STATE
        ).to_parquet(REFERENCE_PATH)
        metadata = {
            "model_name": REGISTERED_MODEL_NAME,
            "model_version": version,
            "mlflow_run_id": run.info.run_id,
            "feature_columns": FEATURES,
            "rmse": rmse,
            "rows_train": len(X_train),
            "rows_test": len(X_test),
            "data_md5": data_md5,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        METADATA_PATH.write_text(json.dumps(metadata, indent=2))
        METRICS_PATH.parent.mkdir(exist_ok=True)
        METRICS_PATH.write_text(json.dumps({"rmse": rmse}, indent=2))
        mlflow.log_artifact(str(METADATA_PATH), artifact_path="local-model")

    print(f"run {run.info.run_id} rmse={rmse:.4f} registered v{version}")


if __name__ == "__main__":
    main()
