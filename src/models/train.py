"""
Train stage: train a model, log everything to MLflow, save artifact.
"""
import json
import logging
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.data.split import holdout_split
from src.utils.config import load_params
from src.utils.mlflow_utils import setup_mlflow

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_model(params: dict):
    model_type = params["train"]["model_type"]
    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=params["train"]["n_estimators"],
            max_depth=params["train"]["max_depth"],
            random_state=params["train"]["random_state"],
            n_jobs=-1,
        )
    if model_type == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            random_state=params["train"]["random_state"],
        )
    if model_type == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=params["train"]["n_estimators"],
            max_depth=params["train"]["max_depth"],
            learning_rate=params["train"]["learning_rate"],
            random_state=params["train"]["random_state"],
            n_jobs=-1,
            eval_metric="logloss",
        )
    raise ValueError(f"Unknown model_type: {model_type}")


def main() -> None:
    params = load_params()
    setup_mlflow()

    data_path = Path(params["data"]["processed_path"])
    model_path = Path("models/model.joblib")
    metrics_path = Path("reports/metrics.json")

    df = pd.read_parquet(data_path)
    X_train, X_test, y_train, y_test = holdout_split(df, params)
    n_features = X_train.shape[1]

    model = get_model(params)

    with mlflow.start_run(run_name=f"train-{params['train']['model_type']}") as run:
        # Log params
        mlflow.log_params({
            "model_type": params["train"]["model_type"],
            "n_estimators": params["train"].get("n_estimators"),
            "max_depth": params["train"].get("max_depth"),
            "test_size": params["train"]["test_size"],
            "n_samples": len(df),
            "n_features": n_features,
        })

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred, average="weighted")),
        }
        if y_proba is not None:
            metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))

        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

        # Also save a local copy for DVC / serving
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        mlflow.log_artifact(str(model_path), artifact_path="local_model")

        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        mlflow.log_artifact(str(metrics_path))

        logger.info("Run ID: %s | Metrics: %s", run.info.run_id, metrics)

        # Store run_id for later stages
        Path("reports/last_run_id.txt").write_text(run.info.run_id)


if __name__ == "__main__":
    main()
