"""Thin helpers around the MLflow client."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import mlflow
from mlflow.tracking import MlflowClient

from src.utils.config import load_params


def setup_mlflow(experiment_name: Optional[str] = None) -> None:
    params = load_params()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", params["mlflow"]["tracking_uri"])
    mlflow.set_tracking_uri(tracking_uri)

    exp_name = experiment_name or params["mlflow"]["experiment_name"]
    mlflow.set_experiment(exp_name)


def get_client() -> MlflowClient:
    params = load_params()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", params["mlflow"]["tracking_uri"])
    return MlflowClient(tracking_uri=tracking_uri)


def log_params_and_metrics(
    params: Dict[str, Any],
    metrics: Dict[str, float],
    artifacts: Optional[Dict[str, str]] = None,
) -> str:
    """Log everything inside the current active run. Returns run_id."""
    for k, v in params.items():
        mlflow.log_param(k, v)
    for k, v in metrics.items():
        mlflow.log_metric(k, v)
    if artifacts:
        for name, path in artifacts.items():
            mlflow.log_artifact(path, artifact_path=name)
    return mlflow.active_run().info.run_id


def register_and_alias(
    model_uri: str,
    model_name: str,
    alias: str = "champion",
    tags: Optional[Dict[str, str]] = None,
) -> str:
    """Register a model and set an alias (MLflow 2.9+ style)."""
    result = mlflow.register_model(model_uri, model_name)
    client = get_client()
    if tags:
        for k, v in tags.items():
            client.set_model_version_tag(model_name, result.version, k, v)
    client.set_registered_model_alias(model_name, alias, result.version)
    return result.version
