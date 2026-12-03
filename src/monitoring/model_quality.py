"""
Optional model-quality / prediction-drift monitoring.

Sources, in order of preference:
1. the API's prediction log (real traffic, no labels) – prediction drift only;
2. an explicit ``predictions_path`` file (features, optionally the target –
   rows must NOT be training data if you want honest performance numbers);
3. the *holdout* split of the processed data (rows the model never trained on),
   which gives real accuracy/F1 as a smoke check.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.data.split import holdout_split
from src.utils.config import load_params
from src.utils.mlflow_utils import setup_mlflow

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_prediction_stats(y_pred, y_proba=None) -> dict:
    stats = {
        "n_predictions": len(y_pred),
        "positive_rate": float((y_pred == 1).mean()) if len(y_pred) else 0.0,
    }
    if y_proba is not None:
        stats["mean_probability"] = float(y_proba.mean())
        stats["std_probability"] = float(y_proba.std())
    return stats


def load_prediction_log(path: Path) -> pd.DataFrame:
    """Read the API's JSONL prediction log (one row per predicted sample)."""
    df = pd.read_json(path, lines=True)
    if df.empty or "prediction" not in df.columns:
        raise ValueError(f"{path} contains no predictions")
    if "probability" not in df.columns:
        df["probability"] = None
    return df


def baseline_positive_rate(params: dict) -> Optional[float]:
    """Positive-class rate of the reference baseline (None if unavailable)."""
    ref_path = Path(params["data"]["reference_path"])
    target = params["data"]["target_column"]
    if not ref_path.exists():
        return None
    ref = pd.read_parquet(ref_path)
    return float((ref[target] == 1).mean()) if target in ref.columns else None


def main(predictions_path: Optional[str] = None) -> None:
    params = load_params()
    target = params["data"]["target_column"]
    model_path = Path("models/model.joblib")

    prod_log = Path(
        os.getenv("PREDICTION_LOG_PATH") or params["serving"].get("prediction_log_path", "logs/predictions.jsonl")
    )
    use_prod_log = predictions_path is None and prod_log.exists() and prod_log.stat().st_size > 0

    y_true = None
    y_proba = None
    if use_prod_log:
        df = load_prediction_log(prod_log)
        y_pred = df["prediction"].to_numpy()
        y_proba = df["probability"].to_numpy() if df["probability"].notna().all() else None
        source = f"api_log:{prod_log}"
    else:
        if not model_path.exists():
            logger.error("No trained model found at %s – skip model-quality check", model_path)
            return
        model = joblib.load(model_path)

        if predictions_path:
            path = Path(predictions_path)
            df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
            source = f"batch:{path}"
        else:
            processed = Path(params["data"]["processed_path"])
            _, X_hold, _, y_hold = holdout_split(pd.read_parquet(processed), params)
            df = X_hold.assign(**{target: y_hold})
            source = f"holdout:{processed}"

        X = df[[c for c in df.columns if c != target]]
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None
        if target in df.columns:
            y_true = df[target]

    pred_stats = compute_prediction_stats(y_pred, y_proba)

    # Prediction drift: compare live positive rate with the reference-baseline label rate
    baseline_rate = baseline_positive_rate(params)
    if baseline_rate is not None:
        pred_stats["baseline_positive_rate"] = baseline_rate
        pred_stats["positive_rate_shift"] = abs(pred_stats["positive_rate"] - baseline_rate)

    perf = {}
    if y_true is not None:
        perf["accuracy"] = float(accuracy_score(y_true, y_pred))
        perf["f1"] = float(f1_score(y_true, y_pred, average="weighted"))
        if y_proba is not None:
            try:
                perf["roc_auc"] = float(roc_auc_score(y_true, y_proba))
            except ValueError:
                pass

    # ----- MLflow logging -----
    monitoring_exp = params["mlflow"].get(
        "monitoring_experiment_name",
        f"{params['mlflow']['experiment_name']}-monitoring",
    )
    setup_mlflow(experiment_name=monitoring_exp)

    run_name = f"model-quality-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags({
            "stage": "model_quality_monitoring",
            "pipeline": "mlops-pipeline",
        })
        mlflow.log_params({
            "n_samples": len(y_pred),
            "model_path": str(model_path),
            "has_labels": y_true is not None,
            "source": source,
        })
        mlflow.log_metrics({**pred_stats, **perf})

        report = {"source": source, "prediction_stats": pred_stats, "performance": perf}
        Path("reports").mkdir(parents=True, exist_ok=True)
        with open("reports/model_quality.json", "w") as f:
            json.dump(report, f, indent=2)
        mlflow.log_artifact("reports/model_quality.json")

        logger.info("Model quality metrics: %s", report)


if __name__ == "__main__":
    main()
