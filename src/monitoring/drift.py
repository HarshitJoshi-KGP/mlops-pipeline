"""
Drift detection with Evidently + full MLflow logging.

- Compares *current* feature data against the reference baseline
- "Current" is, in order of preference (``drift.source``):
    prediction_log – features the API actually received (real production traffic)
    processed      – the processed training-side data (batch / CI fallback)
    auto (default) – prediction log when it has >= ``drift.min_samples`` rows, else processed
- The target column is excluded: this is *feature* drift
- ``drift.dataset_drift_threshold`` is the share of drifted features that declares
  dataset drift; ``drift.psi_threshold`` is the per-feature PSI cut-off
- Logs every metric + HTML/JSON reports into a dedicated MLflow experiment
- Writes local artifacts for the retrain trigger and DVC
"""
from __future__ import annotations

import json
import logging
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import mlflow
import pandas as pd
from evidently.metrics import (
    ColumnDriftMetric,
    DataDriftTable,
    DatasetDriftMetric,
    DatasetSummaryMetric,
)
from evidently.report import Report

from src.utils.config import load_params
from src.utils.mlflow_utils import setup_mlflow

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _safe_get(d: dict, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def load_live_features(path: Path, feature_cols: list[str], window: int) -> pd.DataFrame:
    """Last ``window`` feature rows from the API's JSONL prediction log.

    Rows whose width doesn't match the reference schema (e.g. logged by an older
    model) and malformed lines are skipped.
    """
    rows: deque = deque(maxlen=window)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                feats = json.loads(line).get("features")
            except json.JSONDecodeError:
                continue
            if isinstance(feats, list) and len(feats) == len(feature_cols):
                rows.append(feats)
    return pd.DataFrame(list(rows), columns=feature_cols, dtype=float)


def resolve_current(params: dict, feature_cols: list[str]) -> Tuple[pd.DataFrame, str]:
    """Pick the "current" dataset according to ``drift.source``. Returns (frame, label)."""
    drift_cfg = params["drift"]
    source = drift_cfg.get("source", "auto")
    min_samples = drift_cfg.get("min_samples", 50)
    window = int(drift_cfg.get("live_window", 2000))
    log_path = Path(os.getenv("PREDICTION_LOG_PATH") or params["serving"].get("prediction_log_path", ""))

    if source in ("auto", "prediction_log"):
        live = load_live_features(log_path, feature_cols, window) if log_path.is_file() else pd.DataFrame(columns=feature_cols)
        if source == "prediction_log" or len(live) >= min_samples:
            return live, f"prediction_log:{log_path}"
        logger.info("Prediction log has %d usable rows (< %d) – falling back to processed data", len(live), min_samples)
    elif source != "processed":
        raise ValueError(f"drift.source must be auto | prediction_log | processed, got {source!r}")

    processed = Path(params["data"]["processed_path"])
    return pd.read_parquet(processed)[feature_cols], f"processed:{processed}"


def build_report(reference: pd.DataFrame, current: pd.DataFrame, drift_cfg: dict) -> Report:
    """Build the Evidently report using the thresholds from params.yaml."""
    stat_kwargs: dict = {}
    if drift_cfg.get("psi_threshold") is not None:
        stat_kwargs = {"stattest": "psi", "stattest_threshold": float(drift_cfg["psi_threshold"])}

    metrics = [
        DatasetDriftMetric(drift_share=float(drift_cfg["dataset_drift_threshold"]), **stat_kwargs),
        DataDriftTable(**stat_kwargs),
        DatasetSummaryMetric(),
    ]
    # Per-column detail for the first few features (keeps the report manageable)
    for col in list(reference.columns)[:8]:
        metrics.append(ColumnDriftMetric(column_name=col, **stat_kwargs))

    report = Report(metrics=metrics)
    report.run(reference_data=reference, current_data=current)
    return report


def extract_metrics(report: Report) -> dict:
    """Pull the key numbers we care about for gating and MLflow."""
    result = report.as_dict()
    drift_block = {}
    summary_block = {}
    for m in result.get("metrics", []):
        metric_id = m.get("metric", "")
        if "DatasetDriftMetric" in metric_id:
            drift_block = m.get("result", {})
        elif "DatasetSummaryMetric" in metric_id:
            summary_block = m.get("result", {})

    return {
        "dataset_drift": bool(drift_block.get("dataset_drift", False)),
        "share_of_drifted_columns": float(drift_block.get("share_of_drifted_columns", 0.0)),
        "number_of_drifted_columns": int(drift_block.get("number_of_drifted_columns", 0)),
        "number_of_columns": int(drift_block.get("number_of_columns", 0)),
        "n_reference": int(_safe_get(summary_block, "reference", "number_of_rows", default=0) or 0),
        "n_current": int(_safe_get(summary_block, "current", "number_of_rows", default=0) or 0),
    }


def _write_skipped_reports(n_current: int) -> None:
    """DVC declares these as outputs, so they must exist even when the check is skipped."""
    Path("reports/drift_report.html").write_text(
        "<html><body><p>Drift check skipped: too few samples.</p></body></html>"
    )
    Path("reports/drift_report.json").write_text(json.dumps({"skipped": True, "n_current": n_current}))


def main() -> None:
    params = load_params()
    target = params["data"]["target_column"]
    drift_cfg = params["drift"]
    mlflow_cfg = params["mlflow"]

    reference = pd.read_parquet(params["data"]["reference_path"])
    feature_cols = [c for c in reference.columns if c != target]
    ref = reference[feature_cols].copy()
    cur, drift_source = resolve_current(params, feature_cols)

    Path("reports").mkdir(parents=True, exist_ok=True)

    monitoring_exp = mlflow_cfg.get("monitoring_experiment_name", f"{mlflow_cfg['experiment_name']}-monitoring")
    setup_mlflow(experiment_name=monitoring_exp)

    run_name = f"drift-check-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    min_samples = drift_cfg.get("min_samples", 50)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({
            "stage": "drift_monitoring",
            "pipeline": "mlops-pipeline",
            "reference_path": params["data"]["reference_path"],
            "drift_source": drift_source,
        })

        mlflow.log_params({
            "dataset_drift_threshold": drift_cfg["dataset_drift_threshold"],
            "psi_threshold": drift_cfg.get("psi_threshold"),
            "min_samples": min_samples,
            "retrain_on_drift": drift_cfg.get("retrain_on_drift", True),
            "n_reference_rows": len(ref),
            "n_current_rows": len(cur),
            "n_features": len(feature_cols),
        })

        if len(cur) < min_samples:
            logger.warning("Too few samples (%d < %d) for a reliable drift check – skipping", len(cur), min_samples)
            metrics = {
                "dataset_drift": False,
                "share_of_drifted_columns": 0.0,
                "number_of_drifted_columns": 0,
                "number_of_columns": len(feature_cols),
                "n_reference": len(ref),
                "n_current": len(cur),
                "skipped": True,
            }
            _write_skipped_reports(len(cur))
            mlflow.log_metrics({
                "dataset_drift": 0.0,
                "share_of_drifted_columns": 0.0,
                "number_of_drifted_columns": 0,
                "skipped": 1.0,
            })
        else:
            report = build_report(ref, cur, drift_cfg)
            metrics = extract_metrics(report)
            metrics["skipped"] = False

            report.save_html("reports/drift_report.html")
            report.save_json("reports/drift_report.json")
            mlflow.log_artifact("reports/drift_report.html", artifact_path="evidently")
            mlflow.log_artifact("reports/drift_report.json", artifact_path="evidently")

            mlflow.log_metrics({
                "dataset_drift": float(metrics["dataset_drift"]),
                "share_of_drifted_columns": metrics["share_of_drifted_columns"],
                "number_of_drifted_columns": float(metrics["number_of_drifted_columns"]),
                "number_of_columns": float(metrics["number_of_columns"]),
                "n_reference": float(metrics["n_reference"]),
                "n_current": float(metrics["n_current"]),
                "skipped": 0.0,
            })
            logger.info("Drift report written → reports/drift_report.html")

        # Evidently already applied dataset_drift_threshold (as drift_share)
        should_retrain = (
            bool(metrics["dataset_drift"])
            and bool(drift_cfg.get("retrain_on_drift", True))
            and not metrics.get("skipped", False)
        )

        metrics["should_retrain"] = should_retrain
        metrics["threshold_used"] = drift_cfg["dataset_drift_threshold"]
        metrics["drift_source"] = drift_source
        metrics["mlflow_run_id"] = run.info.run_id
        metrics["mlflow_experiment"] = monitoring_exp

        mlflow.log_metric("should_retrain", float(should_retrain))
        mlflow.set_tag("should_retrain", str(should_retrain).lower())

        with open("reports/drift_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        mlflow.log_dict(metrics, "drift_metrics.json")

        logger.info("Drift metrics: %s", metrics)
        if should_retrain:
            logger.warning(">>> DRIFT DETECTED – retrain recommended (run_id=%s)", run.info.run_id)
        else:
            logger.info("No significant drift detected")


if __name__ == "__main__":
    main()
