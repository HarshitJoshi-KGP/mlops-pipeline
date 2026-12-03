#!/usr/bin/env python3
"""
Automated retrain trigger – MLflow-aware.

Reads reports/drift_metrics.json (produced by the drift stage).
If should_retrain is True:
  - logs a "retrain_triggered" event into the MLflow monitoring experiment
  - optionally dispatches a GitHub Actions workflow
  - or runs `dvc repro` locally

Usage:
  python scripts/check_drift_and_trigger.py
  python scripts/check_drift_and_trigger.py --force
  python scripts/check_drift_and_trigger.py --dispatch
  python scripts/check_drift_and_trigger.py --local-repro
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

# `python scripts/...` puts scripts/ (not the repo root) on sys.path; the MLflow audit
# logging below imports from src/, so make that work from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_drift_metrics(path: Path = Path("reports/drift_metrics.json")) -> dict:
    if not path.exists():
        print(f"[ERROR] {path} not found. Run `dvc repro drift_check` first.")
        sys.exit(1)
    return json.loads(path.read_text())


def log_trigger_to_mlflow(metrics: dict, reason: str) -> None:
    """Record that a retrain was triggered so the monitoring experiment has a full history."""
    try:
        import mlflow

        from src.utils.config import load_params
        from src.utils.mlflow_utils import setup_mlflow

        params = load_params()
        monitoring_exp = params["mlflow"].get(
            "monitoring_experiment_name",
            f"{params['mlflow']['experiment_name']}-monitoring",
        )
        setup_mlflow(experiment_name=monitoring_exp)

        with mlflow.start_run(
            run_name=f"retrain-trigger-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        ):
            mlflow.set_tags({
                "stage": "retrain_trigger",
                "reason": reason,
                "source_drift_run": metrics.get("mlflow_run_id", ""),
            })
            mlflow.log_params({
                "should_retrain": metrics.get("should_retrain"),
                "dataset_drift": metrics.get("dataset_drift"),
                "share_of_drifted_columns": metrics.get("share_of_drifted_columns"),
                "threshold_used": metrics.get("threshold_used"),
            })
            mlflow.log_metrics({
                "triggered": 1.0,
                "share_of_drifted_columns": float(metrics.get("share_of_drifted_columns", 0)),
            })
            mlflow.log_dict(metrics, "source_drift_metrics.json")
            print(f"[OK] Logged retrain trigger to MLflow experiment '{monitoring_exp}'")
    except Exception as e:
        print(f"[WARN] Could not log trigger to MLflow: {e}")


def dispatch_github_workflow(repo: str, workflow_id: str, token: str, ref: str = "main"):
    url = f"https://api.github.com/repos/{repo}/actions/workflows/{workflow_id}/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    payload = {"ref": ref, "inputs": {"reason": "drift_detected"}}
    resp = requests.post(url, headers=headers, json=payload, timeout=30)
    if resp.status_code == 204:
        print(f"[OK] Dispatched workflow {workflow_id} on {repo}")
    else:
        print(f"[ERROR] GitHub API returned {resp.status_code}: {resp.text}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Check drift and optionally trigger retrain")
    parser.add_argument("--force", action="store_true", help="Always trigger retrain")
    parser.add_argument("--dispatch", action="store_true", help="Dispatch GitHub Actions workflow")
    parser.add_argument("--local-repro", action="store_true", help="Run `dvc repro` locally")
    args = parser.parse_args()

    metrics = load_drift_metrics()
    print("Drift metrics:")
    print(json.dumps(metrics, indent=2))

    should = args.force or metrics.get("should_retrain", False)

    if not should:
        print("\n✓ No significant drift – no retrain needed.")
        return

    reason = "forced" if args.force else "drift_detected"
    print(f"\n⚠ RETRAIN TRIGGERED (reason={reason})")

    # Always record the decision in MLflow so the monitoring experiment is complete
    log_trigger_to_mlflow(metrics, reason)

    if args.dispatch:
        repo = os.getenv("GITHUB_REPOSITORY")
        token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
        workflow = os.getenv("RETRAIN_WORKFLOW_ID", "retrain.yml")
        if not (repo and token):
            print("[ERROR] Set GITHUB_REPOSITORY and GITHUB_TOKEN / GH_TOKEN")
            sys.exit(1)
        dispatch_github_workflow(repo, workflow, token, ref=os.getenv("GITHUB_REF_NAME", "main"))
    elif args.local_repro:
        # --force: a plain `dvc repro` is a no-op when no tracked input changed,
        # which is exactly the situation after drift in *live* data.
        print("Running local dvc repro --force ...")
        subprocess.check_call(["dvc", "repro", "--force"])
    else:
        print("No action flag given. Use --dispatch or --local-repro to actually retrain.")
        print("Example: python scripts/check_drift_and_trigger.py --local-repro")


if __name__ == "__main__":
    main()
