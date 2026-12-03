#!/usr/bin/env bash
# Convenience wrapper for a full local run
set -euo pipefail

echo ">>> Starting MLflow (if not already running)..."
if ! curl -s http://localhost:5000/health >/dev/null 2>&1; then
  mkdir -p mlflow
  mlflow server \
    --host 127.0.0.1 \
    --port 5000 \
    --backend-store-uri sqlite:///mlflow/mlflow.db \
    --default-artifact-root ./mlflow/artifacts &
  for _ in $(seq 1 30); do curl -sf http://127.0.0.1:5000/health >/dev/null && break; sleep 1; done
fi

export MLFLOW_TRACKING_URI=http://127.0.0.1:5000

echo ">>> Running DVC pipeline..."
dvc repro

echo ">>> Checking drift..."
python scripts/check_drift_and_trigger.py

echo ">>> Done. Open:"
echo "    MLflow UI  → http://localhost:5000"
echo "    Drift report → reports/drift_report.html"
echo "    Start API  → make serve  (or docker compose up)"
