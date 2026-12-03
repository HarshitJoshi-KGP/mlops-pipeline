#!/usr/bin/env python3
"""
Demo helper: inject controlled synthetic drift into the current data
so the monitoring loop actually fires.

Usage:
  python scripts/inject_drift.py              # moderate shift
  python scripts/inject_drift.py --severity 0.8
  dvc repro drift_check
  python scripts/check_drift_and_trigger.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_params  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--severity", type=float, default=0.5, help="0–1 scale of shift")
    args = parser.parse_args()

    params = load_params()
    path = Path(params["data"]["processed_path"])
    if not path.exists():
        raise SystemExit(f"{path} not found – run `dvc repro prepare` first")

    df = pd.read_parquet(path)
    target = params["data"]["target_column"]
    feature_cols = [c for c in df.columns if c != target]

    rng = np.random.default_rng(42)
    # Shift means and add noise proportional to severity
    for col in feature_cols:
        shift = args.severity * df[col].std() * 1.5
        noise = rng.normal(0, args.severity * df[col].std() * 0.3, size=len(df))
        df[col] = df[col] + shift + noise

    df.to_parquet(path, index=False)
    print(f"Injected drift (severity={args.severity}) into {path}")
    print("Now run:  make drift   (or: python -m src.monitoring.drift && python scripts/check_drift_and_trigger.py)")
    print("Do NOT use `dvc repro drift_check` here: DVC sees the modified output, re-runs `prepare`,")
    print("and regenerates clean data, which erases the injected drift.")


if __name__ == "__main__":
    main()
