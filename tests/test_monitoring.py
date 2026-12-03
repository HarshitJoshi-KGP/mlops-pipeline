"""Drift detection, live-traffic monitoring and the retrain trigger."""
from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pytest

from tests.conftest import REAL_ROOT

DRIFT_CFG = {"dataset_drift_threshold": 0.3, "psi_threshold": 0.2}


def _frames(shift: float, n: int = 600, cols: int = 6):
    rng = np.random.default_rng(1)
    names = [f"f{i}" for i in range(cols)]
    ref = pd.DataFrame(rng.normal(size=(n, cols)), columns=names)
    cur = pd.DataFrame(rng.normal(size=(n, cols)) + shift, columns=names)
    return ref, cur


def test_drift_report_flags_a_shift_and_not_noise(project_root):
    from src.monitoring.drift import build_report, extract_metrics

    ref, same = _frames(0.0)
    assert extract_metrics(build_report(ref, same, DRIFT_CFG))["dataset_drift"] is False

    ref, shifted = _frames(1.5)
    m = extract_metrics(build_report(ref, shifted, DRIFT_CFG))
    assert m["dataset_drift"] is True
    assert m["number_of_columns"] == 6


def test_dataset_drift_threshold_from_params_is_honoured(project_root):
    from src.monitoring.drift import build_report, extract_metrics

    ref, cur = _frames(0.0)
    cur["f0"] += 3.0                                   # 1 of 6 columns drifts (~17%)
    low = extract_metrics(build_report(ref, cur, {**DRIFT_CFG, "dataset_drift_threshold": 0.1}))
    high = extract_metrics(build_report(ref, cur, {**DRIFT_CFG, "dataset_drift_threshold": 0.5}))
    assert low["dataset_drift"] is True
    assert high["dataset_drift"] is False


def _prepare_and_log_traffic(project_root, shift, n_rows):
    from src.data.prepare import main as prepare
    prepare()
    processed = pd.read_parquet(project_root / "data" / "processed" / "features.parquet")
    feats = processed.drop(columns=["target"]).head(n_rows)
    feats = feats + shift * feats.std()
    log = project_root / "logs" / "predictions.jsonl"
    log.parent.mkdir(exist_ok=True)
    with open(log, "w") as f:
        for row in feats.to_numpy().tolist():
            f.write(json.dumps({"features": row, "prediction": 1, "probability": 0.9}) + "\n")
        f.write("not json\n")                                       # malformed line is skipped
        f.write(json.dumps({"features": [1.0, 2.0]}) + "\n")        # wrong width is skipped
    return log


def test_drift_check_uses_live_prediction_log(project_root, mlflow_local, monkeypatch):
    from src.monitoring.drift import main as drift

    log = _prepare_and_log_traffic(project_root, shift=2.0, n_rows=300)
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(log))
    drift()

    m = json.loads((project_root / "reports" / "drift_metrics.json").read_text())
    assert m["drift_source"].startswith("prediction_log:")
    assert m["n_current"] == 300
    assert m["number_of_columns"] == 10                # 10 features, target excluded
    assert m["should_retrain"] is True


def test_drift_check_falls_back_to_processed_when_log_is_small(project_root, mlflow_local, monkeypatch):
    from src.monitoring.drift import main as drift

    log = _prepare_and_log_traffic(project_root, shift=2.0, n_rows=10)
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(log))
    drift()

    m = json.loads((project_root / "reports" / "drift_metrics.json").read_text())
    assert m["drift_source"].startswith("processed:")
    assert m["should_retrain"] is False                # i.i.d. data, no drift


def test_skipped_drift_check_still_writes_dvc_outputs(project_root, mlflow_local, set_params, monkeypatch):
    from src.monitoring.drift import main as drift

    log = _prepare_and_log_traffic(project_root, shift=2.0, n_rows=10)
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(log))
    set_params(drift={"source": "prediction_log"})
    drift()

    reports = project_root / "reports"
    for name in ("drift_report.html", "drift_report.json", "drift_metrics.json"):
        assert (reports / name).exists(), name
    m = json.loads((reports / "drift_metrics.json").read_text())
    assert m["skipped"] is True and m["should_retrain"] is False


def test_invalid_drift_source_is_rejected(project_root, mlflow_local, set_params):
    from src.data.prepare import main as prepare
    from src.monitoring.drift import main as drift

    prepare()
    set_params(drift={"source": "bogus"})
    with pytest.raises(ValueError, match="drift.source"):
        drift()


def test_model_quality_scores_only_holdout_rows(project_root, mlflow_local):
    from src.data.prepare import main as prepare
    from src.models.train import main as train
    from src.monitoring.model_quality import main as quality

    prepare()
    train()
    quality()

    rep = json.loads((project_root / "reports" / "model_quality.json").read_text())
    assert rep["source"].startswith("holdout:")
    assert rep["prediction_stats"]["n_predictions"] == 350      # 20% of 1750, not the training rows
    assert "accuracy" in rep["performance"]


def _load_trigger():
    spec = importlib.util.spec_from_file_location("trigger", REAL_ROOT / "scripts" / "check_drift_and_trigger.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_local_repro_forces_the_pipeline(project_root, monkeypatch):
    trigger = _load_trigger()
    (project_root / "reports" / "drift_metrics.json").write_text(json.dumps({"should_retrain": True}))

    calls = []
    monkeypatch.setattr(trigger.subprocess, "check_call", lambda cmd: calls.append(cmd))
    monkeypatch.setattr(trigger, "log_trigger_to_mlflow", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["check_drift_and_trigger.py", "--local-repro"])
    trigger.main()

    assert calls == [["dvc", "repro", "--force"]]


def test_no_retrain_when_no_drift(project_root, monkeypatch):
    trigger = _load_trigger()
    (project_root / "reports" / "drift_metrics.json").write_text(json.dumps({"should_retrain": False}))

    calls = []
    monkeypatch.setattr(trigger.subprocess, "check_call", lambda cmd: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", ["check_drift_and_trigger.py", "--local-repro"])
    trigger.main()
    assert calls == []
