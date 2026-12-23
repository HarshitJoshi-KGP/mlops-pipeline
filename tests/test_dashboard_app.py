"""Smoke tests for the Streamlit app using Streamlit's AppTest (skipped if streamlit is not installed)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

REAL_ROOT = Path(__file__).resolve().parents[1]
APP = str(REAL_ROOT / "dashboard" / "app.py")


class FakeResp:
    def __init__(self, payload, status=200):
        self._payload, self.status_code, self.text = payload, status, json.dumps(payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


@pytest.fixture()
def project(tmp_path, monkeypatch):
    shutil.copy2(REAL_ROOT / "params.yaml", tmp_path / "params.yaml")
    (tmp_path / "reports").mkdir()
    (tmp_path / "logs").mkdir()
    (tmp_path / "data" / "reference").mkdir(parents=True)

    rng = np.random.default_rng(0)
    ref = pd.DataFrame(rng.normal(size=(300, 3)), columns=["f0", "f1", "f2"]).assign(target=rng.integers(0, 2, 300))
    ref.to_parquet(tmp_path / "data" / "reference" / "baseline.parquet")

    (tmp_path / "reports" / "eval_metrics.json").write_text(
        json.dumps(
            {
                "metrics": {"accuracy": 0.91, "f1": 0.9, "roc_auc": 0.96},
                "gates_passed": True,
                "beats_champion": True,
                "promote": True,
                "champion": {"accuracy": 0.88, "f1": 0.86, "roc_auc": 0.94, "version": "1"},
            }
        )
    )
    (tmp_path / "reports" / "drift_metrics.json").write_text(
        json.dumps(
            {
                "dataset_drift": True,
                "share_of_drifted_columns": 0.67,
                "number_of_drifted_columns": 2,
                "number_of_columns": 3,
                "n_reference": 300,
                "n_current": 120,
                "skipped": False,
                "should_retrain": True,
                "threshold_used": 0.3,
                "drift_source": "prediction_log",
            }
        )
    )
    (tmp_path / "reports" / "drift_report.json").write_text(
        json.dumps(
            {
                "metrics": [
                    {
                        "metric": "DataDriftTable",
                        "result": {
                            "drift_by_columns": {
                                "f0": {"drift_score": 0.5, "drift_detected": True, "stattest_name": "PSI", "stattest_threshold": 0.2},
                                "f1": {"drift_score": 0.01, "drift_detected": False, "stattest_name": "PSI", "stattest_threshold": 0.2},
                            }
                        },
                    }
                ]
            }
        )
    )
    (tmp_path / "reports" / "model_quality.json").write_text(
        json.dumps({"source": "api_log", "prediction_stats": {"positive_rate": 0.5}, "performance": {}})
    )
    lines = []
    for i in range(120):
        lines.append(
            json.dumps(
                {
                    "ts": f"2026-12-07T10:{i // 60:02d}:{i % 60:02d}+00:00",
                    "features": [float(v) for v in rng.normal(1.5, 1, 3)],
                    "prediction": int(i % 3 == 0),
                    "probability": 0.8 if i % 3 == 0 else 0.2,
                    "model_source": "local:models/model.joblib",
                }
            )
        )
    (tmp_path / "logs" / "predictions.jsonl").write_text("\n".join(lines) + "\n")

    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")
    monkeypatch.delenv("PREDICTION_LOG_PATH", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    return tmp_path


def _metric(at, label):
    return next((m.value for m in at.metric if m.label == label), None)


def test_app_renders_with_api_and_registry_offline(project):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    assert _metric(at, "Inference API") == "unreachable"
    assert _metric(at, "Gates") == "passed"
    assert _metric(at, "Dataset drift") == "DETECTED"
    assert _metric(at, "Logged predictions") == "120"
    assert any("Cannot reach the API" in w.value for w in at.warning)
    assert any("saved snapshot of the registry" in i.value for i in at.info)


def test_app_renders_with_no_artifacts(tmp_path, monkeypatch):
    shutil.copy2(REAL_ROOT / "params.yaml", tmp_path / "params.yaml")
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("No evaluation report" in i.value for i in at.info)


def test_demo_mode_needs_no_services(monkeypatch):
    """What Streamlit Community Cloud runs: no reports, no API and no MLflow server."""
    if (REAL_ROOT / "reports" / "eval_metrics.json").exists():
        pytest.skip("this checkout has its own pipeline reports, so the app shows those")
    for name in ("PROJECT_ROOT", "API_URL", "MLFLOW_TRACKING_URI", "API_KEY"):
        monkeypatch.delenv(name, raising=False)
    # demo mode sets these for its own process; have monkeypatch restore them
    monkeypatch.setenv("LOCAL_MODEL_PATH", "")
    monkeypatch.setenv("PREDICTION_LOG_PATH", "")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    assert _metric(at, "Inference API") == "online"
    next(b for b in at.button if b.label == "Send random batch").click()
    at.run()
    assert any("20 predictions" in s.value for s in at.success)


def test_app_online_sends_batch_and_shows_registry(project, monkeypatch):
    import dashboard.data as D

    sent = {}

    def fake_request(method, url, headers=None, json=None, timeout=None):
        if url.endswith("/health"):
            return FakeResp({"status": "ok", "model_source": "mlflow:production_model@champion", "n_features": 3})
        if url.endswith("/predict"):
            sent["rows"] = len(json["features"])
            sent["width"] = len(json["features"][0])
            return FakeResp({"predictions": [1, 0] * (sent["rows"] // 2), "model_source": "mlflow:test"})
        return FakeResp({})

    def fake_get(url, params=None, timeout=None):
        if "model-versions/search" in url:
            return FakeResp(
                {"model_versions": [{"version": "2", "status": "READY", "creation_timestamp": 1764100000000,
                                     "tags": [{"key": "f1", "value": "0.9"}]}]}
            )
        return FakeResp({"registered_model": {"aliases": [{"alias": "champion", "version": "2"}]}})

    monkeypatch.setattr(D.requests, "request", fake_request)
    monkeypatch.setattr(D.requests, "get", fake_get)

    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    assert _metric(at, "Inference API") == "online"
    assert _metric(at, "Model source") == "mlflow"
    assert any("mlflow:production_model@champion" in c.value for c in at.caption)
    assert _metric(at, "Input features") == "3"
    assert any("@champion" in c.value for c in at.caption)

    next(b for b in at.button if b.label == "Send random batch").click()
    at.run()
    assert not at.exception, at.exception
    assert sent == {"rows": 20, "width": 3}
    assert any("20 predictions" in s.value for s in at.success)
