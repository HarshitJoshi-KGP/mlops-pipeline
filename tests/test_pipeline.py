"""Smoke + behaviour tests for prepare / train / evaluate / serving."""
from __future__ import annotations

import json
from unittest.mock import MagicMock

import pandas as pd
import pytest


def test_params_load(project_root):
    from src.utils.config import load_params
    params = load_params()
    assert "train" in params
    assert "drift" in params
    assert params["train"]["model_type"] in {"random_forest", "logistic_regression", "xgboost"}


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------
def test_prepare_creates_files(project_root):
    from src.data.prepare import main
    main()

    processed = project_root / "data" / "processed" / "features.parquet"
    reference = project_root / "data" / "reference" / "baseline.parquet"
    assert processed.exists()
    assert reference.exists()

    df = pd.read_parquet(processed)
    assert "target" in df.columns
    assert "event_ts" not in df.columns
    assert len(df) > 100

    ref = pd.read_parquet(reference)
    assert len(ref) < len(df)


def _write_raw(project_root, extra_col):
    df = pd.DataFrame({
        "a": range(200),
        "b": [float(i % 7) for i in range(200)],
        "target": [i % 2 for i in range(200)],
        "extra": extra_col(200),
    })
    df.to_csv(project_root / "data" / "raw" / "dataset.csv", index=False)


def test_prepare_rejects_non_numeric_features(project_root):
    from src.data.prepare import main
    _write_raw(project_root, lambda n: ["x"] * n)
    with pytest.raises(ValueError, match="numeric-only"):
        main()


def test_prepare_honours_drop_columns(project_root, set_params):
    from src.data.prepare import main
    _write_raw(project_root, lambda n: ["x"] * n)
    set_params(features={"drop_columns": ["extra"]})
    main()
    df = pd.read_parquet(project_root / "data" / "processed" / "features.parquet")
    assert set(df.columns) == {"a", "b", "target"}


def test_prepare_imputes_with_reference_medians(project_root):
    from src.data.prepare import main
    n = 200
    df = pd.DataFrame({"a": [float(i) for i in range(n)], "target": [i % 2 for i in range(n)]})
    df.loc[150, "a"] = None            # lands in the "current" part
    df.to_csv(project_root / "data" / "raw" / "dataset.csv", index=False)
    main()
    rest = pd.read_parquet(project_root / "data" / "processed" / "features.parquet")
    ref = pd.read_parquet(project_root / "data" / "reference" / "baseline.parquet")
    assert rest["a"].isna().sum() == 0
    assert ref["a"].max() < 60         # reference = oldest 30%; its median (~29.5) was used
    assert 29 <= rest["a"].iloc[150 - len(ref)] <= 30


def test_holdout_split_is_deterministic(project_root):
    from src.data.split import holdout_split
    from src.utils.config import load_params
    rng_df = pd.DataFrame({"x": range(100), "target": [i % 2 for i in range(100)]})
    params = load_params()
    a = holdout_split(rng_df, params)
    b = holdout_split(rng_df, params)
    assert list(a[1].index) == list(b[1].index)
    assert len(a[1]) == int(100 * params["train"]["test_size"])


# ---------------------------------------------------------------------------
# train / evaluate
# ---------------------------------------------------------------------------
def test_train_and_evaluate(project_root, mlflow_local):
    from src.data.prepare import main as prepare
    from src.models.evaluate import main as evaluate
    from src.models.train import main as train

    prepare()
    train()
    evaluate()

    assert (project_root / "models" / "model.joblib").exists()
    metrics = json.loads((project_root / "reports" / "metrics.json").read_text())
    assert metrics["accuracy"] > 0.5

    eval_metrics = json.loads((project_root / "reports" / "eval_metrics.json").read_text())
    assert eval_metrics["gates_passed"] is True
    assert eval_metrics["beats_champion"] is True       # first model: no champion yet
    assert eval_metrics["promote"] is True


def test_champion_is_rescored_on_same_holdout_and_ties_do_not_promote(project_root, mlflow_local):
    from src.data.prepare import main as prepare
    from src.models.evaluate import main as evaluate
    from src.models.train import main as train

    prepare()
    train()
    evaluate()                                           # promotes v1
    first = json.loads((project_root / "reports" / "eval_metrics.json").read_text())

    evaluate()                                           # identical model vs champion
    second = json.loads((project_root / "reports" / "eval_metrics.json").read_text())

    assert second["champion"]["scored_on"] == "current_holdout"
    assert second["champion"]["f1"] == pytest.approx(first["metrics"]["f1"])
    assert second["beats_champion"] is False             # tie -> no churn
    assert second["promote"] is False


def test_is_better_strict_and_margin():
    from src.models.evaluate import is_better

    assert is_better({"f1": 0.5}, None)                           # no champion -> promote
    assert not is_better({"f1": 0.90}, {"f1": 0.90})              # tie must NOT promote
    assert is_better({"f1": 0.91}, {"f1": 0.90})
    assert not is_better({"f1": 0.905}, {"f1": 0.90}, min_improvement=0.01)
    assert is_better({"f1": 0.92}, {"f1": 0.90}, min_improvement=0.01)


def test_missing_champion_is_none_but_backend_errors_propagate():
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, RESOURCE_DOES_NOT_EXIST

    from src.models.evaluate import score_champion

    client = MagicMock()
    client.get_model_version_by_alias.side_effect = MlflowException(
        "alias not found", error_code=RESOURCE_DOES_NOT_EXIST
    )
    assert score_champion(client, "m", "champion", None, None) is None

    client.get_model_version_by_alias.side_effect = MlflowException("server exploded", error_code=INTERNAL_ERROR)
    with pytest.raises(MlflowException):
        score_champion(client, "m", "champion", None, None)


# ---------------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------------
@pytest.fixture()
def api(project_root, monkeypatch):
    import numpy as np
    from fastapi.testclient import TestClient
    from sklearn.linear_model import LogisticRegression

    monkeypatch.setenv("PREDICTION_LOG_PATH", str(project_root / "logs" / "predictions.jsonl"))
    monkeypatch.delenv("API_KEY", raising=False)

    from src.serving import app as serving

    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = (X[:, 0] > 0).astype(int)
    monkeypatch.setattr(serving, "_model", LogisticRegression().fit(X, y))
    monkeypatch.setattr(serving, "_n_features", 3)
    monkeypatch.setattr(serving, "_model_source", "test")

    # no `with` -> lifespan (model loading) is skipped
    return serving, TestClient(serving.app), X


def test_api_persists_predictions_and_model_quality_reads_them(api, project_root):
    _, client, X = api
    ok = client.post("/predict", json={"features": X[:5].tolist()})
    assert ok.status_code == 200
    bad = client.post("/predict", json={"features": [[1.0, 2.0]]})
    assert bad.status_code == 422                                  # wrong feature count
    ragged = client.post("/predict", json={"features": [[1.0, 2.0, 3.0], [1.0, 2.0]]})
    assert ragged.status_code == 422                               # ragged rows, not a 500

    from src.monitoring.model_quality import load_prediction_log

    df = load_prediction_log(project_root / "logs" / "predictions.jsonl")
    assert len(df) == 5                                            # bad requests not logged
    assert set(df["prediction"]).issubset({0, 1})


def test_api_key_is_enforced_when_configured(api, monkeypatch):
    _, client, X = api
    payload = {"features": X[:1].tolist()}
    monkeypatch.setenv("API_KEY", "s3cret")
    assert client.post("/predict", json=payload).status_code == 401
    assert client.post("/predict", json=payload, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/predict", json=payload, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200                # health stays open for probes


def test_health_is_503_without_a_model(api, monkeypatch):
    serving, client, _ = api
    monkeypatch.setattr(serving, "_model", None)
    resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json()["status"] == "degraded"


def test_reload_failure_keeps_current_model(api, monkeypatch):
    serving, client, _ = api

    def boom(allow_fallback=True):
        raise RuntimeError("mlflow down")

    monkeypatch.setattr(serving, "_load_model", boom)
    assert client.post("/reload").status_code == 503
    assert serving._model is not None
    assert serving._model_source == "test"


def test_prediction_log_rotates_by_size(project_root, monkeypatch):
    import numpy as np

    from src.serving import app as serving

    log = project_root / "logs" / "predictions.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(log))
    monkeypatch.setenv("PREDICTION_LOG_MAX_BYTES", "200")   # tiny limit -> rotate quickly
    monkeypatch.setattr(serving, "_model_source", "test")

    X = np.zeros((3, 4))
    for _ in range(40):                                      # far more than 200 B x (backups + 1)
        serving._persist_predictions(X, [0, 1, 0], [[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]])

    names = sorted(p.name for p in log.parent.iterdir())
    assert "predictions.jsonl" in names
    assert "predictions.jsonl.1" in names
    assert "predictions.jsonl.3" in names                    # backups=3 from params.yaml
    assert "predictions.jsonl.4" not in names                # oldest is dropped, not accumulated


def test_missing_champion_detected_for_file_and_rest_stores():
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE, RESOURCE_DOES_NOT_EXIST

    from src.models.evaluate import _is_missing_champion

    assert _is_missing_champion(MlflowException("x", error_code=RESOURCE_DOES_NOT_EXIST))
    assert _is_missing_champion(
        MlflowException("Registered model alias champion not found.", error_code=INVALID_PARAMETER_VALUE)
    )
    assert not _is_missing_champion(MlflowException("bad schema", error_code=INVALID_PARAMETER_VALUE))
    assert not _is_missing_champion(MlflowException("boom", error_code=INTERNAL_ERROR_CODE()))


def INTERNAL_ERROR_CODE():
    from mlflow.protos.databricks_pb2 import INTERNAL_ERROR

    return INTERNAL_ERROR
