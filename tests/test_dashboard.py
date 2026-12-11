"""Unit tests for the pure dashboard helpers (no Streamlit needed)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import requests

from dashboard import data as D


class FakeResp:
    def __init__(self, payload=None, status=200):
        self._payload, self.status_code = payload, status
        self.text = json.dumps(payload)

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


# ------------------------------------------------------------------ files / evaluation
def test_read_json_handles_missing_invalid_and_non_object(tmp_path):
    assert D.read_json(tmp_path / "nope.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert D.read_json(bad) is None
    arr = tmp_path / "arr.json"
    arr.write_text("[1, 2]")
    assert D.read_json(arr) is None
    ok = tmp_path / "ok.json"
    ok.write_text('{"a": 1}')
    assert D.read_json(ok) == {"a": 1}


def test_gate_rows_pass_and_fail():
    rows = D.gate_rows(
        {"accuracy": 0.9, "f1": 0.7, "roc_auc": 0.85},
        {"min_accuracy": 0.8, "min_f1": 0.75, "min_roc_auc": 0.8},
    )
    by = {r["metric"]: r for r in rows}
    assert by["accuracy"]["passed"] and by["roc_auc"]["passed"]
    assert by["f1"]["passed"] is False
    assert D.gate_rows(None, {"min_f1": 0.5}) == []


def test_champion_vs_challenger_with_and_without_champion():
    parsed = D.parse_eval(
        {
            "metrics": {"accuracy": 0.9, "f1": 0.88, "roc_auc": 0.95},
            "gates_passed": True,
            "beats_champion": True,
            "promote": True,
            "champion": {"accuracy": 0.85, "f1": 0.8, "roc_auc": 0.9, "version": "2"},
        }
    )
    df = D.champion_vs_challenger(parsed, "f1")
    f1 = df[df["metric"].str.startswith("f1")].iloc[0]
    assert f1["metric"].endswith("(primary)")
    assert f1["delta"] == pytest.approx(0.08)

    no_champ = D.parse_eval({"metrics": {"f1": 0.8}, "champion": None})
    df2 = D.champion_vs_challenger(no_champ)
    assert df2.iloc[0]["champion"] is None or pd.isna(df2.iloc[0]["champion"])
    assert D.parse_eval(None) == {}
    assert D.champion_vs_challenger({}).empty


# ------------------------------------------------------------------ drift
def _evidently_report():
    return {
        "metrics": [
            {"metric": "DatasetDriftMetric", "result": {"dataset_drift": True}},
            {
                "metric": "DataDriftTable",
                "result": {
                    "drift_by_columns": {
                        "f0": {"drift_score": 0.45, "drift_detected": True, "stattest_name": "PSI", "stattest_threshold": 0.2},
                        "f1": {"drift_score": 0.02, "drift_detected": False, "stattest_name": "PSI", "stattest_threshold": 0.2},
                    }
                },
            },
        ]
    }


def test_drift_table_parses_evidently_json_and_skipped_reports():
    df = D.drift_table(_evidently_report())
    assert list(df["feature"]) == ["f0", "f1"]
    assert list(df["drifted"]) == [True, False]
    assert D.drift_table({"skipped": True, "n_current": 3}).empty
    assert D.drift_table(None).empty


def test_psi_identical_shifted_and_degenerate():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    same = rng.normal(0, 1, 5000)
    shifted = rng.normal(1.5, 1, 5000)
    assert D.psi(ref, same) < 0.05
    assert D.psi(ref, shifted) > 0.25
    assert D.psi(np.ones(100), np.ones(50)) == 0.0
    assert np.isnan(D.psi(np.array([]), same))


def test_psi_label_thresholds():
    assert D.psi_label(0.05) == "stable"
    assert D.psi_label(0.2) == "moderate"
    assert D.psi_label(0.4) == "major"
    assert D.psi_label(float("nan")) == "n/a"


def test_feature_psi_table_only_shared_columns():
    ref = pd.DataFrame({"a": np.arange(100.0), "b": np.arange(100.0)})
    live = pd.DataFrame({"a": np.arange(100.0) + 200})
    t = D.feature_psi_table(ref, live)
    assert list(t["feature"]) == ["a"]
    assert t.iloc[0]["psi"] > 0.25


# ------------------------------------------------------------------ live traffic
def _write_log(path, n=20, positive_every=2):
    lines = []
    for i in range(n):
        lines.append(
            json.dumps(
                {
                    "ts": f"2026-12-0{1 + i % 5}T10:00:{i:02d}+00:00",
                    "features": [float(i), float(i * 2)],
                    "prediction": 1 if i % positive_every == 0 else 0,
                    "probability": 0.9 if i % positive_every == 0 else 0.1,
                    "model_source": "local:test",
                }
            )
        )
    lines.insert(3, "{corrupt line")
    lines.insert(5, "")
    path.write_text("\n".join(lines) + "\n")


def test_load_prediction_log_skips_bad_lines_and_summarises(tmp_path):
    p = tmp_path / "predictions.jsonl"
    _write_log(p, n=20)
    log = D.load_prediction_log(p)
    assert len(log) == 20
    s = D.live_summary(log)
    assert s["n"] == 20 and s["positive_rate"] == pytest.approx(0.5)
    assert s["mean_probability"] == pytest.approx(0.5)
    assert s["model_sources"] == ["local:test"]

    feats = D.live_features_frame(log, ["x", "y"])
    assert feats.shape == (20, 2) and feats["y"].iloc[3] == 6.0

    rolled = D.positive_rate_over_time(log, window=5)
    assert len(rolled) == 20 and rolled["positive_rate"].between(0, 1).all()


def test_load_prediction_log_missing_empty_and_max_rows(tmp_path):
    assert D.load_prediction_log(tmp_path / "missing.jsonl").empty
    p = tmp_path / "p.jsonl"
    _write_log(p, n=30)
    assert len(D.load_prediction_log(p, max_rows=10)) == 10
    assert D.live_summary(D.load_prediction_log(tmp_path / "missing.jsonl")) == {"n": 0}


# ------------------------------------------------------------------ demo traffic
def test_make_payload_shape_seed_and_shift():
    a = D.make_payload(4, 8, seed=1)
    b = D.make_payload(4, 8, seed=1)
    assert a == b and len(a) == 8 and all(len(r) == 4 for r in a)

    ref = pd.DataFrame(np.random.default_rng(0).normal(10, 2, size=(500, 4)), columns=list("abcd"))
    base = np.array(D.make_payload(4, 2000, ref, 0.0, seed=2))
    moved = np.array(D.make_payload(4, 2000, ref, 2.0, seed=2))
    assert abs(base.mean() - 10) < 0.3
    assert moved.mean() - base.mean() == pytest.approx(2.0 * 2.0, abs=0.3)  # 2 std of ~2


# ------------------------------------------------------------------ HTTP helpers
def test_api_request_success_http_error_and_network_failure(monkeypatch):
    monkeypatch.setattr(D.requests, "request", lambda *a, **k: FakeResp({"status": "ok"}))
    assert D.api_request("GET", "http://x", "/health") == {"ok": True, "status": 200, "data": {"status": "ok"}}

    monkeypatch.setattr(D.requests, "request", lambda *a, **k: FakeResp({"detail": "bad key"}, 401))
    r = D.api_request("POST", "http://x", "/predict", "k", {"features": [[1]]})
    assert r["ok"] is False and r["status"] == 401

    def boom(*a, **k):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(D.requests, "request", boom)
    r = D.api_request("GET", "http://x", "/health")
    assert r["ok"] is False and r["status"] is None and "refused" in r["error"]


def test_api_request_sends_api_key_header(monkeypatch):
    seen = {}

    def fake(method, url, headers=None, json=None, timeout=None):
        seen.update(headers=headers, url=url)
        return FakeResp({})

    monkeypatch.setattr(D.requests, "request", fake)
    D.api_request("GET", "http://x/", "/health", "secret")
    assert seen["headers"] == {"X-API-Key": "secret"} and seen["url"] == "http://x/health"


def test_fetch_registry_parses_versions_aliases_and_tags(monkeypatch):
    versions = {
        "model_versions": [
            {"version": "1", "status": "READY", "creation_timestamp": 1764000000000, "run_id": "r1",
             "tags": [{"key": "f1", "value": "0.80"}, {"key": "gates_passed", "value": "true"}]},
            {"version": "2", "status": "READY", "creation_timestamp": 1764100000000, "run_id": "r2",
             "tags": [{"key": "f1", "value": "0.85"}, {"key": "accuracy", "value": "0.9"}]},
        ]
    }
    model = {"registered_model": {"aliases": [{"alias": "champion", "version": "2"}]}}

    def fake_get(url, params=None, timeout=None):
        return FakeResp(versions if "model-versions/search" in url else model)

    monkeypatch.setattr(D.requests, "get", fake_get)
    reg = D.fetch_registry("http://mlflow:5000", "production_model")
    assert reg["ok"] and reg["aliases"] == {"champion": "2"}
    df = reg["versions"]
    assert list(df["version"]) == [2, 1]  # newest first
    assert df.iloc[0]["aliases"] == "champion" and df.iloc[0]["f1"] == 0.85
    assert df.iloc[1]["aliases"] == "" and df.iloc[1]["gates_passed"] == "true"


def test_fetch_registry_reports_connection_errors(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(D.requests, "get", boom)
    reg = D.fetch_registry("http://mlflow:5000", "m")
    assert reg["ok"] is False and "down" in reg["error"] and reg["versions"].empty


# ------------------------------------------------------------------ display helpers
def test_compare_display_formats_missing_values_and_signed_delta():
    parsed = D.parse_eval({"metrics": {"f1": 0.9, "accuracy": 0.91, "roc_auc": 0.95}, "champion": None})
    out = D.compare_display(D.champion_vs_challenger(parsed))
    assert set(out["champion"]) == {"\u2013"} and set(out["delta"]) == {"\u2013"}
    assert out.iloc[0]["challenger"] in {"0.9100", "0.9000", "0.9500"}

    parsed2 = D.parse_eval(
        {"metrics": {"f1": 0.9, "accuracy": 0.9, "roc_auc": 0.9}, "champion": {"f1": 0.82, "accuracy": 0.9, "roc_auc": 0.95}}
    )
    out2 = D.compare_display(D.champion_vs_challenger(parsed2)).set_index("metric")
    assert out2.loc["f1 (primary)", "delta"] == "+0.0800"
    assert out2.loc["roc_auc", "delta"] == "-0.0500"
    assert D.compare_display(pd.DataFrame()).empty


def test_histogram_overlay_uses_shared_bins_without_folding():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 2000))
    live = pd.Series(rng.normal(3, 1, 500))  # shifted well beyond the reference range
    h = D.histogram_overlay(ref, live, bins=20)
    for name in ("reference", "live"):
        part = h[h["dataset"] == name]
        assert len(part) == 20 and part["share"].sum() == pytest.approx(1.0)
    # same edges for both datasets, covering the live range (no clipping into the last bin)
    ref_edges = h[h["dataset"] == "reference"][["start", "end"]].to_numpy()
    live_edges = h[h["dataset"] == "live"][["start", "end"]].to_numpy()
    assert np.allclose(ref_edges, live_edges)
    assert ref_edges.max() >= live.max() - 1e-9
    # live mass sits to the right of the reference mass
    centre = lambda p: ((p["start"] + p["end"]) / 2 * p["share"]).sum()  # noqa: E731
    assert centre(h[h["dataset"] == "live"]) > centre(h[h["dataset"] == "reference"]) + 2
    assert D.histogram_overlay(pd.Series(dtype=float), pd.Series(dtype=float)).empty


def test_probability_histogram_labels_counts_and_clipping():
    probs = pd.Series([0.0, 0.05, 0.15, 0.5, 0.99, 1.0, 1.2, -0.1, None])
    h = D.probability_histogram(probs)
    assert list(h["bin"])[:2] == ["0.0-0.1", "0.1-0.2"] and len(h) == 10
    assert h["count"].sum() == 8  # the None is dropped; out-of-range values are clipped into [0, 1]
    assert h.iloc[0]["count"] == 3  # 0.0, 0.05 and the clipped -0.1
    assert h.iloc[-1]["count"] == 3  # 0.99, 1.0 and the clipped 1.2
