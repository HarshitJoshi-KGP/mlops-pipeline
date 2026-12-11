"""Pure helpers for the Streamlit dashboard (no Streamlit import, so they are unit-testable).

Everything here reads the artifacts the pipeline already writes:

    reports/metrics.json, reports/eval_metrics.json, reports/drift_metrics.json,
    reports/drift_report.json (Evidently), reports/model_quality.json,
    logs/predictions.jsonl (written by the API), data/reference/baseline.parquet,
    and the MLflow REST API for the model registry.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yaml

REQUEST_TIMEOUT = 3.0


# --------------------------------------------------------------------------- files
def read_json(path: str | Path) -> dict | None:
    """Return the parsed JSON object, or None if the file is missing or invalid."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_params(root: str | Path) -> dict:
    p = Path(root) / "params.yaml"
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


# --------------------------------------------------------------------------- evaluation
def gate_rows(metrics: dict | None, gates: dict | None) -> list[dict]:
    """Compare holdout metrics with the absolute gates from params.yaml (evaluate section)."""
    if not metrics or not gates:
        return []
    mapping = [("accuracy", "min_accuracy"), ("f1", "min_f1"), ("roc_auc", "min_roc_auc")]
    rows = []
    for metric, gate_key in mapping:
        if metric in metrics and gate_key in gates:
            value, threshold = float(metrics[metric]), float(gates[gate_key])
            rows.append({"metric": metric, "value": value, "gate": threshold, "passed": value >= threshold})
    return rows


def parse_eval(eval_json: dict | None) -> dict:
    """Normalise reports/eval_metrics.json (written by src/models/evaluate.py)."""
    if not eval_json:
        return {}
    champion = eval_json.get("champion")
    return {
        "metrics": eval_json.get("metrics") or {},
        "gates_passed": bool(eval_json.get("gates_passed")),
        "beats_champion": bool(eval_json.get("beats_champion")),
        "promote": bool(eval_json.get("promote")),
        "champion": champion if isinstance(champion, dict) else None,
    }


def champion_vs_challenger(parsed: dict, primary: str = "f1") -> pd.DataFrame:
    """Side-by-side table of challenger (latest model) and champion on the same holdout."""
    if not parsed:
        return pd.DataFrame()
    rows = []
    challenger = parsed.get("metrics") or {}
    champion = parsed.get("champion") or {}
    for name in ("accuracy", "f1", "roc_auc"):
        if name in challenger or name in champion:
            ch, cp = challenger.get(name), champion.get(name)
            rows.append(
                {
                    "metric": name + (" (primary)" if name == primary else ""),
                    "challenger": ch,
                    "champion": cp,
                    "delta": (ch - cp) if (ch is not None and cp is not None) else None,
                }
            )
    return pd.DataFrame(rows)


def compare_display(df: pd.DataFrame) -> pd.DataFrame:
    """String-formatted copy of the challenger/champion table (missing values shown as a dash)."""
    if df.empty:
        return df
    out = df.copy()

    def fmt(value: Any, signed: bool = False) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "\u2013"
        return f"{value:+.4f}" if signed else f"{value:.4f}"

    out["challenger"] = [fmt(v) for v in df["challenger"]]
    out["champion"] = [fmt(v) for v in df["champion"]]
    out["delta"] = [fmt(v, signed=True) for v in df["delta"]]
    return out


# --------------------------------------------------------------------------- drift
def drift_table(drift_report: dict | None) -> pd.DataFrame:
    """Per-feature drift from an Evidently report saved with Report.save_json()."""
    if not drift_report or drift_report.get("skipped"):
        return pd.DataFrame(columns=["feature", "drift_score", "drifted", "stat_test", "threshold"])
    rows: list[dict] = []
    for m in drift_report.get("metrics", []):
        if "DataDriftTable" not in str(m.get("metric", "")):
            continue
        by_col = (m.get("result") or {}).get("drift_by_columns") or {}
        for col, info in by_col.items():
            rows.append(
                {
                    "feature": col,
                    "drift_score": float(info.get("drift_score", float("nan"))),
                    "drifted": bool(info.get("drift_detected", False)),
                    "stat_test": info.get("stattest_name"),
                    "threshold": info.get("stattest_threshold"),
                }
            )
    return pd.DataFrame(rows, columns=["feature", "drift_score", "drifted", "stat_test", "threshold"])


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index of `current` against `reference` (quantile bins of the reference)."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # constant reference feature
        return 0.0 if np.allclose(cur, ref[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(ref, bins=edges)[0] / len(ref)
    cur_pct = np.histogram(cur, bins=edges)[0] / len(cur)
    eps = 1e-4
    ref_pct, cur_pct = np.clip(ref_pct, eps, None), np.clip(cur_pct, eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def feature_psi_table(reference: pd.DataFrame, live: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Quick per-feature PSI of live API traffic against the reference baseline."""
    rows = []
    for col in reference.columns:
        if col in live.columns:
            rows.append({"feature": col, "psi": psi(reference[col].to_numpy(), live[col].to_numpy(), bins)})
    return pd.DataFrame(rows, columns=["feature", "psi"])


def psi_label(value: float) -> str:
    """Conventional PSI reading: <0.1 stable, 0.1-0.25 moderate shift, >0.25 major shift."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if value < 0.1:
        return "stable"
    if value < 0.25:
        return "moderate"
    return "major"


# --------------------------------------------------------------------------- live traffic
def load_prediction_log(path: str | Path, max_rows: int = 5000) -> pd.DataFrame:
    """Read the API prediction log (JSONL). Malformed lines are skipped; keeps the last `max_rows`."""
    p = Path(path)
    cols = ["ts", "prediction", "probability", "model_source"]
    if not p.exists():
        return pd.DataFrame(columns=cols)
    records = []
    with open(p, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and isinstance(rec.get("features"), list):
                records.append(rec)
    records = records[-max_rows:]
    if not records:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(
        {
            "ts": pd.to_datetime([r.get("ts") for r in records], utc=True, errors="coerce"),
            "prediction": [r.get("prediction") for r in records],
            "probability": [r.get("probability") for r in records],
            "model_source": [r.get("model_source") for r in records],
        }
    )
    df.attrs["features"] = [r["features"] for r in records]
    return df


def live_features_frame(log: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """Feature matrix from the log, using the reference column names (matched by position)."""
    feats = log.attrs.get("features") or []
    if not feats:
        return pd.DataFrame(columns=feature_names)
    width = min(len(feature_names), min(len(r) for r in feats))
    arr = np.array([r[:width] for r in feats], dtype=float)
    return pd.DataFrame(arr, columns=feature_names[:width])


def histogram_overlay(reference: pd.Series, live: pd.Series, bins: int = 30) -> pd.DataFrame:
    """Normalised histograms of two samples on shared bin edges that cover both ranges.

    Returns columns start, end, share, dataset (one row per bin and dataset).
    """
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(live, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref) == 0 and len(cur) == 0:
        return pd.DataFrame(columns=["start", "end", "share", "dataset"])
    edges = np.histogram_bin_edges(np.concatenate([ref, cur]), bins=bins)
    parts = []
    for name, values in (("reference", ref), ("live", cur)):
        counts = np.histogram(values, bins=edges)[0]
        share = counts / max(counts.sum(), 1)
        parts.append(
            pd.DataFrame({"start": edges[:-1], "end": edges[1:], "share": share, "dataset": name})
        )
    return pd.concat(parts, ignore_index=True)


def probability_histogram(probabilities: pd.Series, bins: int = 10) -> pd.DataFrame:
    """Counts of predicted probabilities in equal-width bins over [0, 1], with readable labels."""
    probs = pd.to_numeric(probabilities, errors="coerce").dropna().clip(0, 1).to_numpy(dtype=float)
    counts, edges = np.histogram(probs, bins=bins, range=(0.0, 1.0))
    labels = [f"{lo:.1f}-{hi:.1f}" for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    return pd.DataFrame({"bin": labels, "count": counts})


def live_summary(log: pd.DataFrame) -> dict:
    if log.empty:
        return {"n": 0}
    probs = pd.to_numeric(log["probability"], errors="coerce")
    return {
        "n": int(len(log)),
        "positive_rate": float((log["prediction"] == 1).mean()),
        "mean_probability": float(probs.mean()) if probs.notna().any() else None,
        "first_ts": log["ts"].min(),
        "last_ts": log["ts"].max(),
        "model_sources": sorted({str(s) for s in log["model_source"].dropna().unique()}),
    }


def positive_rate_over_time(log: pd.DataFrame, window: int = 50) -> pd.DataFrame:
    """Rolling positive-prediction rate (by row, so it works regardless of traffic rate)."""
    if log.empty:
        return pd.DataFrame(columns=["ts", "positive_rate"])
    out = pd.DataFrame({"ts": log["ts"], "positive_rate": (log["prediction"] == 1).astype(float)})
    out["positive_rate"] = out["positive_rate"].rolling(window=min(window, len(out)), min_periods=1).mean()
    return out


# --------------------------------------------------------------------------- demo traffic
def make_payload(
    n_features: int,
    n_rows: int = 10,
    reference: pd.DataFrame | None = None,
    shift_std: float = 0.0,
    seed: int | None = None,
) -> list[list[float]]:
    """Random feature rows. Drawn from the reference mean/std when available; `shift_std` moves every
    feature by that many reference standard deviations (to demo drift)."""
    rng = np.random.default_rng(seed)
    if reference is not None and reference.shape[1] >= n_features:
        ref = reference.iloc[:, :n_features]
        mean, std = ref.mean().to_numpy(), ref.std().replace(0, 1.0).fillna(1.0).to_numpy()
    else:
        mean, std = np.zeros(n_features), np.ones(n_features)
    x = rng.normal(mean, std, size=(n_rows, n_features)) + shift_std * std
    return [[float(v) for v in row] for row in x]


# --------------------------------------------------------------------------- HTTP: API + MLflow registry
def _headers(api_key: str | None) -> dict:
    return {"X-API-Key": api_key} if api_key else {}


def api_request(method: str, base_url: str, path: str, api_key: str | None = None, json_body: Any = None) -> dict:
    """Call the inference API. Never raises: returns {"ok": bool, "status": int|None, "data"|"error": ...}."""
    url = base_url.rstrip("/") + path
    try:
        resp = requests.request(
            method, url, headers=_headers(api_key), json=json_body, timeout=REQUEST_TIMEOUT
        )
    except requests.RequestException as e:
        return {"ok": False, "status": None, "error": f"{type(e).__name__}: {e}"}
    try:
        body = resp.json()
    except ValueError:
        body = resp.text
    if resp.status_code >= 400:
        return {"ok": False, "status": resp.status_code, "error": body, "data": body}
    return {"ok": True, "status": resp.status_code, "data": body}


def fetch_registry(tracking_uri: str, model_name: str) -> dict:
    """Registered model versions + aliases via the MLflow REST API (no mlflow package needed).

    Returns {"ok": bool, "versions": DataFrame, "aliases": {alias: version}, "error": str|None}.
    """
    base = tracking_uri.rstrip("/")
    out: dict = {"ok": False, "versions": pd.DataFrame(), "aliases": {}, "error": None}
    try:
        r = requests.get(
            f"{base}/api/2.0/mlflow/model-versions/search",
            params={"filter": f"name='{model_name}'", "max_results": 100},
            timeout=REQUEST_TIMEOUT,
        )
        r.raise_for_status()
        versions = r.json().get("model_versions", [])
        m = requests.get(
            f"{base}/api/2.0/mlflow/registered-models/get", params={"name": model_name}, timeout=REQUEST_TIMEOUT
        )
        aliases: dict[str, str] = {}
        if m.status_code == 200:
            for a in (m.json().get("registered_model") or {}).get("aliases", []) or []:
                aliases[str(a.get("alias"))] = str(a.get("version"))
    except (requests.RequestException, ValueError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
        return out

    rows = []
    for v in versions:
        tags = {t.get("key"): t.get("value") for t in v.get("tags", []) or []}
        version = str(v.get("version"))
        ts = v.get("creation_timestamp")
        rows.append(
            {
                "version": int(version) if version.isdigit() else version,
                "aliases": ", ".join(sorted(a for a, ver in aliases.items() if ver == version)),
                "status": v.get("status"),
                "f1": _to_float(tags.get("f1")),
                "accuracy": _to_float(tags.get("accuracy")),
                "gates_passed": tags.get("gates_passed"),
                "created": pd.to_datetime(int(ts), unit="ms", utc=True) if ts else pd.NaT,
                "run_id": v.get("run_id"),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("version", ascending=False).reset_index(drop=True)
    out.update(ok=True, versions=df, aliases=aliases)
    return out


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
