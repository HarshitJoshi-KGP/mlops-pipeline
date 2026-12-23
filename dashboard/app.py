"""Streamlit dashboard for the MLOps pipeline.

Shows what the pipeline already produces: gates and champion-vs-challenger results, the MLflow
registry, Evidently drift, live API traffic, and a playground to send (optionally drifted)
requests to the inference API.

Run:   streamlit run dashboard/app.py

Demo mode: with no reports in the project and no API_URL set (e.g. on Streamlit Community Cloud),
the app shows a saved pipeline run from dashboard/demo/ and serves its model inside this process.
Env / Streamlit secrets: API_URL, MLFLOW_TRACKING_URI, API_KEY, PROJECT_ROOT, PREDICTION_LOG_PATH
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dashboard import data as D  # noqa: E402

ROOT = Path(os.getenv("PROJECT_ROOT") or Path(__file__).resolve().parents[1])
PARAMS = D.load_params(ROOT)
GATES = PARAMS.get("evaluate", {})
DRIFT_CFG = PARAMS.get("drift", {})
MODEL_NAME = PARAMS.get("mlflow", {}).get("model_name", "production_model")
ALIAS = PARAMS.get("serving", {}).get("model_alias", "champion")
TARGET = PARAMS.get("data", {}).get("target_column", "target")

DEMO_DIR = Path(__file__).resolve().parent / "demo"
DEMO = (
    not any(os.getenv(v) for v in ("PROJECT_ROOT", "API_URL", "MLFLOW_TRACKING_URI"))
    and not (ROOT / "reports" / "eval_metrics.json").exists()
    and (DEMO_DIR / "models" / "model.joblib").exists()
)
if DEMO:
    ROOT = DEMO_DIR
REPORTS = ROOT / "reports"
LOG_PATH = Path(
    os.getenv("PREDICTION_LOG_PATH")
    or ROOT / PARAMS.get("serving", {}).get("prediction_log_path", "logs/predictions.jsonl")
)
REFERENCE_PATH = ROOT / PARAMS.get("data", {}).get("reference_path", "data/reference/baseline.parquet")
REGISTRY_SNAPSHOT = Path(__file__).resolve().parent / "demo" / "registry.json"

st.set_page_config(page_title="MLOps Pipeline Dashboard", page_icon="📈", layout="wide")


@st.cache_resource(show_spinner="Loading the model...")
def demo_api():
    """The real inference API, serving the saved model in this process. Logs go to a temporary copy."""
    os.environ["LOCAL_MODEL_PATH"] = str(DEMO_DIR / "models" / "model.joblib")
    log = Path(tempfile.mkdtemp()) / "predictions.jsonl"
    shutil.copy(DEMO_DIR / "logs" / "predictions.jsonl", log)
    os.environ["PREDICTION_LOG_PATH"] = str(log)
    from fastapi.testclient import TestClient

    from src.serving.app import app

    client = TestClient(app)
    client.__enter__()  # runs the API's startup, which loads the model
    return client, log


def call_api(method: str, path: str, json_body=None) -> dict:
    if not DEMO:
        return D.api_request(method, api_url, path, api_key, json_body)
    response = demo_api()[0].request(method, path, json=json_body)
    if response.status_code >= 400:
        return {"ok": False, "status": response.status_code, "error": response.text}
    return {"ok": True, "status": response.status_code, "data": response.json()}


def cfg(name: str, default: str = "") -> str:
    """Read a setting from Streamlit secrets, then the environment, then a default.

    st.secrets raises when no secrets file exists (e.g. local dev), so it is wrapped.
    """
    try:
        return str(st.secrets[name])
    except Exception:
        return os.getenv(name, default)


def load_registry_snapshot() -> dict | None:
    """Saved copy of the MLflow registry, used when the live server is unreachable."""
    if not REGISTRY_SNAPSHOT.exists():
        return None
    try:
        raw = json.loads(REGISTRY_SNAPSHOT.read_text(encoding="utf-8"))
        return {
            "ok": True,
            "versions": pd.DataFrame(raw["versions"]),
            "aliases": raw.get("aliases", {}),
            "error": None,
        }
    except Exception:
        return None


# ----------------------------------------------------------------------------- sidebar
if DEMO:
    LOG_PATH = demo_api()[1]
    st.sidebar.info(
        "**Demo mode.** A saved pipeline run on synthetic data. Predictions are live; the drift report and "
        "registry are saved copies. Set `API_URL` to connect to a running stack."
    )
    st.sidebar.button("Refresh")
    api_url = mlflow_uri = api_key = None
else:
    with st.sidebar:
        st.header("Connections")
        api_url = st.text_input("Inference API", cfg("API_URL", "http://localhost:8000"))
        mlflow_uri = st.text_input("MLflow tracking server", cfg("MLFLOW_TRACKING_URI", "http://localhost:5000"))
        api_key = st.text_input("API key (if enabled)", cfg("API_KEY", ""), type="password") or None
        st.button("Refresh", help="Re-read reports, logs and the API")
        st.caption(f"Project root: `{ROOT}`")
        st.caption(f"Prediction log: `{LOG_PATH}`")


@st.cache_data(show_spinner=False)
def load_reference(path: str, mtime: float) -> pd.DataFrame | None:
    p = Path(path)
    return pd.read_parquet(p) if p.exists() else None


def reference_features() -> pd.DataFrame | None:
    mtime = REFERENCE_PATH.stat().st_mtime if REFERENCE_PATH.exists() else 0.0
    ref = load_reference(str(REFERENCE_PATH), mtime)
    if ref is None:
        return None
    return ref.drop(columns=[TARGET], errors="ignore")


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


# ----------------------------------------------------------------------------- data
health = call_api("GET", "/health")
model_info = call_api("GET", "/model-info")
eval_parsed = D.parse_eval(D.read_json(REPORTS / "eval_metrics.json"))
drift_metrics = D.read_json(REPORTS / "drift_metrics.json")
drift_report = D.read_json(REPORTS / "drift_report.json")
quality = D.read_json(REPORTS / "model_quality.json")
log = D.load_prediction_log(LOG_PATH)
reference = reference_features()
n_features = None
if health["ok"]:
    n_features = health["data"].get("n_features")
if n_features is None and reference is not None:
    n_features = reference.shape[1]

st.title("MLOps Pipeline Dashboard")
st.caption("DVC pipeline · MLflow registry · Evidently drift · FastAPI inference · live traffic")

tab_overview, tab_model, tab_drift, tab_live, tab_try = st.tabs(
    ["Overview", "Model & registry", "Drift", "Live traffic", "Try the API"]
)

# ----------------------------------------------------------------------------- overview
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    if health["ok"]:
        c1.metric("Inference API", "online")
        model_source = str(health["data"].get("model_source", "?"))
        c2.metric("Model source", model_source.split(":", 1)[0])
        c3.metric("Input features", str(n_features if n_features is not None else "?"))
    else:
        c1.metric("Inference API", "unreachable")
        model_source = None
        c2.metric("Model source", "-")
        c3.metric("Input features", str(n_features) if n_features is not None else "-")
        st.warning(
            f"Cannot reach the API at {api_url} ({health.get('error') or health.get('status')}). "
            "Start it with `make serve` or `docker compose up`."
        )
    summary = D.live_summary(log)
    c4.metric("Logged predictions", summary["n"])
    if model_source:
        st.caption(f"Serving `{model_source}`")

    st.subheader("Pipeline status")
    p1, p2, p3, p4 = st.columns(4)
    if eval_parsed:
        p1.metric("Gates", "passed" if eval_parsed["gates_passed"] else "FAILED")
        p2.metric("Beats champion", "yes" if eval_parsed["beats_champion"] else "no")
        p3.metric("Promoted", "yes" if eval_parsed["promote"] else "no")
    else:
        p1.info("No evaluation report yet. Run `make pipeline`.")
    if drift_metrics:
        if drift_metrics.get("skipped"):
            p4.metric("Drift check", "skipped (too few samples)")
        else:
            p4.metric("Dataset drift", "DETECTED" if drift_metrics.get("dataset_drift") else "none")
    else:
        p4.info("No drift report yet.")

# ----------------------------------------------------------------------------- model & registry
with tab_model:
    st.subheader("Quality gates (holdout)")
    rows = D.gate_rows(eval_parsed.get("metrics"), GATES)
    if rows:
        gdf = pd.DataFrame(rows).assign(status=lambda d: d["passed"].map({True: "pass", False: "FAIL"}))
        st.dataframe(gdf[["metric", "value", "gate", "status"]], hide_index=True, use_container_width=True)
    else:
        st.info("No evaluation metrics found in `reports/eval_metrics.json`.")

    st.subheader("Challenger vs champion (same holdout)")
    cmp_df = D.champion_vs_challenger(eval_parsed, GATES.get("primary_metric", "f1"))
    if not cmp_df.empty:
        st.dataframe(D.compare_display(cmp_df), hide_index=True, use_container_width=True)
        if eval_parsed.get("champion") is None:
            st.caption("No champion existed when this model was evaluated, so it was promoted automatically if it passed the gates.")
    else:
        st.info("Nothing to compare yet.")

    st.subheader(f"MLflow registry: {MODEL_NAME}")
    reg = (load_registry_snapshot() if DEMO else None) or D.fetch_registry(mlflow_uri or "", MODEL_NAME)
    live_error = reg.get("error")
    if not reg["ok"]:
        snap = load_registry_snapshot()
        if snap is not None:
            reg = snap
            st.info(
                "The live MLflow server is not reachable, so this shows a saved snapshot of the registry "
                f"(`dashboard/demo/registry.json`). Live error: {live_error}"
            )
    if reg["ok"] and not reg["versions"].empty:
        if reg["aliases"]:
            st.caption("Aliases: " + ", ".join(f"@{a} → v{v}" for a, v in sorted(reg["aliases"].items())))
        st.dataframe(reg["versions"].drop(columns=["run_id"], errors="ignore"), hide_index=True, use_container_width=True)
        if "f1" in reg["versions"].columns:
            hist = reg["versions"].dropna(subset=["f1"]).sort_values("version")
            if len(hist) >= 2:
                st.caption("F1 recorded at registration, by version")
                st.line_chart(hist.set_index("version")["f1"])
    elif reg["ok"]:
        st.info("The registry has no versions yet. Run the pipeline so `evaluate` can register and promote a model.")
    else:
        st.warning(f"Cannot read the registry at {mlflow_uri}: {reg['error']}")

# ----------------------------------------------------------------------------- drift
with tab_drift:
    if not drift_metrics:
        st.info("No drift report found. Run `make drift` (or `dvc repro`).")
    else:
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Drift source", str(drift_metrics.get("drift_source", "?")).split(":")[0].replace("_", " "))
        d2.metric("Reference / current rows", f"{drift_metrics.get('n_reference', 0)} / {drift_metrics.get('n_current', 0)}")
        d3.metric(
            "Drifted features",
            f"{drift_metrics.get('number_of_drifted_columns', 0)} of {drift_metrics.get('number_of_columns', 0)}",
        )
        d4.metric("Retrain recommended", "yes" if drift_metrics.get("should_retrain") else "no")
        share = float(drift_metrics.get("share_of_drifted_columns", 0.0))
        thr = float(drift_metrics.get("threshold_used", DRIFT_CFG.get("dataset_drift_threshold", 0.3)))
        st.progress(min(share, 1.0), text=f"Share of drifted features {share:.0%} (retrain threshold {thr:.0%})")
        if drift_metrics.get("skipped"):
            st.info("The last check was skipped because there were too few samples for a reliable comparison.")

    table = D.drift_table(drift_report)
    if not table.empty:
        st.subheader("Evidently per-feature drift score")
        psi_thr = float(DRIFT_CFG.get("psi_threshold", 0.2))
        bars = (
            alt.Chart(table)
            .mark_bar()
            .encode(
                x=alt.X("feature:N", sort=None),
                y=alt.Y("drift_score:Q", title="drift score (PSI)"),
                color=alt.condition(alt.datum.drifted, alt.value("#d62728"), alt.value("#1f77b4")),
                tooltip=["feature", "drift_score", "drifted", "stat_test"],
            )
        )
        rule = alt.Chart(pd.DataFrame({"y": [psi_thr]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")
        st.altair_chart(bars + rule, use_container_width=True)
        st.caption(f"Dashed line: PSI threshold {psi_thr} from `params.yaml`. Evidently reports the first 8 features in detail.")
        st.dataframe(table, hide_index=True, use_container_width=True)

    st.subheader("Live traffic vs reference baseline (quick PSI)")
    if reference is None:
        st.info("Reference baseline not found (`data/reference/baseline.parquet`).")
    elif log.empty:
        st.info("No live traffic logged yet. Send requests from the **Try the API** tab.")
    else:
        live = D.live_features_frame(log, list(reference.columns))
        psi_df = D.feature_psi_table(reference, live)
        psi_df["reading"] = psi_df["psi"].map(D.psi_label)
        st.dataframe(psi_df, hide_index=True, use_container_width=True)
        st.caption("PSI under 0.1 is stable, 0.1 to 0.25 a moderate shift, above 0.25 a major shift. Computed here from the last logged requests.")

    report_html = REPORTS / "drift_report.html"
    if report_html.exists():
        with st.expander("Full Evidently report"):
            components.html(report_html.read_text(encoding="utf-8", errors="replace"), height=800, scrolling=True)

# ----------------------------------------------------------------------------- live traffic
with tab_live:
    summary = D.live_summary(log)
    if summary["n"] == 0:
        st.info("The prediction log is empty. Send a few requests from the **Try the API** tab.")
    else:
        l1, l2, l3 = st.columns(3)
        l1.metric("Predictions logged", summary["n"])
        l2.metric("Positive rate", pct(summary["positive_rate"]))
        l3.metric("Mean probability", "n/a" if summary["mean_probability"] is None else f"{summary['mean_probability']:.3f}")

        st.subheader("Rolling positive rate")
        st.line_chart(D.positive_rate_over_time(log).set_index("ts")["positive_rate"])

        if log["probability"].notna().any():
            st.subheader("Predicted probability distribution")
            st.bar_chart(D.probability_histogram(log["probability"]).set_index("bin")["count"])

        if reference is not None:
            st.subheader("Feature explorer: reference vs live")
            live = D.live_features_frame(log, list(reference.columns))
            feature = st.selectbox("Feature", list(live.columns))
            if feature:
                overlay = D.histogram_overlay(reference[feature], live[feature])
                chart = (
                    alt.Chart(overlay)
                    .mark_bar(opacity=0.55)
                    .encode(
                        x=alt.X("start:Q", title=feature),
                        x2="end:Q",
                        y=alt.Y("share:Q", stack=None, title="share of rows"),
                        color=alt.Color("dataset:N", scale=alt.Scale(range=["#ff7f0e", "#1f77b4"], domain=["live", "reference"])),
                        tooltip=["dataset", "start", "end", "share"],
                    )
                )
                st.altair_chart(chart, use_container_width=True)
                st.caption("Both histograms use the same bins, spanning the reference and live ranges.")

    if quality:
        st.subheader("Model quality report")
        st.caption(f"Source: {quality.get('source')}")
        q1, q2 = st.columns(2)
        q1.caption("Prediction statistics")
        q1.json(quality.get("prediction_stats", {}))
        q2.caption("Performance (needs labels)")
        q2.json(quality.get("performance", {}) or {"note": "no labels available in the log"})

# ----------------------------------------------------------------------------- try the API
with tab_try:
    st.write("Send requests to the inference API. Every request is appended to the prediction log, which feeds the drift check.")
    if not health["ok"]:
        st.warning(
            "The API is not reachable, so requests will fail. To use this tab, run the API locally "
            "(`docker compose up`) or set `API_URL` to a hosted instance."
        )
    if n_features is None:
        st.info("The number of input features is unknown (API offline and no reference baseline).")
    else:
        col_a, col_b = st.columns(2)
        n_rows = col_a.slider("Rows per request", 1, 200, 20)
        shift = col_b.slider("Shift features by N standard deviations", 0.0, 3.0, 0.0, 0.25)
        st.caption("Shift 0 = traffic like the training data. Raise it to simulate drift, then " + ("open **Drift** to see the quick PSI move." if DEMO else "run `make drift`."))

        if "history" not in st.session_state:
            st.session_state["history"] = []
        if st.button("Send random batch", type="primary"):
            payload = D.make_payload(int(n_features), n_rows, reference, shift)
            result = call_api("POST", "/predict", {"features": payload})
            if result["ok"]:
                preds = result["data"]["predictions"]
                st.success(f"{len(preds)} predictions, positive rate {sum(preds) / len(preds):.0%}, model {result['data'].get('model_source')}")
                st.session_state["history"].append(
                    {"rows": len(preds), "shift_std": shift, "positive_rate": sum(preds) / len(preds)}
                )
            else:
                st.error(f"Request failed ({result.get('status')}): {result.get('error')}")
        if st.session_state["history"]:
            st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True, use_container_width=True)

    if not DEMO:
        st.divider()
    if not DEMO and st.button("Reload champion model (POST /reload)"):
        result = call_api("POST", "/reload")
        if result["ok"]:
            st.success(f"Reloaded: {result['data'].get('model_source')}")
        else:
            st.error(f"Reload failed ({result.get('status')}): {result.get('error')}")
