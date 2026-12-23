"""
FastAPI inference service.

Loads the model from the MLflow registry (@champion) with a local fallback,
validates the input, keeps in-memory stats and appends every prediction (with
its input features) to a JSONL file (``serving.prediction_log_path``) that the
drift and model_quality monitors read.

Security: set ``API_KEY`` to require an ``X-API-Key`` header on /predict,
/reload and /prediction-stats. With it unset the API is open (dev default).
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import threading
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.utils.config import load_params

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_model = None
_model_source = "none"
_n_features: Optional[int] = None
_prediction_log: deque = deque(maxlen=5000)
_log_lock = threading.Lock()


@lru_cache(maxsize=1)
def _default_log_path() -> str:
    return load_params()["serving"].get("prediction_log_path", "logs/predictions.jsonl")


def _log_path() -> Path:
    return Path(os.getenv("PREDICTION_LOG_PATH") or _default_log_path())


def _log_limits() -> tuple[int, int]:
    """(max_bytes, backups) for the prediction log. Env vars override params.yaml."""
    cfg = load_params()["serving"]
    max_bytes = os.getenv("PREDICTION_LOG_MAX_BYTES")
    max_bytes = int(max_bytes) if max_bytes is not None else int(float(cfg.get("prediction_log_max_mb", 50)) * 1024 * 1024)
    return max_bytes, int(cfg.get("prediction_log_backups", 3))


def _rotate_log_if_needed(path: Path) -> None:
    """Size-based rotation: predictions.jsonl -> .1 -> .2 ... (oldest dropped). Call under _log_lock."""
    max_bytes, backups = _log_limits()
    if max_bytes <= 0 or not path.exists() or path.stat().st_size < max_bytes:
        return
    if backups <= 0:
        path.unlink()
        return
    oldest = path.with_name(f"{path.name}.{backups}")
    if oldest.exists():
        oldest.unlink()
    for i in range(backups - 1, 0, -1):
        src = path.with_name(f"{path.name}.{i}")
        if src.exists():
            src.rename(path.with_name(f"{path.name}.{i + 1}"))
    path.rename(path.with_name(f"{path.name}.1"))


def _persist_predictions(X: np.ndarray, preds: list, proba: Optional[list]) -> None:
    """Append one JSON line per predicted row. Never lets logging break serving."""
    try:
        path = _log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat()
        lines = []
        for i, row in enumerate(X.tolist()):
            lines.append(json.dumps({
                "ts": ts,
                "features": row,
                "prediction": int(preds[i]),
                "probability": float(proba[i][1]) if proba and len(proba[i]) > 1 else None,
                "model_source": _model_source,
            }))
        with _log_lock:
            _rotate_log_if_needed(path)
            with open(path, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not persist predictions: %s", e)


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = os.getenv("API_KEY")
    if not expected:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class PredictRequest(BaseModel):
    features: List[List[float]] = Field(..., description="2-D array of feature vectors")

    @field_validator("features")
    @classmethod
    def non_empty(cls, v):
        if not v or not v[0]:
            raise ValueError("features must be a non-empty 2-D list")
        return v


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    predictions: List[int]
    probabilities: Optional[List[List[float]]] = None
    model_source: str


def _load_model(allow_fallback: bool = True):
    """Return ``(model, source)``. With ``allow_fallback=False`` MLflow errors propagate."""
    params = load_params()
    local_path = Path(os.getenv("LOCAL_MODEL_PATH") or "models/model.joblib")
    if os.getenv("LOCAL_MODEL_PATH"):  # explicit choice: do not contact MLflow
        return joblib.load(local_path), f"local:{local_path.name}"
    try:
        import mlflow
        import mlflow.sklearn

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", params["mlflow"]["tracking_uri"]))
        model_name = params["mlflow"]["model_name"]
        alias = params["serving"]["model_alias"]
        model_uri = f"models:/{model_name}@{alias}"
        model = mlflow.sklearn.load_model(model_uri)
        logger.info("Loaded model from MLflow: %s", model_uri)
        return model, f"mlflow:{model_name}@{alias}"
    except Exception as e:
        if not allow_fallback:
            raise
        logger.warning("Could not load from MLflow (%s) – falling back to local file", e)

    if local_path.exists():
        logger.info("Loaded local model from %s", local_path)
        return joblib.load(local_path), "local:models/model.joblib"
    raise RuntimeError("No model available (neither MLflow nor local file)")


def _install_model(model, source: str) -> None:
    global _model, _model_source, _n_features
    if hasattr(model, "n_features_in_"):
        n_features = int(model.n_features_in_)
    elif hasattr(model, "feature_names_in_"):
        n_features = len(model.feature_names_in_)
    else:
        n_features = None
    _model, _model_source, _n_features = model, source, n_features


def load_model() -> None:
    model, source = _load_model(allow_fallback=True)
    _install_model(model, source)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="MLOps Pipeline Inference API",
    description="Serves the champion model (MLflow alias or local fallback)",
    version="1.2.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    loaded = _model is not None
    body = {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "model_source": _model_source,
        "n_features": _n_features,
        "logged_predictions": len(_prediction_log),
    }
    return JSONResponse(body, status_code=200 if loaded else 503)


@app.post("/reload", dependencies=[Depends(require_api_key)])
def reload_model():
    """Pick up a newly promoted @champion without restarting.

    No silent local fallback here: if MLflow is unreachable the current model keeps serving.
    """
    try:
        model, source = _load_model(allow_fallback=False)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Reload failed, keeping current model: {e}") from e
    _install_model(model, source)
    return {"status": "reloaded", "model_source": _model_source, "n_features": _n_features}


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(require_api_key)])
def predict(req: PredictRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        X = np.asarray(req.features, dtype=float)
    except ValueError as e:  # ragged rows
        raise HTTPException(status_code=422, detail="features must be a rectangular 2-D list") from e
    if X.ndim != 2:
        raise HTTPException(status_code=422, detail="features must be 2-D")
    if not np.isfinite(X).all():
        raise HTTPException(status_code=422, detail="features must be finite numbers")

    if _n_features is not None and X.shape[1] != _n_features:
        raise HTTPException(
            status_code=422,
            detail=f"Expected {_n_features} features, got {X.shape[1]}",
        )

    # Models trained on a DataFrame expect feature names; pass them to avoid sklearn warnings
    names = getattr(_model, "feature_names_in_", None)
    X_in = pd.DataFrame(X, columns=list(names)) if names is not None and len(names) == X.shape[1] else X

    preds = _model.predict(X_in).tolist()
    proba = _model.predict_proba(X_in).tolist() if hasattr(_model, "predict_proba") else None

    _persist_predictions(X, preds, proba)
    _prediction_log.append({
        "ts": datetime.now(timezone.utc).isoformat(),
        "n": len(preds),
        "positive_rate": float(np.mean(preds)) if preds else 0.0,
        "model_source": _model_source,
    })

    return PredictResponse(
        predictions=preds,
        probabilities=proba,
        model_source=_model_source,
    )


@app.get("/model-info")
def model_info():
    return {
        "source": _model_source,
        "type": type(_model).__name__ if _model else None,
        "n_features": _n_features,
    }


@app.get("/prediction-stats", dependencies=[Depends(require_api_key)])
def prediction_stats():
    if not _prediction_log:
        return {"count": 0}
    rates = [e["positive_rate"] for e in _prediction_log]
    return {
        "count": len(_prediction_log),
        "mean_positive_rate": float(np.mean(rates)),
        "last": _prediction_log[-1],
    }
