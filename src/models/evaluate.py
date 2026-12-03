"""
Evaluate stage: absolute gates + challenger-vs-champion comparison.

The champion is re-scored on the *same* holdout as the challenger, so the two
numbers are directly comparable (comparing a champion's old training-run
metrics with a challenger's new ones would not be). Promotes only when the new
model passes the gates and beats the champion (or no champion exists yet).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import mlflow.sklearn
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score

from src.data.split import holdout_split
from src.utils.config import load_params
from src.utils.mlflow_utils import get_client, register_and_alias, setup_mlflow

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

NOT_FOUND = "RESOURCE_DOES_NOT_EXIST"
INVALID_PARAM = "INVALID_PARAMETER_VALUE"


def _is_missing_champion(e: MlflowException) -> bool:
    """True when the registry says the model/alias does not exist.

    A file-based store raises RESOURCE_DOES_NOT_EXIST, but an MLflow *server* (REST) answers a missing
    alias with INVALID_PARAMETER_VALUE ("... alias champion not found."). Both mean "no champion yet".
    Anything else (server down, auth, corrupt store) must still propagate.
    """
    if e.error_code == NOT_FOUND:
        return True
    return e.error_code == INVALID_PARAM and "not found" in str(e).lower()


def score(model, X, y) -> dict:
    """Accuracy / weighted F1 / ROC-AUC (when the model exposes probabilities)."""
    y_pred = model.predict(X)
    metrics = {
        "accuracy": float(accuracy_score(y, y_pred)),
        "f1": float(f1_score(y, y_pred, average="weighted")),
    }
    if hasattr(model, "predict_proba"):
        metrics["roc_auc"] = float(roc_auc_score(y, model.predict_proba(X)[:, 1]))
    return metrics


def score_champion(client: MlflowClient, model_name: str, alias: str, X_test, y_test) -> dict | None:
    """Score the current champion on the given holdout.

    Returns ``None`` only when there is genuinely no champion (alias or model
    missing) or the champion cannot score the current schema. Backend errors
    (server down, auth, corrupt artifacts) propagate: silently treating them
    as "no champion" would promote any model that passes the absolute gates.
    """
    try:
        version = client.get_model_version_by_alias(model_name, alias)
    except MlflowException as e:
        if _is_missing_champion(e):
            logger.info("No existing champion (@%s) for %s", alias, model_name)
            return None
        raise

    model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
    try:
        metrics = score(model, X_test, y_test)
    except Exception as e:  # noqa: BLE001 - schema change etc.
        logger.warning("Champion v%s cannot score the current holdout (%s) – treating as incomparable", version.version, e)
        return None

    return {**metrics, "version": version.version, "run_id": version.run_id, "scored_on": "current_holdout"}


def is_better(
    challenger: dict,
    champion: dict | None,
    primary: str = "f1",
    min_improvement: float = 0.0,
) -> bool:
    """Challenger must beat the champion on the primary metric by MORE than
    ``min_improvement``. Ties do not promote (avoids churn on equal models)."""
    if champion is None:
        return True
    c_score = challenger.get(primary) or 0.0
    ch_score = champion.get(primary) or 0.0
    return c_score > ch_score + min_improvement


def main() -> None:
    params = load_params()
    setup_mlflow()

    model_path = Path("models/model.joblib")
    data_path = Path(params["data"]["processed_path"])
    gates = params["evaluate"]
    model_name = params["mlflow"]["model_name"]
    alias = params["serving"]["model_alias"]

    model = joblib.load(model_path)
    df = pd.read_parquet(data_path)
    _, X_test, _, y_test = holdout_split(df, params)

    metrics = score(model, X_test, y_test)
    report = classification_report(y_test, model.predict(X_test), output_dict=True)

    # Absolute quality gates
    gates_passed = (
        metrics["accuracy"] >= gates["min_accuracy"]
        and metrics["f1"] >= gates["min_f1"]
        and (metrics.get("roc_auc", 1.0) >= gates.get("min_roc_auc", 0.0))
    )

    client = get_client()
    champion = score_champion(client, model_name, alias, X_test, y_test)
    beats_champion = is_better(
        metrics,
        champion,
        primary=gates.get("primary_metric", "f1"),
        min_improvement=float(gates.get("min_improvement", 0.0)),
    )

    promote = gates_passed and beats_champion

    eval_payload = {
        "metrics": metrics,
        "gates_passed": gates_passed,
        "beats_champion": beats_champion,
        "promote": promote,
        "champion": champion,
        "report": report,
    }

    eval_path = Path("reports/eval_metrics.json")
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    with open(eval_path, "w") as f:
        json.dump(eval_payload, f, indent=2)

    html = f"""
    <html><body>
    <h2>Evaluation Report</h2>
    <pre>{json.dumps(metrics, indent=2)}</pre>
    <p>Absolute gates: <b>{'PASS' if gates_passed else 'FAIL'}</b></p>
    <p>Beats champion: <b>{'YES' if beats_champion else 'NO'}</b></p>
    <p>Promote to @{alias}: <b>{'YES' if promote else 'NO'}</b></p>
    </body></html>
    """
    Path("reports/evaluation.html").write_text(html)

    logger.info(
        "Metrics: %s | gates=%s | beats_champion=%s | promote=%s",
        metrics, gates_passed, beats_champion, promote,
    )

    if promote:
        run_id_file = Path("reports/last_run_id.txt")
        if run_id_file.exists():
            run_id = run_id_file.read_text().strip()
            version = register_and_alias(
                model_uri=f"runs:/{run_id}/model",
                model_name=model_name,
                alias=alias,
                tags={
                    "gates_passed": "true",
                    "accuracy": str(metrics["accuracy"]),
                    "f1": str(metrics["f1"]),
                },
            )
            logger.info("Promoted version %s → @%s (previous champion: %s)", version, alias, champion)
        else:
            logger.warning("No last_run_id.txt – skipping registration")
    else:
        logger.warning("Not promoting (gates_passed=%s, beats_champion=%s)", gates_passed, beats_champion)


if __name__ == "__main__":
    main()
