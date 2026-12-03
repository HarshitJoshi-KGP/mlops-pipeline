"""
Prepare stage: load raw data, clean, split by time into a reference baseline
(oldest 30%) and the "current" data (newest 70%) used for training and drift
checks, and write both as parquet.

This template is numeric-only: non-numeric feature columns raise a clear error
(encode them upstream or list them under ``features.drop_columns``).
"""
import logging
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.utils.config import load_params

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TIME_COL = "event_ts"


def load_raw(path: Path) -> pd.DataFrame:
    if not path.exists():
        logger.warning("Raw data not found – creating synthetic classification dataset")
        from sklearn.datasets import make_classification

        X, y = make_classification(
            n_samples=2500,
            n_features=10,
            n_informative=6,
            n_redundant=2,
            n_classes=2,
            random_state=42,
        )
        df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])
        df["target"] = y
        # Fake a time index so we can do a temporal split
        df[TIME_COL] = pd.date_range("2024-01-01", periods=len(df), freq="h")
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return df

    df = pd.read_csv(path)
    if TIME_COL not in df.columns:
        df[TIME_COL] = pd.RangeIndex(len(df))
    return df


def basic_clean(df: pd.DataFrame, target: str) -> pd.DataFrame:
    return df.dropna(subset=[target]).copy()


def select_features(df: pd.DataFrame, target: str, features_cfg: Dict[str, Any] | None) -> pd.DataFrame:
    """Apply ``features.drop_columns`` / ``features.numerical`` and validate dtypes."""
    cfg = features_cfg or {}
    protected = {target, TIME_COL}

    drop = [c for c in (cfg.get("drop_columns") or []) if c in df.columns and c not in protected]
    df = df.drop(columns=drop)

    numerical = cfg.get("numerical") or []
    if numerical:
        missing = [c for c in numerical if c not in df.columns]
        if missing:
            raise ValueError(f"features.numerical lists columns not in the data: {missing}")
        keep = list(numerical) + [c for c in (target, TIME_COL) if c in df.columns]
        df = df[keep]

    feature_cols = [c for c in df.columns if c not in protected]
    non_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(
            f"Non-numeric feature columns {non_numeric}: this template is numeric-only. "
            "Encode them upstream or add them to features.drop_columns."
        )
    return df


def main() -> None:
    params = load_params()
    raw_path = Path(params["data"]["raw_path"])
    processed_path = Path(params["data"]["processed_path"])
    reference_path = Path(params["data"]["reference_path"])
    target = params["data"]["target_column"]

    logger.info("Loading raw data from %s", raw_path)
    df = load_raw(raw_path)
    df = basic_clean(df, target)
    df = select_features(df, target, params.get("features"))

    # Temporal split: oldest 30% = reference, newest 70% = current
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    split_idx = int(len(df) * 0.3)
    ref = df.iloc[:split_idx].drop(columns=[TIME_COL]).copy()
    rest = df.iloc[split_idx:].drop(columns=[TIME_COL]).copy()

    # Impute with statistics learned on the *past* (reference) only, so nothing
    # from the newer data leaks backwards into the baseline.
    num_cols = ref.select_dtypes(include="number").columns.drop(target, errors="ignore")
    medians = ref[num_cols].median()
    ref[num_cols] = ref[num_cols].fillna(medians)
    rest[num_cols] = rest[num_cols].fillna(medians)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.parent.mkdir(parents=True, exist_ok=True)

    rest.to_parquet(processed_path, index=False)
    ref.to_parquet(reference_path, index=False)

    logger.info("Wrote processed data → %s (%d rows)", processed_path, len(rest))
    logger.info("Wrote reference baseline → %s (%d rows) [temporal split]", reference_path, len(ref))


if __name__ == "__main__":
    main()
