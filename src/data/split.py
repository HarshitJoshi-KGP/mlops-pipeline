"""Single source of truth for the train/holdout split.

train, evaluate and model_quality all import this so they are guaranteed to
agree on which rows are the holdout (and which rows the model has seen).
"""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd
from sklearn.model_selection import train_test_split


def holdout_split(df: pd.DataFrame, params: Dict[str, Any]):
    """Return ``X_train, X_test, y_train, y_test`` using the params.yaml settings."""
    target = params["data"]["target_column"]
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(
        X,
        y,
        test_size=params["train"]["test_size"],
        random_state=params["train"]["random_state"],
        stratify=y,
    )
