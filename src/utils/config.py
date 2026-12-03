"""Load and validate params.yaml."""
import os
from pathlib import Path
from typing import Any, Dict

import yaml


def load_params(path: str | Path = "params.yaml") -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"params.yaml not found at {path}")

    with open(path) as f:
        params = yaml.safe_load(f)

    # Expand simple environment variable placeholders
    def expand(obj):
        if isinstance(obj, dict):
            return {k: expand(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [expand(i) for i in obj]
        if isinstance(obj, str) and obj.startswith("${") and obj.endswith("}"):
            # ${VAR:default}
            inner = obj[2:-1]
            if ":" in inner:
                var, default = inner.split(":", 1)
                return os.getenv(var, default)
            return os.getenv(inner, obj)
        return obj

    return expand(params)
