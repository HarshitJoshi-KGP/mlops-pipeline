"""Shared fixtures: an isolated copy of the project skeleton in a temp dir."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

REAL_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def project_root(tmp_path, monkeypatch):
    """Copy the minimal project skeleton into a temp dir and chdir there."""
    for name in ["src", "params.yaml"]:
        src = REAL_ROOT / name
        dst = tmp_path / name
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dst)

    for d in ["data/raw", "data/processed", "data/reference", "models", "reports"]:
        (tmp_path / d).mkdir(parents=True, exist_ok=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


@pytest.fixture()
def mlflow_local(project_root, monkeypatch):
    """Point MLflow at a throw-away local file store."""
    mlruns = project_root / "mlruns"
    mlruns.mkdir()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file://{mlruns}")
    return mlruns


@pytest.fixture()
def set_params(project_root):
    """Override params.yaml sections in the temp project: set_params(drift={"min_samples": 10})."""

    def _set(**sections):
        path = project_root / "params.yaml"
        params = yaml.safe_load(path.read_text())
        for section, values in sections.items():
            params.setdefault(section, {}).update(values)
        path.write_text(yaml.safe_dump(params))

    return _set
