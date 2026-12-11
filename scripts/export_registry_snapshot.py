"""Save the MLflow model registry to dashboard/demo/registry.json.

The dashboard falls back to this file when the live MLflow server is unreachable
(e.g. on Streamlit Community Cloud).

Run from the repo root with your MLflow server up:
    PYTHONPATH=. python scripts/export_registry_snapshot.py [tracking_uri] [model_name]
"""
import json
import sys
from pathlib import Path

from dashboard import data as D

uri = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5000"
model_name = sys.argv[2] if len(sys.argv) > 2 else "production_model"

reg = D.fetch_registry(uri, model_name)
if not reg["ok"]:
    sys.exit(f"Cannot read registry at {uri}: {reg['error']}")

out = {
    "aliases": reg["aliases"],
    "versions": json.loads(reg["versions"].to_json(orient="records")),
}
dest = Path("dashboard/demo/registry.json")
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"Saved {len(out['versions'])} version(s) to {dest}")
