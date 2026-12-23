# MLOps Pipeline
![CI](https://github.com/HarshitJoshi-KGP/mlops-pipeline/actions/workflows/ci.yml/badge.svg)
[![Live demo](https://img.shields.io/badge/demo-Streamlit-ff4b4b.svg)](https://vnafwt6jayxgiq4u2i8jnv.streamlit.app/)


A small, honest, end-to-end MLOps **starter template**: versioned pipeline (DVC), experiment tracking and
model registry (MLflow), drift detection (Evidently), an inference API (FastAPI) and CI/CD (GitHub Actions).
It ships with a synthetic numeric dataset so everything runs out of the box.

## Architecture

```
data/raw ──► prepare ──► train ──► evaluate ──► (promote @champion in MLflow registry)
                │                      │
                ▼                      ▼
     reference baseline         FastAPI (/predict) ──► logs/predictions.jsonl (live features)
                │                                              │
                └──────────────► drift_check ◄─────────────────┘
                                     │  (Evidently, PSI per feature)
                                     ▼
                          should_retrain? ──► retrain.yml (dvc repro --force)
```

* **prepare** – temporal split: oldest 30 % = reference baseline, newest 70 % = current data. Imputation uses
  statistics from the reference only. Numeric-only (see *Adapting*).
* **train / evaluate** – both use `src/data/split.py`, so they agree on the holdout. The **champion is re-scored
  on the same holdout** as the challenger; promotion needs the absolute gates *and* beating the champion
  (ties do not promote).
* **drift_check** – compares the reference against *live API traffic* (`logs/predictions.jsonl`) when it has at least
  `drift.min_samples` rows, otherwise against the processed data. The target is excluded.
  `drift.psi_threshold` is the per-feature PSI cut-off; `drift.dataset_drift_threshold` is the share of drifted
  features that triggers a retrain.
* **model_quality** – prediction drift on live traffic (no labels needed) or real accuracy/F1 on the *holdout* rows.
* **serving** – loads `models:/<name>@champion`, falls back to `models/model.joblib`. `POST /reload` picks up a newly
  promoted champion without a restart (and keeps the old model if MLflow is unreachable). Optional `API_KEY` env
  var enables `X-API-Key` auth on `/predict`, `/reload`, `/prediction-stats`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install                      # runtime + dev requirements
dvc init --no-scm                 # or `dvc init` inside a git repo
mlflow server --host 127.0.0.1 --port 5000 &    # or set MLFLOW_TRACKING_URI to a file:// URI
make pipeline                     # dvc repro: prepare → train → evaluate → drift_check → model_quality
make serve                        # API on :8000
make dashboard                    # Streamlit dashboard on :8501
make test && make lint
```

Docker: `docker compose up --build` starts MLflow + the API (`API_KEY=... docker compose up` to require a key).

### Try the drift → retrain loop

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
     -d '{"features": [[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]]}'   # repeat with real traffic
python scripts/inject_drift.py --severity 0.8   # or just send shifted traffic to the API
make drift                                      # drift check + `dvc repro --force` if drift is found
```

## Dashboard (Streamlit)

![Drift tab](docs/dashboard.png)

**Without any setup:** on a fresh clone, `streamlit run dashboard/app.py` opens in demo mode. It shows a saved
pipeline run from `dashboard/demo/` and serves that run's model inside the app, so you can send normal or shifted
traffic and watch the PSI move. To host it on Streamlit Community Cloud, set the main file to `dashboard/app.py`
and choose Python 3.11 under Advanced settings. Demo mode ends as soon as the pipeline has produced its own
reports, or `API_URL`, `MLFLOW_TRACKING_URI` or `PROJECT_ROOT` is set.

**With your own pipeline:**

A read-mostly dashboard over everything the pipeline produces. It needs no extra services: it reads `reports/`, the API's
prediction log and the reference baseline from disk, and talks to the inference API and the MLflow server over HTTP.

```bash
pip install -r requirements-dashboard.txt
make pipeline && make serve        # produce the reports and start the API (separate terminals)
make dashboard                     # http://localhost:8501
# or everything in containers:  docker compose up --build   (dashboard on :8501)
```

| Tab | What it shows |
|---|---|
| Overview | API health, serving model, quality gate result, promotion decision, drift status |
| Model & registry | holdout metrics against the gates, challenger vs champion on the same holdout, MLflow registered versions with their `@champion` alias and the F1 recorded at registration |
| Drift | Evidently per-feature drift score against the PSI threshold, share of drifted features against the retrain threshold, a quick PSI of live traffic against the baseline, the full Evidently report |
| Live traffic | rolling positive rate, probability distribution, reference-vs-live histogram for any feature, model-quality report |
| Try the API | send random batches (optionally shifted by N standard deviations to simulate drift), reload the champion |

Configuration: `API_URL`, `MLFLOW_TRACKING_URI`, `API_KEY`, `PROJECT_ROOT`, `PREDICTION_LOG_PATH` (also editable in the sidebar).
The registry view uses MLflow's REST API, so the dashboard image does not need the `mlflow` package. Every panel degrades to a
hint when its source is missing (no reports yet, API offline, registry unreachable). The helpers in `dashboard/data.py` are
plain functions covered by `tests/test_dashboard.py`; `tests/test_dashboard_app.py` renders the whole app with Streamlit's `AppTest`.

To see drift appear: open **Try the API**, send a few batches with shift 0, run `make drift`, then send batches with shift 2 or
more and run `make drift` again.

## Configuration (`params.yaml`)

| Section | Key | Meaning |
|---|---|---|
| `evaluate` | `min_accuracy`, `min_f1`, `min_roc_auc` | absolute gates (CI fails below them) |
| `evaluate` | `primary_metric`, `min_improvement` | champion comparison |
| `drift` | `source` | `auto` \| `prediction_log` \| `processed` |
| `drift` | `psi_threshold`, `dataset_drift_threshold` | per-feature and dataset-level thresholds |
| `drift` | `min_samples`, `live_window`, `retrain_on_drift` | sample floor, rows used, on/off switch |
| `features` | `drop_columns`, `numerical` | columns removed / whitelisted before training |

## CI/CD

* `ci.yml` – on push/PR: lint → tests → `dvc repro` → gate check → (on main) build the API image **with the
  trained model baked in**, push only if Docker Hub secrets exist. The nightly cron runs **only** the drift job,
  which dispatches `retrain.yml` when drift is found.
* `retrain.yml` – `dvc repro --force`, verify gates, upload artifacts. Serialised with a concurrency group.
* `.github/actions/setup-mlflow-dvc` – shared setup. With no `MLFLOW_TRACKING_URI` secret it starts a local MLflow
  and **caches its state between runs** so the registry/champion survives; for real use set the secret to a
  remote tracking server (the cache is best-effort and expires).

## Known limitations (by design for a template)

* There is no data ingestion: "new data" in CI is the synthetic set, and a CI runner sees no live traffic
  (the nightly job compares reference vs processed data; run `make drift` next to the API for live monitoring).
  Retraining on unchanged data yields a tie, so nothing is promoted.
* `evaluate` scores the same holdout `train` reports on. It is a gate, not an independent test set.
* Registry promotion happens inside the `evaluate` DVC stage (side effect outside DVC's cache).
* The prediction log is a local JSONL file and contains raw features – treat it as sensitive. It rotates by size
  (`serving.prediction_log_max_mb`, default 50 MB, `prediction_log_backups` = 3; `PREDICTION_LOG_MAX_BYTES` overrides).
  With several uvicorn workers rotation is per-process; use a log shipper / logrotate for multi-worker setups.
* After `scripts/inject_drift.py` use `make drift`, **not** `dvc repro drift_check` (DVC re-runs `prepare` and erases the injected drift).
* No model/data lineage beyond MLflow run ids; DVC remotes are not configured by default.

## Adapting to your project

1. Put your CSV at `data/raw/dataset.csv` (needs the `target` column; an `event_ts` column enables the temporal split).
2. Set `data.target_column`, `features.drop_columns`; encode categoricals upstream (the template is numeric-only).
3. Adjust the gates and drift thresholds in `params.yaml`; add models in `src/models/train.py:get_model`.

## Layout

```
src/data/{prepare,split}.py   src/models/{train,evaluate}.py   src/serving/app.py
src/monitoring/{drift,model_quality}.py   src/utils/{config,mlflow_utils}.py
scripts/{check_drift_and_trigger,inject_drift}.py   dashboard/{app,data}.py   tests/   docker/   .github/
```
