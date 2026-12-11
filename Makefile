.PHONY: help install init pipeline drift serve dashboard lint test clean docker-up docker-down

help:
	@echo "Available targets:"
	@echo "  install     - create venv and install dependencies"
	@echo "  init        - initialize DVC + local remote"
	@echo "  pipeline    - run full DVC pipeline (dvc repro)"
	@echo "  drift       - run drift check + optional trigger"
	@echo "  serve       - start FastAPI locally"
	@echo "  dashboard   - start the Streamlit dashboard on :8501"
	@echo "  lint        - ruff check"
	@echo "  test        - run pytest"
	@echo "  docker-up   - start MLflow + API with docker compose"
	@echo "  docker-down - stop containers"
	@echo "  clean       - remove generated artifacts"

install:
	python -m venv .venv
	. .venv/bin/activate && pip install -U pip && pip install -r requirements.txt -r requirements-dev.txt

init:
	[ -d .dvc ] || dvc init
	mkdir -p dvc-storage
	dvc remote add -d local_remote ./dvc-storage || true
	mkdir -p data/raw data/processed data/reference models reports
	touch data/raw/.gitkeep data/processed/.gitkeep data/reference/.gitkeep models/.gitkeep reports/.gitkeep

pipeline:
	dvc repro

drift:
	python -m src.monitoring.drift
	python scripts/check_drift_and_trigger.py --local-repro

serve:
	uvicorn src.serving.app:app --reload --host 0.0.0.0 --port 8000

dashboard:
	streamlit run dashboard/app.py

lint:
	ruff check src/ scripts/ tests/ dashboard/

test:
	pytest tests/ -v

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down

clean:
	rm -rf data/processed/* data/reference/* models/* reports/* mlflow/ mlruns/ .dvc/cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
