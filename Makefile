# Entry points for humans and CI. Windows without make: run the command after each target by hand.
.DEFAULT_GOAL := help
export PYTHONUTF8 := 1

.PHONY: help setup data train slices test lint format check up down restart-api traffic traffic-shifted drift report

help: ## List the targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

setup: ## Install the locked dependencies (incl. dev tools)
	uv sync --locked

data: ## Download the TLC month and verify it against the DVC md5
	uv run python -m src.fetch_data

train: data ## Run the DVC pipeline (train, log to MLflow, write models/)
	uv run dvc repro

slices: ## Error per distance band / pickup zone -> reports/slice_metrics.json
	uv run python -m src.slice_metrics

test: ## Unit and API tests with coverage
	uv run pytest

lint: ## Ruff lint + format check
	uv run ruff check src tests
	uv run ruff format --check src tests

format: ## Auto-fix lint and format
	uv run ruff check --fix src tests
	uv run ruff format src tests

check: lint test ## What CI runs

up: ## Start MLflow, API, Prometheus, Grafana (127.0.0.1 only)
	docker compose up -d --build

down: ## Stop the stack (data volumes are kept)
	docker compose down

restart-api: ## Reload the API after training (it reads models/ at start-up)
	docker restart mlops-project-api-1

traffic: ## Send 2,000 held-out trips to the API (baseline)
	uv run python -m src.send_requests --n 2000

traffic-shifted: ## Send 1,000 deliberately shifted trips (distance x2.5, 3 pickup zones)
	uv run python -m src.send_requests --n 1000 --shifted

drift: ## Run Evidently on the last requests and update the Prometheus gauges
	curl -s -X POST http://127.0.0.1:8097/monitoring/drift

report: ## HTML drift report for the last 1,000 requests
	uv run python -m src.generate_report --name shifted_report --last 1000
