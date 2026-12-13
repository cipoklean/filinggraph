.PHONY: up down dataset ingest eval eval-full serve test

VENV := .venv/bin
PYTHON := $(VENV)/python
READYZ := http://127.0.0.1:19090/readyz

up:
	@if curl -fsS $(READYZ) >/dev/null 2>&1; then \
		echo "HydraDB already healthy on :19090"; \
	else \
		mkdir -p .hydradb/store && chmod 777 .hydradb/store; \
		[ -f .hydradb/auth-token ] || printf 'filinggraph-local-dev-token-32bytes' > .hydradb/auth-token; \
		chmod 644 .hydradb/auth-token; \
		docker compose -f deploy/docker-compose.yml up -d; \
		echo "waiting for HydraDB..."; \
		until curl -fsS $(READYZ) >/dev/null 2>&1; do sleep 2; done; \
		echo "HydraDB ready"; \
	fi

down:
	docker compose -f deploy/docker-compose.yml down

dataset:
	$(PYTHON) -m filinggraph.corpus

ingest:
	$(PYTHON) -m filinggraph.ingest --concurrency 3

eval: dataset
	$(PYTHON) -m filinggraph.eval_harness --arms vector_rag,hybrid_rag,filinggraph \
		--n-per-topology 20 --seed 42 --concurrency 3 --out results/eval_results.json
	$(PYTHON) -m filinggraph.report --in results/eval_results.json \
		--md results/eval_report.md --chart results/benchmark_chart.png

eval-full: dataset
	$(PYTHON) -m filinggraph.eval_harness --arms vector_rag,hybrid_rag,filinggraph \
		--n-per-topology 0 --seed 42 --concurrency 3 --out results/eval_results_full.json
	$(PYTHON) -m filinggraph.report --in results/eval_results_full.json \
		--md results/eval_report_full.md --chart results/benchmark_chart_full.png

serve:
	$(VENV)/uvicorn filinggraph.api:app --host 127.0.0.1 --port 8050

test:
	$(VENV)/pytest -q
