.PHONY: up down dataset dataset-download ingest eval eval-ablation eval-full serve test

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
		echo "waiting for HydraDB (timeout 60s)..."; \
		ok=0; \
		for i in $$(seq 1 30); do \
			if curl -fsS $(READYZ) >/dev/null 2>&1; then ok=1; break; fi; \
			sleep 2; \
		done; \
		if [ "$$ok" -ne 1 ]; then echo "ERROR: HydraDB did not become ready on $(READYZ) within 60s" >&2; exit 1; fi; \
		echo "HydraDB ready"; \
	fi

down:
	docker compose -f deploy/docker-compose.yml down

dataset:
	$(PYTHON) -m filinggraph.corpus

dataset-download:
	$(PYTHON) -m filinggraph.corpus --download --rebuild

ingest: dataset
	$(PYTHON) -m filinggraph.ingest --concurrency 3

eval-ablation: dataset
	$(PYTHON) -m filinggraph.eval_harness --ablation-371 --out results/retrieval_ablation_371.json

eval: dataset
	$(PYTHON) -m filinggraph.eval_harness --arms vector_rag,hybrid_rag,matched_nograph,filinggraph \
		--n-per-topology 20 --seed 42 --concurrency 3 --out results/eval_results.json
	$(PYTHON) -m filinggraph.eval_harness --ablation-371 --out results/retrieval_ablation_371.json
	$(PYTHON) -m filinggraph.report --in results/eval_results.json \
		--ablation results/retrieval_ablation_371.json \
		--md results/eval_report.md --chart results/benchmark_chart.png

eval-full: dataset
	$(PYTHON) -m filinggraph.eval_harness --arms vector_rag,hybrid_rag,matched_nograph,filinggraph \
		--n-per-topology 0 --seed 42 --concurrency 3 --out results/eval_results_full.json
	$(PYTHON) -m filinggraph.report --in results/eval_results_full.json \
		--md results/eval_report_full.md --chart results/benchmark_chart_full.png

serve:
	$(VENV)/uvicorn filinggraph.api:app --host 127.0.0.1 --port 8050

test:
	$(VENV)/pytest -q
