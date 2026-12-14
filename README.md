# FilingGraph

**Multi-hop SEC 10-K diligence on HydraDB + SelfGraph**

> Dense vector RAG finds one plausible passage and drops the second hop — failing 95% of cross-company and 90% of cross-year SEC 10-K questions on the official FinMultiHopQA test split. FilingGraph turns raw SEC 10-K filings (FY2022–FY2024) into a versioned HydraDB knowledge graph via SelfGraph, answering every question with its traversed HydraDB paths, changed-target temporal diffs, clickable filing page citations, and a matched non-graph ablation proving what the graph itself contributes.

- **Live Demo:** https://filinggraph.vercel.app/ (live HydraDB v0.5.0 + SelfGraph backend, `as_of` point-in-time queries, temporal timeline diffs, and 4-arm benchmark explorer)
- **Track:** Prove It — the HydraDB Hackathon (Finance: SEC 10-K filing analysis, company and risk links)
- **4-Arm Official Benchmark (`make eval`, N=60 stratified, seed=42):** **48.3% strict accuracy / 43.3% all-hops recall** vs **16.7% / 11.7% Fair Vector RAG** (**+31.7 pts**, 95% CI `[+20.0%, +45.0%]`, 28 soft wins / 2 losses) and **26.7% / 16.7% Hybrid BM25+Dense RAG** (**+21.7 pts**, 95% CI `[+10.0%, +35.0%]`, 20 soft wins / 3 losses) on the same 410 SEC 10-K excerpts, same QA LLM (`DeepSeek-V4.1-Flash`), and independent cross-family judge (`z-ai/glm-5.3`).
- **Matched Non-Graph Control (`graph_mode="none"`):** Isolating HydraDB + SelfGraph on top of identical dense+BM25+company/year metadata+quotas yields a **+6.7 pt all-hops recall gain on N=60** (`43.3% vs 36.7%`, winning every topology) and a **statistically significant +3.2 pt all-hops recall gain across all 371 official Real Estate test questions** (`155/371 = 41.8%` vs `143/371 = 38.5%`, 23 wins / 11 losses, 95% CI `[+0.3%, +6.5%]`; **+9.5 pts** on `intra_doc` footnotes).
- **Docs & OSS:** [Benchmark Report](results/eval_report.md) · [Go-to-Market Memo](docs/GTM.md) · [X Article](docs/X_ARTICLE.md) · [SelfGraph Issue #1407](https://github.com/hydra-db/selfgraph/issues/1407) · [SelfGraph PR #1453](https://github.com/hydra-db/selfgraph/pull/1453)

---

## Why This Matters

Public multi-hop financial QA benchmarks expose two structural blind spots in flat vector RAG over annual filings — plus a third blind spot that even metadata-filtered hybrid retrieval cannot solve:

1. **Cross-year temporal drift:** An issuer's 2022, 2023, and 2024 10-Ks reuse boilerplate phrasing while amending credit-facility maturities, borrowing capacities, and intangible balances. Dense embeddings score **10.0% strict accuracy** and **0.0% all-hops recall** on FinMultiHopQA's `cross_year` split (`n=20`), whereas FilingGraph scores **50.0% strict accuracy** (**+40.0 pts**, 5x) and **50.0% all-hops recall** ([results/eval_report.md](results/eval_report.md)).
2. **Cross-company peer cascades:** Comparing two issuers (e.g., AMT's Series 2015-2 Notes collateral vs SPG's equity-interest disposal strategy, or peer REIT 90% distribution rules) floods top-k with whichever ticker dominates the query vector — scoring **5.0% strict accuracy** and **0.0% all-hops recall** under dense vector RAG vs **45.0% strict accuracy** (**+40.0 pts**, 9x) and **25.0% all-hops recall** under FilingGraph ([results/eval_report.md](results/eval_report.md)).
3. **Footnote & versioned-term linkage beyond metadata filters:** Even when a non-graph retriever is given identical company/year regex detection, focused sub-queries, and balanced quotas (`matched_nograph`), flat chunks still miss entity-linked footnotes (`33.6%` vs `43.1%` intra-doc all-hops recall across all 371 questions) and cannot answer which 2022 credit-facility maturity a 2023 filing superseded or return an `as_of` point-in-time snapshot.

![FilingGraph Benchmark Comparison](results/benchmark_chart.png)

---

## How It Works

```text
  SEC 10-K Raw Text (410 chunks, FY2022 -> FY2023 -> FY2024, zero gold graph labels)
                                      |
                                      v
              +-----------------------------------------------+
              |  SelfGraph insert.text (chronological order)  |
              |  10-type financial ontology + event_time=FY   |
              |  contradiction="supersede" on temporal edges  |
              +-----------------------------------------------+
                                      |
                                      v
              +-----------------------------------------------+
              |  HydraDB v0.5.0 (pinned digest, Bolt :17687)  |
              |  3,685 canonical entities | 4,463 relations   |
              |  8,295 Evidence -> SourceVersion -> 410 chunks|
              +-----------------------------------------------+
                                      |
         +----------------------------+----------------------------+
         |                                                         |
         v                                                         v
  Query-Time Graph Retrieval                              Temporal & Diff API
  1. Matched base: dense + BM25 + focused company/year    - as_of="2022-12-31" snapshot
     sub-queries (identical to matched_nograph control)   - store.match_edges(current_only=False)
  2. 2-hop HydraDB Evidence co-entity bridge (rare          grouped by (from_entity, relation_type)
     entities df <= 18 -> cross-year / footnote twins)      surfaces changed-target supersessions
  3. Live graph.neighbors(depth=1) + graph.find_path        (e.g. MATURES_ON 2025 -> 2026)
     shortest bridges between resolved anchors            - /api/query pre-generation abstention
  4. Strict <=30,000-char context packer (SEC excerpts      when graph/evidence is unanswerable
     first, grounded HydraDB paths footer second)
                                      |
                                      v
              +-----------------------------------------------+
              |  Shared QA LLM (DeepSeek-V4.1-Flash)          |
              |  Input: 6 numbered SEC 10-K excerpts [1..6]   |
              |         + chunk-grounded HYDRADB GRAPH PATHS  |
              +-----------------------------------------------+
                                      |
                                      v
        Diligence Dossier UI (:8050) + Reproducible `make eval` Harness
        Answer + walked HydraDB paths + superseded FY diffs + clickable page citations
```

---

## Architecture & Capability Mapping

| Module | Stack Component | What It Powers |
|---|---|---|
| `src/filinggraph/corpus.py` | HuggingFace `domyn/FinMultiHopQA` | Validates committed zero-leakage JSONL (`410` chunks, `371` official Real Estate test questions) without requiring raw parquet on clean clones; supports explicit `make dataset-download` rebuild from HuggingFace |
| `src/filinggraph/schema.py` | `selfgraph.Schema` | 10-entity financial ontology (`Company`, `Subsidiary`, `FinancialInstrument`, `FinancialMetric`, `RiskFactor`, `Regulation`, `Geography`, `Segment`, `Transaction`, `TermValue`) + 19 typed relations including `max_count=1` temporal edges (`MATURES_ON`, `HAS_CAPACITY`, `HAS_REDEMPTION_TERM`, `RENAMED_TO`) |
| `src/filinggraph/ingest.py` | `SelfGraph` + `HydraDBStore` | Chronological FY2022 → FY2023 → FY2024 resumable ingestion with `event_time`, `contradiction="supersede"`, deterministic extraction sanitizer, and explicit `cost_scope` (`full_corpus` vs `resume_run_only`) |
| `src/filinggraph/graph_store.py` | `HydraDBStore` + `SelfGraph` | Explicit `graph_mode` ablation switch (`none`, `evidence_only`, `traversal_only`, `full`), 2-hop HydraDB `Evidence` co-entity bridges, live `neighbors` + `find_path`, `(from_entity, relation_type)` changed-target temporal history, `as_of` filtering, strict error surfacing (`degraded` / `graph_errors`) |
| `src/filinggraph/vector_rag.py` | `sentence-transformers/all-MiniLM-L6-v2` | Fair dense Vector RAG (`FairVectorRAGIndex`), Hybrid BM25+Dense RAG (`HybridBM25RAGIndex`), and `pack_context_strict()` guaranteeing `len(context) <= max_context_chars` across every arm |
| `src/filinggraph/llm.py` | OpenAI-compatible async client | Shared QA model (`DeepSeek-V4.1-Flash`) and independent cross-family judge (`z-ai/glm-5.3`) with total wall-clock latency (including retries), `attempts`, and explicit `cost_source` (`provider` vs `fallback`) |
| `src/filinggraph/eval_harness.py` | Paired benchmark + ablation runner | Runs 4-arm N=60 paired QA eval (`vector_rag`, `hybrid_rag`, `matched_nograph`, `filinggraph`) + full 371-question deterministic retrieval ablation (`--ablation-371`) with 1,000-draw paired bootstrap 95% CIs |
| `src/filinggraph/report.py` | `matplotlib` + Markdown | Generates `results/eval_report.md` and `results/benchmark_chart.png` directly from `results/eval_results.json` and `results/retrieval_ablation_371.json` |
| `src/filinggraph/api.py` + `web/` | FastAPI + vanilla HTML/CSS/JS | Diligence Dossier workbench, fiscal-year `as_of` selector, pre-generation abstention when evidence is missing, changed-target temporal timeline (`/api/timeline`), raw page viewer (`/api/chunk/{uid}`), and live 4-arm Prove It benchmark tab (`/api/benchmark`) |

---

## Try It in 5 Minutes (Judge Walkthrough)

**Instant hosted demo (no setup):** Open **https://filinggraph.vercel.app/** (Vercel frontend proxying to the live HydraDB v0.5.0 + SelfGraph backend). To run and reproduce everything locally:

1. **Create the virtualenv and install:**
   ```bash
   uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
   ```
2. **Start HydraDB v0.5.0 (pinned by image digest):**
   ```bash
   make up
   ```
   Creates `deploy/hydradb_data` and a local auth token if unset, boots `ghcr.io/hydra-db/hydradb@sha256:6ed164cf...` via `deploy/docker-compose.yml`, and waits for `http://127.0.0.1:19090/readyz`.
3. **Configure LLM credentials (env-var driven, never committed):**
   Copy `.env.example` to `.env` and set `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (shared QA/extraction LLM) and `JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL` (independent judge).
4. **Validate the committed dataset (or rebuild from HuggingFace) and ingest all 410 SEC 10-K excerpts chronologically:**
   ```bash
   make dataset          # validates committed data/corpus.jsonl & data/questions.jsonl
   # make dataset-download  # optional: download fresh FinMultiHopQA parquet from HuggingFace
   make ingest
   ```
5. **Reproduce every reported benchmark number (`eval_results.json`, `retrieval_ablation_371.json`, `eval_report.md`, `benchmark_chart.png`):**
   ```bash
   make eval
   ```
6. **Launch the Diligence Dossier web app:**
   ```bash
   make serve
   ```
   Open `http://127.0.0.1:8050`:
   - Pick an official FinMultiHopQA test question (or enter your own) in **Dossier** to inspect the answer, walked HydraDB `connecting_paths`, per-edge page citations, and muted superseded fiscal-year terms.
   - Switch the `as_of` year selector (`All years` / `2022-12-31` / `2023-12-31` / `2024-12-31`) to query point-in-time graph state.
   - Open **Benchmark** to inspect all 4 arms and verbatim paired questions where Vector RAG drops a hop and FilingGraph resolves both filings.

---

## Safety, Privacy & Guardrails

1. **Zero benchmark leakage:** Ingestion reads strictly raw `(source_file, page_id, chunk_id, chunk_text)` records; dataset `hops`, `nodes`, `gold_chunk_uids`, and gold answers live exclusively in `data/questions.jsonl` and are touched only after answering during scoring.
2. **Matched-control transparency (`F02`):** We explicitly include `matched_nograph` (`graph_mode="none"`) alongside `vector_rag` and `hybrid_rag` so judges can see the exact split between non-graph metadata/quota engineering and genuine HydraDB + SelfGraph graph lift.
3. **Strict context budget & error visibility:** `pack_context_strict()` enforces `len(context) <= 30,000` characters across all 4 arms (`max_context_chars_observed = 30,000` verified in `results/eval_results.json`). Graph errors are surfaced via `degraded` / `graph_errors` (and fail fast under `strict_graph_errors=True` in `make eval` — `0/60` degraded).
4. **Pre-generation abstention:** `/api/query` refuses to fabricate an answer (zero QA LLM call, `abstained: true`) when no grounded SEC 10-K excerpts are retrieved or the graph answerability check returns `unanswerable`.
5. **Independent judge & transparent cost accounting:** Every QA answer across all 4 arms uses `DeepSeek-V4.1-Flash` (`60/60` provider-reported USD costs per arm) and is graded by `z-ai/glm-5.3` (`0/240` unscored; judge costs tracked separately).
6. **Deployment & data licensing boundaries:** The hackathon demo uses local Docker HydraDB + cloud OpenAI-compatible endpoints; enterprise VPC deployment swaps `LLM_BASE_URL` to self-hosted `vLLM`/private endpoints with zero external filing egress (see [docs/GTM.md](docs/GTM.md)). `domyn/FinMultiHopQA` is licensed **CC-BY-NC-4.0** (non-commercial evaluation benchmark only); commercial deployments ingest public-domain SEC EDGAR filings or customer-owned credit agreements.
7. **Not investment advice:** FilingGraph surfaces sourced SEC 10-K excerpts and graph provenance for diligence verification; it does not emit buy/sell recommendations.

---

## Engineering Highlights (Verified)

### 4-Arm Benchmark Results (`make eval`, N=60 stratified official test split, seed=42)

| Arm | N | Correct | Partial | Wrong | Strict Acc | 95% CI | Mean Score | All-Hops Recall | Hop Recall | Mean Cost / Q | p50 (s) | p95 (s) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `vector_rag` | 60 | 10 | 36 | 14 | 16.7% | `[8.3%, 26.7%]` | 46.7% | 11.7% | 34.4% | $0.00132 | 9.85 | 36.68 |
| `hybrid_rag` | 60 | 16 | 37 | 7 | 26.7% | `[16.7%, 38.3%]` | 57.5% | 16.7% | 46.1% | $0.00153 | 13.29 | 36.91 |
| `matched_nograph` (control) | 60 | 32 | 23 | 5 | 53.3% | `[41.7%, 66.7%]` | 72.5% | 36.7% | 67.5% | $0.00132 | 14.24 | 39.25 |
| **`filinggraph` (HydraDB)** | **60** | **29** | **28** | **3** | **48.3%** | **`[36.7%, 60.0%]`** | **71.7%** | **43.3%** | **69.7%** | **$0.00119** | **15.49** | **37.51** |

### Breakdown by Topology & Hop Count (N=60)

| Slice | `vector_rag` Strict (All-Hops) | `hybrid_rag` Strict (All-Hops) | `matched_nograph` Strict (All-Hops) | `filinggraph` Strict (All-Hops) |
|---|---:|---:|---:|---:|
| `cross_company` (`n=20`) | 5.0% (0.0%) | 25.0% (5.0%) | 50.0% (20.0%) | **45.0% (25.0%)** |
| `cross_year` (`n=20`) | 10.0% (0.0%) | 10.0% (5.0%) | 45.0% (45.0%) | **50.0% (50.0%)** |
| `intra_doc` (`n=20`) | 35.0% (35.0%) | 45.0% (40.0%) | 65.0% (45.0%) | **50.0% (55.0%)** |
| `2_hop` (`n=30`) | 20.0% (20.0%) | 36.7% (23.3%) | 60.0% (43.3%) | **56.7% (53.3%)** |
| `3_hop` (`n=30`) | 13.3% (3.3%) | 16.7% (10.0%) | 46.7% (30.0%) | **40.0% (33.3%)** |

### Full 371-Question Deterministic Retrieval Ablation (All Official Real Estate Test Questions)

Holding dense embeddings, BM25, company/year metadata, focused sub-queries, and balanced quotas 100% identical between `matched_nograph` and `filinggraph_evidence` (zero LLM variance):

| Arm | N | All-Hops Recall | 95% CI | Hop Recall | Cross-Company | Cross-Year | Intra-Doc | Max Ctx Chars |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `vector_rag` | 371 | 55/371 (14.8%) | `[11.3%, 18.6%]` | 35.1% | 2.1% | 15.6% | 18.2% | 30,000 |
| `hybrid_rag` | 371 | 74/371 (20.0%) | `[15.6%, 24.3%]` | 46.2% | 6.2% | 21.0% | 23.4% | 30,000 |
| `matched_nograph` | 371 | 143/371 (38.5%) | `[33.7%, 43.1%]` | 67.8% | 25.0% | 45.7% | 33.6% | 30,000 |
| **`filinggraph_evidence`** | **371** | **155/371 (41.8%)** | **`[36.7%, 46.6%]`** | **68.4%** | **25.0%** | **45.2%** | **43.1%** | **30,000** |

### Paired Significance & Graph Telemetry

- **Paired `filinggraph` vs `vector_rag` (N=60):** **20 strict wins / 1 loss** (`28W / 2L / 30T` soft) · strict acc diff **+31.7%** (95% CI `[+20.0%, +45.0%]`) · mean score diff **+25.0%** (95% CI `[+17.5%, +33.3%]`).
- **Paired `filinggraph` vs `hybrid_rag` (N=60):** **15 strict wins / 2 losses** (`20W / 3L / 37T` soft) · strict acc diff **+21.7%** (95% CI `[+10.0%, +35.0%]`) · mean score diff **+14.2%** (95% CI `[+6.7%, +21.7%]`).
- **Paired `filinggraph` vs `matched_nograph` (honest attribution):**
  - **Deterministic retrieval (N=371):** `filinggraph_evidence` beats `matched_nograph` **23 wins / 11 losses / 337 ties**, **+3.2% all-hops recall** (95% CI `[+0.3%, +6.5%]`, excluding zero), led by **+9.5 pts on `intra_doc` footnotes** (`43.1% vs 33.6%`). On N=60, `filinggraph` beats `matched_nograph` on all-hops recall across all three topologies (`43.3% vs 36.7%`).
  - **End-to-end LLM QA (N=60):** `filinggraph` beats `matched_nograph` on `cross_year` strict accuracy (`50.0% vs 45.0%`, score `70.0% vs 65.0%`) and has fewer wrong answers (`3/60` vs `5/60`), while overall N=60 QA is statistically tied (`5W / 6L / 49T` soft, score diff `-0.8%`, 95% CI `[-6.7%, +4.2%]`). Metadata-aware query decomposition accounts for the bulk of the headline QA jump over vanilla Vector RAG; HydraDB + SelfGraph provides the statistically significant retrieval lift on top plus graph-native multi-hop paths, temporal supersession diffs, and `as_of` snapshots that flat vector/BM25 indices structurally cannot produce.
- **HydraDB graph state (`filinggraph_re_v1`):** **410/410** SEC 10-K sources ingested (`0` failed), **3,685** entities, **4,463** typed relations, **8,295** Evidence mappings, and **205** changed-target temporal supersession chains (`MATURES_ON`, `HAS_CAPACITY`, `HAS_REDEMPTION_TERM`, `MODIFIES`). Recorded ingest cost in `results/ingest_summary.json` is **$0.3936** for the 275-chunk resume pass (`cost_scope: "resume_run_only"`, 135 prior chunks skipped; `~$0.59` extrapolated for a fresh 410-chunk ingest).
- **Live graph work during the 60-Q eval:** **229** multi-hop shortest connecting paths walked via `graph.find_path` across **57/60** questions, **157** superseded temporal edges surfaced, **3.78s mean / 3.18s p50** HydraDB retrieval latency, **0/60** degraded runs.
- **Upstream SelfGraph OSS contribution ([hydra-db/selfgraph#1407](https://github.com/hydra-db/selfgraph/issues/1407)):** Discovered and profiled an unbounded hub edge scan in `SelfGraph._traverse()` on HydraDB 0.5.0 (2,832 rows across 7 queries reduced to 25 rows in 1 query — **113x fewer rows, 4.0x faster**, with a hub-preserving design for `bfs`/`dfs`/`ppr`).
- **Offline tests & UI gate:** `pytest -q` passes **21/21** offline tests; frontend passes `design-taste-frontend` `consistency.mjs` + `gate.mjs` across 1440 / 1024 / 768 / 390 viewports.

---

## Repository Structure

```text
filinggraph/
├── Makefile                    # up, down, dataset, dataset-download, ingest, eval, eval-ablation, eval-full, serve, test
├── pyproject.toml              # Package metadata & dependencies
├── .env.example                # Env-var template for QA LLM, Judge LLM, HydraDB
├── deploy/
│   └── docker-compose.yml      # Local HydraDB v0.5.0 node (pinned digest, Bolt :17687, Readyz :19090)
├── data/
│   ├── corpus.jsonl            # 410 unique raw SEC 10-K excerpts (zero graph leakage)
│   └── questions.jsonl         # 371 official FinMultiHopQA Real Estate test questions
├── docs/
│   ├── GTM.md                  # Buyer wedge, competitive matrix, proposed pricing/ROI, VPC & licensing boundary
│   ├── SELFGRAPH_OSS_ISSUE.md  # Upstream HydraDB perf issue (hydra-db/selfgraph#1407)
│   └── X_ARTICLE.md            # Technical benchmark & matched-ablation write-up
├── results/
│   ├── eval_results.json       # Full raw 4-arm paired eval output (240 runs)
│   ├── retrieval_ablation_371.json # Full 371-question deterministic retrieval ablation
│   ├── eval_report.md          # Generated Markdown benchmark report
│   ├── benchmark_chart.png     # Generated 4-arm topology comparison chart
│   └── ingest_summary.json     # Verified HydraDB ingestion telemetry (with explicit cost_scope)
├── src/filinggraph/
│   ├── api.py                  # FastAPI server (/api/health, /presets, /query, /timeline, /chunk, /benchmark)
│   ├── config.py               # Environment-driven settings loader
│   ├── corpus.py               # FinMultiHopQA validator, downloader & deterministic stratified sampler
│   ├── eval_harness.py         # 4-arm paired eval harness + 371-Q deterministic retrieval ablation
│   ├── graph_store.py          # SelfGraph + HydraDB ingestion, graph_mode ablation & temporal retriever
│   ├── ingest.py               # Chronological FY22->FY24 resumable CLI ingester
│   ├── llm.py                  # OpenAI-compatible async QA + judge client with wall-time & cost_source
│   ├── report.py               # Report & chart generator
│   ├── schema.py               # 10-type financial ontology & temporal relation rules
│   └── vector_rag.py           # Fair Vector RAG, Hybrid BM25+Dense RAG & pack_context_strict()
├── tests/
│   └── test_filinggraph.py     # 21 offline unit, ablation, temporal, abstention & API tests
└── web/
    ├── index.html              # Diligence Dossier & 4-arm Prove It benchmark UI
    ├── app.js                  # Live API client, connecting_paths, as_of switcher, timeline & citation drawer
    ├── assets/                 # Scoped design system assets (unused scaffolding removed)
    └── share.jpg               # Hero preview image
```

---

## Local Development & Verification

```bash
# 1. Create virtualenv and install package + dev tools
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Run offline unit, invariant, ablation, temporal & abstention tests (no API keys or HydraDB required)
make test

# 3. Boot HydraDB v0.5.0, validate dataset, ingest 410 SEC 10-K chunks, run 4-arm eval + 371-Q ablation
make up
make dataset
make ingest
make eval

# 4. Run zero-LLM 371-Q retrieval ablation standalone (fast)
make eval-ablation

# 5. Serve the Diligence Dossier & Prove It UI on http://127.0.0.1:8050
make serve
```

---

## Attribution & License

- Built on [HydraDB](https://github.com/hydra-db/hydradb) and [SelfGraph](https://github.com/hydra-db/selfgraph).
- Evaluated on the official test split of [domyn/FinMultiHopQA](https://huggingface.co/datasets/domyn/FinMultiHopQA) (SEC Form 10-K filings, FY2022–FY2024; dataset licensed **CC-BY-NC-4.0** for non-commercial benchmark evaluation only).
- FilingGraph source code is released under the Apache-2.0 License.
