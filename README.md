# FilingGraph

**Multi-hop SEC 10-K diligence on HydraDB + SelfGraph**

> Dense vector RAG finds one plausible passage and drops the second hop, failing 95% of cross-company and 90% of cross-year SEC 10-K questions on the official FinMultiHopQA test split. FilingGraph turns raw SEC 10-K excerpts (FY2022-FY2024) into a versioned HydraDB knowledge graph via SelfGraph, answering questions with separated model-supplied graph evidence, walked HydraDB paths, issuer-isolated `as_of` temporal timelines, full filing chunk inspection, and a matched non-graph control isolating what the graph itself contributes.

- **Live Demo:** https://filinggraph.vercel.app/ (live HydraDB v0.5.0 + SelfGraph backend, `as_of` point-in-time queries, issuer-isolated AMT/SPG temporal timelines, Vector RAG comparison toggle, full chunk modal, and 4-arm benchmark explorer)
- **Track:** Prove It - the HydraDB Hackathon (Finance: SEC 10-K filing analysis, company and risk links)
- **4-Arm Official Benchmark (`make eval`, N=60 stratified, seed=42):** **48.3% strict accuracy / 43.3% all-hops recall** vs **16.7% / 11.7% Fair Vector RAG** (**+31.7 pts** strict, 95% CI `[+20.0%, +45.0%]`, 28 soft wins / 2 losses) and **26.7% / 16.7% Hybrid BM25+Dense RAG** (**+21.7 pts** strict, 95% CI `[+10.0%, +35.0%]`, 20 soft wins / 3 losses) on the same 410 SEC 10-K excerpts, same QA LLM (`DeepSeek-V4.1-Flash`), and independent cross-family judge (`z-ai/glm-5.3`).
- **Matched Non-Graph Control (`graph_mode="none"`):** Holding dense embeddings, BM25, company/year metadata, focused sub-queries, and quotas identical, N=60 end-to-end QA is statistically tied (`48.3% vs 53.3%` strict, `-5.0 pts`, 95% CI `[-15.0%, +3.3%]`; `3 vs 5` wrong answers; `43.3% vs 36.7%` all-hops recall). Across all **371** official Real Estate test questions (zero LLM variance), turning only HydraDB `Evidence` co-entity bridges ON lifts all-hops recall from **143/371 (38.5%)** to **155/371 (41.8%)** (**23 wins / 11 losses**, **+3.2 pts**, 2,000-draw bootstrap 95% CI `[+0.3%, +6.5%]`, exact two-sided McNemar `p = 0.0576`), driven by **+9.5 pts on `intra_doc` footnotes** (`59/137 = 43.1%` vs `46/137 = 33.6%`).
- **Docs & OSS:** [Benchmark Report](results/eval_report.md) · [Go-to-Market Memo](docs/GTM.md) · [Upstream OSS Contributions](docs/SELFGRAPH_OSS_ISSUE.md) · [Merged SelfGraph PR #1453](https://github.com/hydra-db/selfgraph/pull/1453)

---

## Why This Matters

Public multi-hop financial QA benchmarks expose two structural blind spots in flat vector RAG over annual filings, plus a third blind spot that even metadata-filtered hybrid retrieval cannot solve:

1. **Cross-year temporal drift:** An issuer's 2022, 2023, and 2024 10-Ks reuse boilerplate phrasing while amending credit-facility maturities, borrowing capacities, and intangible balances. Dense embeddings score **10.0% strict accuracy** and **0.0% all-hops recall** on FinMultiHopQA's `cross_year` split (`n=20`), whereas FilingGraph scores **50.0% strict accuracy** (**+40.0 pts**, 5x) and **50.0% all-hops recall** ([results/eval_report.md](results/eval_report.md)).
2. **Cross-company peer cascades:** Comparing two issuers (e.g., AMT's Series 2015-2 Notes collateral vs SPG's equity-interest disposal strategy) floods top-k with whichever ticker dominates the query vector, scoring **5.0% strict accuracy** and **0.0% all-hops recall** under dense vector RAG vs **45.0% strict accuracy** (**+40.0 pts**, 9x) and **25.0% all-hops recall** under FilingGraph ([results/eval_report.md](results/eval_report.md)).
3. **Footnote & versioned-term linkage beyond metadata filters:** Even when a non-graph retriever receives identical company/year regex detection, focused sub-queries, and balanced quotas (`matched_nograph`), flat chunks still miss entity-linked intra-document footnotes (`33.6%` vs `43.1%` across all 371 questions) and cannot answer which FY2022 credit-facility maturity a June 2023 amendment superseded or return an issuer-isolated `as_of` point-in-time snapshot.

![FilingGraph Benchmark Comparison](results/benchmark_chart.png)

---

## How It Works

```text
  SEC 10-K Raw Text (410 excerpts across 13 FY2022-FY2024 filings, zero gold graph labels)
                                      |
                                      v
              +-----------------------------------------------+
              |  SelfGraph insert.text (chronological order)  |
              |  10-type financial ontology + event_time=FY   |
              |  issuer-qualified instruments + supersede     |
              +-----------------------------------------------+
                                      |
                                      v
              +-----------------------------------------------+
              |  HydraDB v0.5.0 (pinned digest, Bolt :17687)  |
              |  3,694 canonical entities | 4,459 relations   |
              |  8,254 Evidence targets (15,879 mappings)     |
              +-----------------------------------------------+
                                      |
         +----------------------------+----------------------------+
         |                                                         |
         v                                                         v
  Query-Time Graph Retrieval                              Temporal & Diff API
  1. Matched base: dense + BM25 + focused company/year    - as_of="2022-12-31" / "2023-12-31"
     sub-queries (identical to matched_nograph control)     half-open [event_time, invalidated_at)
  2. 2-hop HydraDB Evidence co-entity bridge (rare        - store.match_edges(current_only=False)
     entities df <= 12 -> cross-year / footnote twins)      grouped by (from_entity, relation_type)
  3. Live graph.neighbors(depth=1) + graph.find_path        with strict issuer & cutoff provenance
     shortest bridges between resolved anchors            - /api/query pre-generation abstention
  4. Strict <=30,000-char context packer (SEC excerpts      + structured HTTP 503 with live graph
     first, grounded [G1..Gn] graph edges second)           paths if an upstream LLM errors
                                      |
                                      v
              +-----------------------------------------------+
              |  Shared QA LLM (DeepSeek-V4.1-Flash)          |
              |  Separated supplied edges vs walked paths,    |
              |  clickable full-chunk citations & FY diffs    |
              +-----------------------------------------------+
```

---

## Architecture & Capability Mapping

| Module | Role | What It Powers |
|---|---|---|
| `src/filinggraph/corpus.py` | Dataset validator & deterministic sampler | Validates committed `data/corpus.jsonl` (410 unique raw SEC 10-K excerpts, zero gold leakage) and `data/questions.jsonl` (371 official Real Estate test questions) |
| `src/filinggraph/schema.py` | 10-type financial ontology | `Company`, `Subsidiary`, `FinancialInstrument`, `FinancialMetric`, `TermValue`, `RiskFactor`, `Regulation`, `Segment`, `Geography`, `Transaction` + `contradiction="supersede"` temporal relation rules |
| `src/filinggraph/ingest.py` | Chronological fail-closed CLI ingester | Streams FY2022 -> FY2023 -> FY2024 chunks into SelfGraph + HydraDB, exits non-zero on failed chunks (unless `--allow-partial`), and saves `results/ingest_summary.json` |
| `scripts/repair_temporal_provenance.py` | Deterministic facility provenance repair | Splits issuer-collided bank credit facilities into issuer-qualified nodes (`AMT` / `SPG`) with verified verbatim 10-K maturity/capacity chains and records exact live graph counts |
| `src/filinggraph/graph_store.py` | HydraDB + SelfGraph ingestion & retriever | `qualify_issuer_instruments()`, thread-safe atomic-swap catalog refresh, explicit `graph_mode` (`none` / `evidence_only` / `traversal_only` / `full`), `df <= 12` 2-hop Evidence bridges, `neighbors` + `find_path`, cutoff-valid `get_temporal_history()`, and edge provenance flags (`in_retrieved_sources`, `supplied_to_model`) |
| `src/filinggraph/vector_rag.py` | Fair baselines & strict context packer | Dense cosine Vector RAG, Hybrid BM25+Dense RAG, `pack_context_strict()` (`<= 30,000` chars), and `complete_chunk_uids()` for truncation sensitivity |
| `src/filinggraph/llm.py` | Async OpenAI-compatible QA & judge client | Fail-fast on non-retryable HTTP 4xx, automatic fallback model support, empty-content guard, full wall-clock latency, and provider vs fallback USD cost tracking |
| `src/filinggraph/eval_harness.py` | Paired benchmark & 371-Q ablation runner | Runs 4-arm N=60 paired QA eval + 4-arm 371-question deterministic retrieval ablation (`--ablation-371`) saving per-question records, 2,000-draw paired bootstrap 95% CIs, exact two-sided McNemar p-values, and complete-block sensitivity |
| `src/filinggraph/report.py` | Single-round Markdown & chart generator | Recomputes exact unrounded means/percentiles/ratios directly from raw run records (rounding once at display time) into `results/eval_report.md` and `results/benchmark_chart.png` |
| `src/filinggraph/api.py` + `web/` | FastAPI + vanilla HTML/CSS/JS workbench | Diligence Dossier with separated model-supplied evidence vs walked paths, `as_of` selector, AMT/SPG entity timeline chips, Vector RAG comparison toggle, full chunk modal (`/api/chunk/{uid}`), pre-generation abstention, per-IP rate limiting + LRU cache, and structured HTTP 503 degraded responses |

---

## Try It in 5 Minutes (Judge Walkthrough)

**Instant hosted demo (no setup):** Open **https://filinggraph.vercel.app/** (Vercel frontend proxying to the live HydraDB v0.5.0 + SelfGraph VM backend).

To verify dataset, tests, and retrieval locally in under a minute (or reproduce full ingestion & eval):

1. **Create the virtualenv and install:**
   ```bash
   uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
   ```
2. **Verify dataset integrity and offline tests (~12 seconds, no Docker or API keys needed):**
   ```bash
   make dataset test
   ```
3. **Start HydraDB v0.5.0 (pinned by image digest):**
   ```bash
   make up
   ```
   Creates `.hydradb/store` and a local auth token if unset, boots `ghcr.io/hydra-db/hydradb@sha256:6edb164c...` via `deploy/docker-compose.yml`, and waits for `http://127.0.0.1:19090/readyz`.
4. **Configure LLM credentials (env-var driven, never committed):**
   Copy `.env.example` to `.env` and set `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (plus optional `LLM_FALLBACK_MODEL`) and `JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL`.
5. **Ingest all 410 SEC 10-K excerpts chronologically (takes ~1.5-2 hours end-to-end on cloud LLM APIs; `6,306.5s` recorded for the 275-chunk resume pass):**
   ```bash
   make ingest
   .venv/bin/python scripts/repair_temporal_provenance.py
   ```
6. **Reproduce the deterministic 371-Q ablation (~25 seconds, $0) or the full 4-arm paid QA eval:**
   ```bash
   make eval-ablation
   make eval
   ```
7. **Launch the Diligence Dossier web app:**
   ```bash
   make serve
   ```
   Open `http://127.0.0.1:8050`:
   - Pick any preset question (or enter your own) in **Dossier** to inspect the answer, **Model-supplied graph evidence** vs **Walked HydraDB connecting paths**, clickable full-chunk modals, and **Compare Vector RAG**.
   - Click **AMT timeline** / **SPG timeline** and switch the `as_of` selector (`All years` / `2022-12-31` / `2023-12-31` / `2024-12-31`) to inspect issuer-isolated point-in-time credit-facility maturities and capacities.

---

## Safety, Privacy & Guardrails

1. **Zero benchmark leakage & explicit corpus scope:** Ingestion reads strictly raw `(source_file, page_id, chunk_id, chunk_text)` records; dataset `hops`, `nodes`, `gold_chunk_uids`, and gold answers live exclusively in `data/questions.jsonl` and are touched only post-generation during scoring. **Scope disclosure:** the 410 chunks in `data/corpus.jsonl` are the union of FinMultiHopQA Real Estate evidence excerpts across 13 SEC 10-K filings (403 from AMT and SPG, 7 from other tickers), not full-document SEC EDGAR filing retrieval; 61 of 371 questions have fewer distinct gold chunk UIDs than nominal hops.
2. **Matched-control transparency:** We explicitly include `matched_nograph` (`graph_mode="none"`) alongside `vector_rag` and `hybrid_rag`, and publish exact paired W/L/T, 2,000-draw bootstrap CIs, exact two-sided McNemar p-values, and complete-block-only truncation sensitivity so judges can inspect both where metadata/quotas help and where HydraDB graph structure adds lift.
3. **Strict context budget & error visibility:** `pack_context_strict()` enforces `len(context) <= 30,000` characters across all 4 arms (`max_context_chars_observed = 30,000`). Graph errors surface via `degraded` / `graph_errors` (`0/60` degraded in `make eval`). If an upstream QA LLM fails during live serving, `/api/query` returns structured HTTP `503` preserving all retrieved HydraDB graph paths and SEC 10-K excerpts.
4. **Pre-generation abstention & issuer-isolated temporal provenance:** `/api/query` abstains with zero QA LLM call (`abstained: true`) when evidence is missing or unanswerable. `get_temporal_history()` enforces half-open `[event_time, invalidated_at)` cutoff validity, filters `source_uids` by filing year `<= as_of`, and isolates company timelines by issuer ticker provenance.
5. **Independent judge & transparent cost accounting:** All 4 arms in `results/eval_results.json` used `DeepSeek-V4.1-Flash` for QA (`60/60` provider-reported USD costs per arm) and `z-ai/glm-5.3` as an independent cross-family judge (`0/240` unscored; aggregate judge fallback cost `$0.1367` tracked separately). Live hosted queries run `deepseek/deepseek-v4.1-flash` via Twigpine with automatic `qwen/qwen3.8-flash` fallback.
6. **Deployment & data licensing boundaries:** Both offline `make eval` and the public hackathon demo operate on non-commercial `domyn/FinMultiHopQA` excerpts (**CC-BY-NC-4.0**). Commercial deployments require public-domain SEC EDGAR filings or customer-owned documents, and private-VPC deployment is a planned enterprise architecture (see [docs/GTM.md](docs/GTM.md)).
7. **Not investment advice:** FilingGraph surfaces sourced SEC 10-K excerpts and graph provenance for diligence verification; it does not emit buy/sell recommendations.

---

## Engineering Highlights (Verified)

### 4-Arm Benchmark Results (`make eval`, N=60 stratified official test split, seed=42)

All figures rounded once at display time directly from raw run records in [results/eval_results.json](results/eval_results.json) (see [results/eval_report.md](results/eval_report.md)):

| Arm | N | Correct | Partial | Wrong | Strict Acc | 95% CI | Mean Score | All-Hops Recall | Complete-Block Recall | Hop Recall | Mean Cost / Q | p50 / p95 (s) | Med Retrieval (s) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `vector_rag` | 60 | 10 | 36 | 14 | 16.7% | `[8.3%, 26.7%]` | 46.7% | 11.7% | 11.7% (7/60) | 34.4% | $0.00132 | 9.85 / 36.68 | 0.04 |
| `hybrid_rag` | 60 | 16 | 37 | 7 | 26.7% | `[16.7%, 38.3%]` | 57.5% | 16.7% | 16.7% (10/60) | 46.1% | $0.00153 | 13.29 / 36.91 | 0.05 |
| `matched_nograph` (control) | 60 | 32 | 23 | 5 | 53.3% | `[41.7%, 66.7%]` | 72.5% | 36.7% | 36.7% (22/60) | 67.5% | $0.00132 | 14.24 / 39.25 | 0.05 |
| **`filinggraph` (HydraDB)** | **60** | **29** | **28** | **3** | **48.3%** | **`[36.7%, 60.0%]`** | **71.7%** | **43.3%** | **40.0% (24/60)** | **69.7%** | **$0.00118** | **15.49 / 37.50** | **3.17** |

### Breakdown by Topology & Hop Count (N=60)

| Slice | `vector_rag` Strict (All-Hops) | `hybrid_rag` Strict (All-Hops) | `matched_nograph` Strict (All-Hops) | `filinggraph` Strict (All-Hops) |
|---|---:|---:|---:|---:|
| `cross_company` (`n=20`) | 5.0% (0.0%) | 25.0% (5.0%) | 50.0% (20.0%) | **45.0% (25.0%)** |
| `cross_year` (`n=20`) | 10.0% (0.0%) | 10.0% (5.0%) | 45.0% (45.0%) | **50.0% (50.0%)** |
| `intra_doc` (`n=20`) | 35.0% (35.0%) | 45.0% (40.0%) | 65.0% (45.0%) | **50.0% (55.0%)** |
| `2_hop` (`n=30`) | 20.0% (20.0%) | 36.7% (23.3%) | 60.0% (43.3%) | **56.7% (53.3%)** |
| `3_hop` (`n=30`) | 13.3% (3.3%) | 16.7% (10.0%) | 46.7% (30.0%) | **40.0% (33.3%)** |

### Full 371-Question Deterministic Retrieval Ablation (All Official Real Estate Test Questions)

Per-question deterministic records committed in [results/retrieval_ablation_371.json](results/retrieval_ablation_371.json) holding dense embeddings, BM25, company/year metadata, focused sub-queries, and quotas 100% identical between `matched_nograph` and `filinggraph_evidence` (zero LLM variance):

| Arm | N | All-Hops Recall | Complete-Block Recall | 95% CI (Bootstrap) | Hop Recall | Cross-Company | Cross-Year | Intra-Doc | Max Ctx Chars |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `vector_rag` | 371 | 55/371 (14.8%) | 54/371 (14.6%) | `[11.3%, 18.6%]` | 35.1% | 2.1% | 15.6% | 18.2% | 30,000 |
| `hybrid_rag` | 371 | 74/371 (19.9%) | 73/371 (19.7%) | `[15.6%, 24.3%]` | 46.2% | 6.2% | 21.0% | 23.4% | 30,000 |
| `matched_nograph` | 371 | 143/371 (38.5%) | 137/371 (36.9%) | `[33.7%, 43.1%]` | 67.8% | 25.0% | 45.7% | 33.6% | 30,000 |
| **`filinggraph_evidence`** | **371** | **155/371 (41.8%)** | **150/371 (40.4%)** | **`[36.7%, 46.6%]`** | **68.4%** | **25.0%** | **45.2%** | **43.1%** | **30,000** |

### Paired Comparisons, Graph Telemetry & Upstream OSS

- **Paired `filinggraph` vs `vector_rag` (N=60):** **20 strict wins / 1 loss / 39 ties** (`28W / 2L / 30T` soft) · strict acc diff **+31.7%** (95% CI `[+20.0%, +45.0%]`) · mean score diff **+25.0%** (95% CI `[+17.5%, +33.3%]`).
- **Paired `filinggraph` vs `hybrid_rag` (N=60):** **15 strict wins / 2 losses / 43 ties** (`20W / 3L / 37T` soft) · strict acc diff **+21.7%** (95% CI `[+10.0%, +35.0%]`) · mean score diff **+14.2%** (95% CI `[+6.7%, +21.7%]`).
- **Paired `filinggraph` vs `matched_nograph` (honest attribution):**
  - **Deterministic retrieval (N=371, Evidence ranking only):** `filinggraph_evidence` beats `matched_nograph` **23 wins / 11 losses / 337 ties**, **+3.2 pts** (2,000-draw bootstrap 95% CI `[+0.3%, +6.5%]`, exact two-sided McNemar `p = 0.0576`; complete-block-only `150/371 = 40.4%` vs `137/371 = 36.9%`). The net gain comes from `intra_doc` footnotes (**+13 hits**, `43.1% vs 33.6%`), where company/year metadata cannot separate chunks inside the same filing.
  - **End-to-end LLM QA (N=60):** `filinggraph` (`48.3%` strict, `71.7%` score, `3/60` wrong, `43.3%` all-hops recall) and `matched_nograph` (`53.3%` strict, `72.5%` score, `5/60` wrong, `36.7%` all-hops recall) show no statistically established QA difference (`3W / 6L / 51T` strict, `-5.0 pts`, CI `[-15.0%, +3.3%]`; `5W / 6L / 49T` soft, `-0.8 pts`, CI `[-6.7%, +4.2%]`).
- **HydraDB graph state (recorded in [results/ingest_summary.json](results/ingest_summary.json)):** **410/410** SEC 10-K sources ingested (`0` failed), **3,694** entities, **4,459** relations, **8,254** Evidence targets (**15,879** mappings), and **62** global changed-target temporal chains across `TEMPORAL_REL_TYPES` (including **5** issuer-qualified repaired bank credit-facility chains for AMT & SPG). Recorded ingest cost is **$0.3936** for the 275-chunk resume pass (`cost_scope: "resume_run_only"`, `6,306.5s`, 135 skipped; `~$0.59` extrapolated for a fresh 410-chunk ingest).
- **Live graph work during the 60-Q eval:** **229** connecting paths walked via `graph.find_path` across **57/60** questions (`97` single-edge; `33/60` questions with a path fully covered by top-6 retrieved excerpts; every displayed edge resolves via `/api/chunk/{uid}`), **157** superseded temporal edge occurrences (**45** distinct relation IDs), **3.17s** median HydraDB retrieval latency, **0/60** degraded runs.
- **Upstream SelfGraph + HydraDB OSS contributions ([full tracker](docs/SELFGRAPH_OSS_ISSUE.md)):**
  - **Merged (`hydra-db/selfgraph`, 4 PRs, Python + TypeScript parity):** [PR #1453](https://github.com/hydra-db/selfgraph/pull/1453) (`620f4498`, closes [#1407](https://github.com/hydra-db/selfgraph/issues/1407), bounded frontier-hub probes in `_traverse()`; prototype measurement on `filinggraph_re_v1` showed 2,832 -> 25 rows, **113x fewer rows / 4.0x faster**); [PR #1500](https://github.com/hydra-db/selfgraph/pull/1500) (`33e692b8`, closes [#1478](https://github.com/hydra-db/selfgraph/issues/1478), empty-list filter early returns); [PR #1485](https://github.com/hydra-db/selfgraph/pull/1485) (`c0f88fdc`, closes [#1405](https://github.com/hydra-db/selfgraph/issues/1405), local HydraDB write readiness); [PR #1555](https://github.com/hydra-db/selfgraph/pull/1555) (`283afde7`, closes [#1476](https://github.com/hydra-db/selfgraph/issues/1476), exact-identity batched `create_edges` unset probes/removes fixing >1,024-row OOM).
  - **Open (`hydra-db/selfgraph`, 3 PRs, all gates & `review-precheck` passing):** [PR #1563](https://github.com/hydra-db/selfgraph/pull/1563) (`#1477`, 44x-230x unanchored `match_edges` seek); [PR #1650](https://github.com/hydra-db/selfgraph/pull/1650) (`#1643`, **P1** parallel-edge OOM fix in namespace edge counts); [PR #1651](https://github.com/hydra-db/selfgraph/pull/1651) (`#1633`, 512 encoded-key property `IN` silent truncation fix).
  - **Upstream engine bug reports (`hydra-db/hydradb`, labelled `bug` + `hot-path`):** [hydradb#450](https://github.com/hydra-db/hydradb/issues/450) (512 encoded-key `IN` probe silent truncation) and [hydradb#451](https://github.com/hydra-db/hydradb/issues/451) (O(M^2) memory/OOM on parallel-relationship property equality predicates).
- **Tests & UI gate:** `pytest tests/test_filinggraph.py` passes **42/42** tests; frontend passes `design-taste-frontend` `consistency.mjs` (**0 FAIL** across 1440 / 1024 / 768 / 390) and `gate.mjs` (**`GATE: PASS`**).

---

## Repository Structure

```text
filinggraph/
├── LICENSE                         # MIT license for source code (noting CC-BY-NC-4.0 for data/)
├── Makefile                        # up, down, dataset, dataset-download, ingest, eval, eval-ablation, serve, test
├── pyproject.toml                  # Package metadata & dependencies
├── vercel.json                     # Vercel static outputDirectory + /api/* proxy to VM backend
├── .env.example                    # Env-var template for QA LLM, fallback LLM, Judge LLM, HydraDB
├── deploy/
│   └── docker-compose.yml          # Local HydraDB v0.5.0 node (pinned digest, Bolt :17687, Readyz :19090)
├── data/
│   ├── corpus.jsonl                # 410 unique raw SEC 10-K excerpts (zero graph leakage)
│   └── questions.jsonl             # 371 official FinMultiHopQA Real Estate test questions
├── scripts/
│   └── repair_temporal_provenance.py # Idempotent issuer-qualified credit-facility temporal repair
├── docs/
│   ├── GTM.md                      # Buyer wedge, competitive matrix, pilot economics, shipped vs planned boundaries
│   └── SELFGRAPH_OSS_ISSUE.md      # Upstream SelfGraph PRs (4 merged, 3 open) + HydraDB engine bug reports
├── results/
│   ├── eval_results.json           # Full raw 4-arm paired eval output (240 runs)
│   ├── retrieval_ablation_371.json # Full 371-Q deterministic retrieval ablation (with per-question records)
│   ├── eval_report.md              # Single-rounded Markdown benchmark report + truncation sensitivity
│   ├── benchmark_chart.png         # Generated 4-arm topology comparison chart
│   └── ingest_summary.json         # Verified HydraDB ingestion & live graph count manifest
├── src/filinggraph/
│   ├── api.py                      # FastAPI server (/api/health, /presets, /query, /timeline, /chunk, /benchmark)
│   ├── config.py                   # Environment-driven settings loader (Twigpine primary + fallback)
│   ├── corpus.py                   # FinMultiHopQA validator, downloader & deterministic stratified sampler
│   ├── eval_harness.py             # 4-arm paired eval harness + 371-Q deterministic retrieval ablation
│   ├── graph_store.py              # SelfGraph + HydraDB ingestion, issuer qualification, graph_mode & temporal retriever
│   ├── ingest.py                   # Chronological fail-closed resumable CLI ingester
│   ├── llm.py                      # OpenAI-compatible async QA + judge client (4xx fail-fast + fallback)
│   ├── report.py                   # Single-round report, truncation sensitivity & chart generator
│   ├── schema.py                   # 10-type financial ontology & temporal relation rules
│   └── vector_rag.py               # Fair Vector RAG, Hybrid BM25+Dense RAG, pack_context_strict & complete_chunk_uids
├── tests/
│   └── test_filinggraph.py         # 42 unit, ablation, temporal, provenance, fallback & API tests
└── web/
    ├── index.html                  # Diligence Dossier & 4-arm Prove It benchmark UI
    ├── app.js                      # Live API client, separated evidence/paths, timeline chips, Vector toggle & chunk modal
    ├── assets/                     # Scoped design system assets
    └── share.jpg                   # Hero preview image
```

---

## Local Development & Verification

```bash
# 1. Create virtualenv and install package + dev tools
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Validate committed dataset and run all 42 offline tests (no Docker or API keys required)
make dataset test

# 3. Boot HydraDB v0.5.0, ingest 410 SEC 10-K excerpts, apply issuer-qualified temporal repair, run 4-arm eval
make up
make ingest
.venv/bin/python scripts/repair_temporal_provenance.py
make eval

# 4. Run zero-LLM 371-Q deterministic retrieval ablation standalone (~25s, $0)
make eval-ablation

# 5. Serve the Diligence Dossier & Prove It UI on http://127.0.0.1:8050
make serve
```

---

## Attribution & License

- Built on [HydraDB](https://github.com/hydra-db/hydradb) and [SelfGraph](https://github.com/hydra-db/selfgraph).
- Evaluated on the official test split of [domyn/FinMultiHopQA](https://huggingface.co/datasets/domyn/FinMultiHopQA) (SEC Form 10-K filings, FY2022-FY2024; dataset licensed **CC-BY-NC-4.0** for non-commercial benchmark & demo evaluation only).
- FilingGraph source code is released under the [MIT License](LICENSE).
