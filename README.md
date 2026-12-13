# FilingGraph

**Multi-hop SEC 10-K diligence on HydraDB + SelfGraph**

> Dense vector RAG finds one passage that looks right and drops the other hop — failing 95% of cross-company and cross-year SEC 10-K questions on the official FinMultiHopQA test split. FilingGraph turns raw SEC 10-K filings (FY2022–FY2024) into a versioned HydraDB knowledge graph via SelfGraph, answering every question with its traversed relation path, superseded prior-year terms, and clickable filing page citations.

- **Track:** Prove It — the HydraDB Hackathon (Finance: SEC 10-K filing analysis, company and risk links)
- **Headline benchmark (`make eval`):** **46.7% strict accuracy** vs **16.7% fair Vector RAG** (**+30.0 pts**, 95% CI `[+18.3%, +43.3%]`, 30 wins / 3 losses) and **25.0% Hybrid BM25+Dense RAG** (**+21.7 pts**, 95% CI `[+8.3%, +35.0%]`) on the same 410 SEC 10-K excerpts with the same QA model (`DeepSeek-V4.1-Flash`) and an independent cross-family judge (`z-ai/glm-5.3`)
- **Docs:** [Benchmark Report](results/eval_report.md) · [Go-to-Market Memo](docs/GTM.md) · [X Article Draft](docs/X_ARTICLE.md) · [SelfGraph OSS Issue (#1407)](https://github.com/hydra-db/selfgraph/issues/1407)

---

## Why This Matters

Public multi-hop financial QA benchmarks expose two structural blind spots in flat vector RAG over annual filings:

1. **Cross-year temporal drift:** An issuer's 2022, 2023, and 2024 10-Ks use nearly identical phrasing while quietly amending credit-facility maturities, borrowing capacities, and intangible balances. Dense embeddings treat `2022`, `2023`, and `2024` as near-duplicates — scoring **5.0% strict accuracy** and **0.0% all-hops recall** on FinMultiHopQA's `cross_year` split (`n=20`), whereas FilingGraph scores **60.0% strict accuracy** (**+55.0 pts**, 12x) and **45.0% all-hops recall** ([results/eval_report.md](results/eval_report.md)).
2. **Cross-company peer cascades:** Comparing two issuers (e.g., American Tower's Denver data center NRSF alongside Simon Property Group's Cherry Creek Shopping Center GLA, or peer REIT 90% distribution constraints) pulls passages from whichever issuer dominates the query vector — scoring **5.0% strict accuracy** and **0.0% all-hops recall** under dense vector RAG vs **35.0% strict accuracy** (**+30.0 pts**, 7x) under FilingGraph ([results/eval_report.md](results/eval_report.md)).
3. **3-hop reasoning decay:** On 3-hop official test questions (`n=30`), vector RAG drops to **10.0% strict accuracy** and **3.3% all-hops recall**; FilingGraph holds **40.0% strict accuracy** (4x) and **26.7% all-hops recall**, cutting wrong/refused answers from **16/60 (26.7%)** down to **2/60 (3.3%)**.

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
              |  HydraDB v0.5+ (Bolt :17687, namespace v1)    |
              |  3,685 canonical entities | 4,463 relations   |
              |  8,295 Evidence -> SourceVersion -> 410 chunks|
              +-----------------------------------------------+
                                      |
         +----------------------------+----------------------------+
         |                                                         |
         v                                                         v
  Query-Time Graph Traversal                             Point-in-Time / Diff API
  1. Exact alias + cached MiniLM entity seeding          - as_of="2022-12-31" snapshot
  2. Live graph.neighbors(depth=1) on specific anchors   - graph.relations.versions()
  3. Live graph.find_path(max_depth=3) shortest bridges    exposes CURRENT vs SUPERSEDED
  4. 2-hop HydraDB Evidence bridge (cross-year twins,      prior-year disclosures
     cross-company shared concepts, intra-doc footnotes)
  5. Balanced per-company / per-year top-6 selection
                                      |
                                      v
              +-----------------------------------------------+
              |  Shared QA LLM (DeepSeek-V4.1-Flash)          |
              |  Input: HYDRADB GRAPH EVIDENCE PATHS [G1..G12]|
              |         + 6 numbered SEC 10-K excerpts [1..6] |
              +-----------------------------------------------+
                                      |
                                      v
        Diligence Dossier UI (:8050) + Reproducible `make eval` Harness
        Answer + clickable HydraDB paths + muted superseded FY diff + page citations
```

---

## Architecture & Capability Mapping

| Module | Stack Component | What It Powers |
|---|---|---|
| `src/filinggraph/corpus.py` | HuggingFace `domyn/FinMultiHopQA` | Builds the zero-leakage 410-chunk SEC 10-K corpus and 371 official Real Estate test questions (`seed=42` stratified 60-Q split); strips all dataset graph/hop annotations from ingestion text |
| `src/filinggraph/schema.py` | `selfgraph.Schema` | 10-entity financial ontology (`Company`, `Subsidiary`, `FinancialInstrument`, `FinancialMetric`, `RiskFactor`, `Regulation`, `Geography`, `Segment`, `Transaction`, `TermValue`) + 19 typed relations including `max_count=1` temporal edges (`MATURES_ON`, `HAS_CAPACITY`, `HAS_REDEMPTION_TERM`, `RENAMED_TO`) |
| `src/filinggraph/ingest.py` | `SelfGraph` + `HydraDBStore` | Chronological FY2022 → FY2023 → FY2024 resumable ingestion with `event_time`, `contradiction="supersede"`, and deterministic extraction sanitizer (`0/410` failed) |
| `src/filinggraph/graph_store.py` | `HydraDBStore` + `SelfGraph` | Multi-anchor resolution, live `graph.neighbors` + `graph.find_path` + `graph.relations.versions`, HydraDB `Evidence` provenance mapping, 2-hop cross-year/cross-company/footnote entity bridges, `as_of` filtering |
| `src/filinggraph/vector_rag.py` | `sentence-transformers/all-MiniLM-L6-v2` | Fair dense Vector RAG baseline (`FairVectorRAGIndex`) and non-graph Hybrid BM25+Dense ablation (`HybridBM25RAGIndex`) on the identical 410 chunks, `top_k=6`, and `max_context_chars=30,000` |
| `src/filinggraph/llm.py` | OpenAI-compatible async client | Shared QA model (`DeepSeek-V4.1-Flash`) and independent cross-family judge (`z-ai/glm-5.3`) with exact token, USD cost, and latency accounting |
| `src/filinggraph/eval_harness.py` | Paired benchmark runner | Runs all 3 arms on the identical stratified test split, computes 1,000-draw paired bootstrap 95% CIs, topology/hop breakdowns, and saves raw runs to `results/eval_results.json` |
| `src/filinggraph/report.py` | `matplotlib` + Markdown | Generates `results/eval_report.md` and `results/benchmark_chart.png` directly from `results/eval_results.json` |
| `src/filinggraph/api.py` + `web/` | FastAPI + vanilla HTML/CSS/JS | Diligence Dossier workbench, fiscal-year `as_of` selector, muted-diff superseded timeline (`/api/timeline`), raw page viewer (`/api/chunk/{uid}`), and live Prove It benchmark tab (`/api/benchmark`) |

---

## Try It in 5 Minutes (Judge Walkthrough)

1. **Start HydraDB v0.5+:**
   ```bash
   make up
   ```
   Starts `ghcr.io/hydra-db/hydradb:latest` via `deploy/docker-compose.yml` and waits for `http://127.0.0.1:19090/readyz`.
2. **Configure LLM credentials (env-var driven, never committed):**
   Copy `.env.example` to `.env` and set `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (shared QA/extraction LLM) and `JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL` (independent judge).
3. **Build the zero-leakage dataset and ingest all 410 SEC 10-K excerpts chronologically (FY22 → FY23 → FY24):**
   ```bash
   make dataset
   make ingest
   ```
4. **Reproduce every reported benchmark number (`results/eval_results.json`, `results/eval_report.md`, `results/benchmark_chart.png`):**
   ```bash
   make eval
   ```
5. **Launch the Diligence Dossier web app:**
   ```bash
   make serve
   ```
   Open `http://127.0.0.1:8050`:
   - Pick any official FinMultiHopQA test question (or enter your own) in **Dossier** to inspect the answer, walked HydraDB relation paths, muted superseded prior-year terms, and clickable SEC 10-K filing page excerpts.
   - Switch the `as_of` year selector (`All years` / `as_of FY2022` / `as_of FY2023` / `as_of FY2024`) to inspect point-in-time graph state.
   - Open **Benchmark** to compare side-by-side paired questions where Vector RAG drops a hop and FilingGraph resolves both filings.

---

## Safety, Privacy & Guardrails

1. **Zero benchmark leakage:** Ingestion reads strictly raw `(source_file, page_id, chunk_id, chunk_text)` records; dataset `hops`, `nodes`, `gold_chunk_uids`, and gold answers live exclusively in `data/questions.jsonl` and are touched only after answering during scoring.
2. **Same text, same embedder, same QA LLM, same context budget:** All three arms (`vector_rag`, `hybrid_rag`, `filinggraph`) query the identical 410-chunk corpus, share `sentence-transformers/all-MiniLM-L6-v2`, enforce `top_k=6` and `max_context_chars=30,000`, and generate answers with the exact same `DeepSeek-V4.1-Flash` prompt contract.
3. **Cross-family independent grading:** Candidate answers are scored by `z-ai/glm-5.3` (a separate model family and provider) using a strict `correct` / `partial` / `wrong` rubric; `0/180` runs were unscored.
4. **No secret leakage & local-only CORS:** Credentials load exclusively from environment variables or local `.env` (gitignored); FastAPI CORS is restricted to `localhost`/`127.0.0.1`.
5. **Not investment advice:** FilingGraph surfaces sourced SEC 10-K excerpts and graph provenance for diligence verification; it does not emit buy/sell recommendations.

---

## Engineering Highlights (Verified)

### Benchmark Results (`make eval`, N=60 stratified official test split, seed=42)

| Arm | N | Correct | Partial | Wrong | Strict Acc | 95% CI | Mean Score | All-Hops Recall | Hop Recall | Mean Cost / Q | p50 (s) | p95 (s) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `vector_rag` | 60 | 10 | 34 | 16 | 16.7% | `[8.3%, 26.7%]` | 45.0% | 11.7% | 34.4% | $0.00131 | 13.61 | 29.42 |
| `hybrid_rag` | 60 | 15 | 37 | 8 | 25.0% | `[15.0%, 36.7%]` | 55.8% | 16.7% | 46.1% | $0.00141 | 14.81 | 32.14 |
| **`filinggraph`** | **60** | **28** | **30** | **2** | **46.7%** | **`[33.3%, 60.0%]`** | **71.7%** | **35.0%** | **62.2%** | **$0.00163** | **20.74** | **47.85** |

### Breakdown by Topology & Hop Count

| Slice | `vector_rag` Strict Acc (All-Hops) | `hybrid_rag` Strict Acc (All-Hops) | `filinggraph` Strict Acc (All-Hops) | Gain vs Vector |
|---|---:|---:|---:|---:|
| `cross_company` (`n=20`) | 5.0% (0.0%) | 20.0% (5.0%) | **35.0% (15.0%)** | **+30.0 pts** |
| `cross_year` (`n=20`) | 5.0% (0.0%) | 10.0% (5.0%) | **60.0% (45.0%)** | **+55.0 pts** |
| `intra_doc` (`n=20`) | 40.0% (35.0%) | 45.0% (40.0%) | **45.0% (45.0%)** | **+5.0 pts** |
| `2_hop` (`n=30`) | 23.3% (20.0%) | 33.3% (23.3%) | **53.3% (43.3%)** | **+30.0 pts** |
| `3_hop` (`n=30`) | 10.0% (3.3%) | 16.7% (10.0%) | **40.0% (26.7%)** | **+30.0 pts** |

### Paired Significance & Graph Telemetry

- **Paired `filinggraph` vs `vector_rag`:** **30 wins, 3 losses, 27 ties** · strict accuracy diff **+30.0%** (95% CI `[+18.3%, +43.3%]`) · mean score diff **+26.7%** (95% CI `[+17.5%, +35.8%]`).
- **Paired `filinggraph` vs `hybrid_rag`:** **18 wins, 5 losses, 37 ties** · strict accuracy diff **+21.7%** (95% CI `[+8.3%, +35.0%]`) · mean score diff **+15.8%** (95% CI `[+6.7%, +25.8%]`).
- **HydraDB graph state (`filinggraph_re_v1`):** **410/410** SEC 10-K sources ingested (`0` failed), **3,685** entities, **4,463** typed relations, **8,295** evidence-target mappings, total ingestion cost **$0.3936** (1,056 LLM calls).
- **Live graph work during the 60-question eval:** **229** multi-hop shortest connecting paths found via `graph.find_path`, **118** superseded prior-year edges surfaced via `graph.relations.versions`, **4.03s mean / 3.06s p50** HydraDB retrieval latency.
- **Concrete paired wins (both Vector RAG and Hybrid RAG marked `wrong`, FilingGraph marked `correct` with `all_hops=True`):**
  - `qualitative_2hop_cross_company-00084` (Denver NRSF + Cherry Creek GLA): FilingGraph retrieved both `AMT_10k_2024::page_32::chunk_4` (38k NRSF) and `SPG_10k_2024::page_41::chunk_2` (1,244,146 GLA) for the exact combined `1,282,146`; Vector RAG dropped SPG and refused.
  - `quantitative_3hop_cross_year_type1-00087` (AMT acquired licenses FY22→FY24): FilingGraph bridged `AMT_10k_2022::page_103::chunk_2` (`$1,758.7M`) to `AMT_10k_2024::page_106::chunk_4` (`$1,119.0M → $926.4M`, ~47% decline); Vector RAG missed both filings.
  - `quantitative_3hop_cross_year_type2-00290` (AMT other current assets FY22→FY23→FY24): FilingGraph recovered all `3/3` gold footnotes across three annual filings (`page_98`, `page_98`, `page_101`); Vector RAG recovered `0/3`.
- **Offline test suite & UI gate:** `pytest -q` passes **12/12** tests; frontend passes `design-taste-frontend` `gate.mjs` across 1440 / 1024 / 820 / 768 / 390 viewports with 0 broken requests.

---

## Repository Structure

```text
filinggraph/
├── Makefile                    # up, down, dataset, ingest, eval, eval-full, serve, test
├── pyproject.toml              # Package metadata & dependencies
├── .env.example                # Env-var template for QA LLM, Judge LLM, HydraDB
├── deploy/
│   └── docker-compose.yml      # Local HydraDB v0.5+ node (Bolt :17687, Readyz :19090)
├── data/
│   ├── corpus.jsonl            # 410 unique raw SEC 10-K excerpts (zero graph leakage)
│   └── questions.jsonl         # 371 official FinMultiHopQA Real Estate test questions
├── docs/
│   ├── GTM.md                  # Buyer personas, pain, proposed pricing, GTM wedge
│   ├── SELFGRAPH_OSS_ISSUE.md  # Upstream HydraDB perf issue (hydra-db/selfgraph#1407)
│   └── X_ARTICLE.md            # Technical benchmark write-up
├── results/
│   ├── eval_results.json       # Full raw 3-arm paired eval output (180 runs)
│   ├── eval_report.md          # Generated Markdown benchmark report
│   ├── benchmark_chart.png     # Generated topology comparison chart
│   └── ingest_summary.json     # Verified 410/410 HydraDB ingestion telemetry
├── src/filinggraph/
│   ├── api.py                  # FastAPI server (/api/health, /presets, /query, /timeline, /chunk, /benchmark)
│   ├── config.py               # Environment-driven settings loader
│   ├── corpus.py               # FinMultiHopQA loader & deterministic stratified sampler
│   ├── eval_harness.py         # 3-arm paired eval harness with bootstrap 95% CIs
│   ├── graph_store.py          # SelfGraph + HydraDB ingestion & multi-hop/temporal retriever
│   ├── ingest.py               # Chronological FY22->FY24 resumable CLI ingester
│   ├── llm.py                  # OpenAI-compatible async QA + independent judge client
│   ├── report.py               # Report & chart generator
│   ├── schema.py               # 10-type financial ontology & temporal relation rules
│   └── vector_rag.py           # Fair Vector RAG + Hybrid BM25+Dense RAG baselines
├── tests/
│   └── test_filinggraph.py     # 12 offline unit & invariant tests
└── web/
    ├── index.html              # Diligence Dossier & Prove It benchmark UI
    ├── app.js                  # Live API client, as_of switcher, timeline & citation drawer
    └── share.jpg               # Hero preview image
```

---

## Local Development & Verification

```bash
# 1. Create virtualenv and install package + dev tools
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Run offline unit & invariant tests (no API keys or HydraDB required)
make test

# 3. Boot HydraDB, build dataset, ingest 410 SEC 10-K chunks, run full 3-arm benchmark
make up
make dataset
make ingest
make eval

# 4. Run full 371-question sector split (optional)
make eval-full

# 5. Serve the Diligence Dossier & Prove It UI on http://127.0.0.1:8050
make serve
```

---

## Attribution & License

- Built on [HydraDB](https://github.com/hydra-db/hydradb) and [SelfGraph](https://github.com/hydra-db/selfgraph).
- Evaluated on the official test split of [domyn/FinMultiHopQA](https://huggingface.co/datasets/domyn/FinMultiHopQA) (SEC Form 10-K filings, FY2022–FY2024).
- Released under the Apache-2.0 License.
