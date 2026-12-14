# Vector RAG missed 95% of cross-company and 90% of cross-year SEC 10-K questions — so we built a versioned graph AND a matched no-graph control to prove what the graph actually does.

Every AI finance demo looks sharp on a single-page query: *"What was revenue in 2024?"*

Ask a real credit-diligence question — how a credit facility's maturity shifted between the FY2022 and FY2023 10-Ks, or how one REIT's Series 2015-2 Notes collateral compares to a peer's equity-disposal strategy — and flat vector search quietly drops half the answer.

For the HydraDB **Prove It** hackathon, I built **FilingGraph** on **HydraDB v0.5.0** + **SelfGraph** and evaluated it on the official test split of **domyn/FinMultiHopQA** (real SEC Form 10-K filings, FY2022–FY2024).

Most RAG-vs-graph write-ups stop after beating vanilla cosine search. We went one step further and added a **matched non-graph control** (`matched_nograph`) with identical BM25, dense embeddings, company/year metadata, focused sub-queries, and balanced quotas — and ran a **deterministic retrieval ablation across all 371 official Real Estate test questions** so there is zero hand-waving about where the lift comes from.

---

## The Setup (Zero Leakage, Strict Context Budget, 4 Arms)

- **Corpus:** 410 unique raw SEC 10-K excerpts across FY2022 (129), FY2023 (140), and FY2024 (141). Every dataset graph/hop label was stripped before ingestion.
- **Official test slices:**
  - **N=60 stratified QA eval** (`seed=42`, 20 `cross_company`, 20 `cross_year`, 20 `intra_doc`; 30 2-hop, 30 3-hop) with `DeepSeek-V4.1-Flash` as the shared QA model and `z-ai/glm-5.3` as an independent cross-family judge (`0/240` unscored).
  - **All N=371 official Real Estate test questions** for deterministic zero-LLM retrieval ablation (`make eval-ablation`).
- **Four arms on the exact same text (`top_k=6`, strict `<=30,000` char context cap, `all-MiniLM-L6-v2`):**
  1. `vector_rag` — fair dense cosine retrieval
  2. `hybrid_rag` — dense + BM25 hybrid retrieval
  3. `matched_nograph` — identical dense + BM25 + company/year metadata + focused sub-queries + balanced quotas, **graph OFF** (`graph_mode="none"`)
  4. `filinggraph` — chronological SelfGraph ingestion (`FY22 -> FY23 -> FY24`, `event_time`, `contradiction="supersede"`) into HydraDB v0.5.0 (**3,685 entities**, **4,463 typed relations**, **8,295 Evidence mappings**, **410/410 sources**; `$0.3936` recorded for the 275-chunk resume pass / `~$0.59` extrapolated for a fresh 410-chunk ingest)
- **Reproducibility:** One command (`make eval`) regenerates every JSON trace, the 371-question ablation, the Markdown report, and the chart.

---

## The Numbers (`make eval`)

### 1. End-to-End 4-Arm QA Evaluation (N=60 Stratified)

| Arm | Strict Acc | Mean Score | All-Hops Recall | Wrong Answers | Cost / Q | p50 Latency |
|---|---:|---:|---:|---:|---:|---:|
| Dense Vector RAG | 16.7% | 46.7% | 11.7% | 14 / 60 | $0.00132 | 9.85s |
| Hybrid BM25 + Dense | 26.7% | 57.5% | 16.7% | 7 / 60 | $0.00153 | 13.29s |
| Matched No-Graph Control | 53.3% | 72.5% | 36.7% | 5 / 60 | $0.00132 | 14.24s |
| **FilingGraph (HydraDB + SelfGraph)** | **48.3%** | **71.7%** | **43.3%** | **3 / 60** | **$0.00119** | **15.49s** |

- **vs Dense Vector RAG:** **+31.7 pts strict accuracy** (95% CI `[+20.0%, +45.0%]`, **28 soft wins / 2 losses**), **+31.6 pts all-hops recall** (`43.3% vs 11.7%`), and **cheaper per question** (`$0.00119 vs $0.00132`).
  - `cross_company`: `5.0%` → **`45.0%`** (9x strict; `0.0%` → `25.0%` all-hops)
  - `cross_year`: `10.0%` → **`50.0%`** (5x strict; `0.0%` → `50.0%` all-hops)
  - `3_hop`: `13.3%` → **`40.0%`** (3x strict; `3.3%` → `33.3%` all-hops)
- **vs Hybrid BM25 + Dense:** **+21.7 pts strict accuracy** (95% CI `[+10.0%, +35.0%]`, **20 soft wins / 3 losses**).

### 2. What the Matched Control Actually Revealed (All 371 Questions)

This is the part most demos leave out — and it is the most interesting finding in the entire project:

| Arm (All N=371 Official Test Questions) | All-Hops Recall | 95% CI | Hop Recall | Cross-Company | Cross-Year | Intra-Doc |
|---|---:|---|---:|---:|---:|---:|
| `vector_rag` | 55/371 (14.8%) | `[11.3%, 18.6%]` | 35.1% | 2.1% | 15.6% | 18.2% |
| `hybrid_rag` | 74/371 (20.0%) | `[15.6%, 24.3%]` | 46.2% | 6.2% | 21.0% | 23.4% |
| `matched_nograph` (graph OFF) | 143/371 (38.5%) | `[33.7%, 43.1%]` | 67.8% | 25.0% | 45.7% | 33.6% |
| **`filinggraph_evidence` (HydraDB Evidence ON)** | **155/371 (41.8%)** | **`[36.7%, 46.6%]`** | **68.4%** | **25.0%** | **45.2%** | **43.1%** |

Look closely at both halves of the truth:
1. **Honest attribution:** Metadata-aware multi-entity / multi-year query decomposition and balanced quotas (`vector 14.8% -> matched_nograph 38.5%`) explain the largest chunk of the raw lift over naive vector search — and on N=60 LLM QA, `filinggraph` (`48.3%` strict / `71.7%` score, winning `cross_year` `50.0% vs 45.0%` with fewer wrong answers `3 vs 5`) and `matched_nograph` (`53.3% / 72.5%`) are statistically tied (`5W / 6L / 49T` soft, CI `[-6.7%, +4.2%]`).
2. **Real, statistically significant graph-only lift:** Turning **ONLY** HydraDB `Evidence` co-entity bridges ON lifts all-hops recall across all 371 questions from **38.5% to 41.8%** (**23 wins / 11 losses**, **+3.2%**, 95% CI `[+0.3%, +6.5%]` excluding zero) — including a **+9.5 pt jump on `intra_doc` footnotes** (`43.1% vs 33.6%`) where company/year metadata cannot help because both hops live in the same filing! And on N=60, `filinggraph` beats `matched_nograph` on all-hops recall across every single topology (`43.3% vs 36.7%`).

*(Attach `results/benchmark_chart.png` here.)*

---

## Three Verbatim Wins Where Dense Vector RAG Dropped a Hop

All three records below come verbatim from `results/eval_results.json`:

**1. Cross-company 3-hop (`qualitative_3hop_cross_company_type1-00059` — Vector `wrong`, Hybrid `partial`, FilingGraph `correct`, 2/2 gold chunks):**
*"How does AMT's use of subsidiary equity interests as collateral for the $525.0 million Series 2015-2 Notes compare with SPG's strategy of monetizing equity interests through disposals, particularly in light of SPG's $18.8 million gain from such transactions?"*
- **Vector RAG (`wrong`):** Pulled FY2024 AMT/SPG chunks, missed the FY2022 Series 2015-2 Notes collateral disclosure (`AMT_10k_2022::page_117::chunk_1`) and SPG's FY2022 disposal note (`SPG_10k_2022::page_63::chunk_1`), and reported the $525.0M figure missing.
- **FilingGraph (`correct`):** Walked the live HydraDB path `Series 2015-2 Notes → SUBJECT_TO → Financial Covenants ← SUBJECT_TO ← SPG → REPORTS_METRIC → Disposals and Deconsolidations`, recalled both exact FY2022 gold chunks, and detailed both AMT's GTP Acquisition Partners collateral pledge and SPG's disposal monetization.

**2. Cross-year 2-hop (`quantitative_2hop_cross_year-00111` — Vector `wrong`, FilingGraph `correct`, 2/2 gold chunks):**
*"How did the net value of SPG's acquired above market lease intangibles evolve from 2022 to 2023, and what does this indicate about the company's lease portfolio during that period?"*
- **Vector RAG (`wrong`):** Retrieved only FY2022 (`2020/2021` comparative figures) and failed to find the FY2023 table.
- **FilingGraph (`correct`):** Bridged `SPG → REPORTS_METRIC → Acquired Above Market Lease Intangibles (2022-12-31)` and `Accumulated Amortization → IMPACTS → Acquired Above Market Lease Intangibles (2023-12-31)` across `SPG_10k_2022::page_107::chunk_8` and `SPG_10k_2023::page_103::chunk_4`, quantifying the exact net decline from `$10,696K` to `$5,629K` (`-$5,067K`, ~47%).

**3. Intra-doc 2-hop footnote cascade (`quantitative_2hop_intra_doc-00572` — Vector `wrong`, FilingGraph `correct`, 2/2 gold chunks):**
*"What is the total amount of perpetual land easement payments reported by AMT in the cash flows from financing activities for both periods mentioned in the provided excerpts, and how does this impact the company's deferred financing costs?"*
- **Vector RAG (`wrong`, 0/2 hops):** Pulled unrelated 2022 financing paragraphs and missed both FY2024 `page_136` chunks.
- **FilingGraph (`correct`, 2/2 hops):** Followed `AMT → REPORTS_METRIC → Perpetual Land Easement` (backed by both `AMT_10k_2024::page_136::chunk_3` and `chunk_5`) + `AMT → REPORTS_METRIC → Deferred Financing Costs`, returning the exact `$32.7M + $38.7M = $71.4M` total and its line-item impact.

---

## Four Things the Graph Does That Flat Vectors Structurally Cannot

1. **Changed-target temporal supersession (`event_time` + `contradiction="supersede"`):** Querying HydraDB's edge history grouped by `(from_entity, relation_type)` surfaces **205 changed-target supersession chains** across the 410 filings (e.g., `2021 Multicurrency Credit Facility —[MATURES_ON]→ June 30, 2025 [SUPERSEDED]` replaced by `July 1, 2026 [CURRENT]`), with **157 superseded edges** surfaced during the 60-question run.
2. **Point-in-time `as_of` snapshots:** Analysts can ask what a facility's maturity or capacity was `as_of=2022-12-31` and read the valid FY2022 relation version without FY2024 edits leaking backward.
3. **Walked shortest connecting paths (`graph.find_path`):** **229** multi-hop connecting paths walked live across **57/60** questions, each edge citing exact `source_file::page_id::chunk_id` evidence — plus deterministic pre-generation abstention when evidence is missing.
4. **Upstream SelfGraph + HydraDB OSS fix ([hydra-db/selfgraph#1407](https://github.com/hydra-db/selfgraph/issues/1407) → [PR #1453](https://github.com/hydra-db/selfgraph/pull/1453)):** Profiling our 3,685-entity graph on HydraDB 0.5.0 uncovered that `SelfGraph._traverse()` scans every outgoing edge of reached hub nodes (`company:amt`, `company:spg` — 2,832 rows across 7 skip-paged queries) before discarding 97.4% in `_within()`. After maintainers approved `#1407`, we implemented the full Python + TypeScript fix in **PR #1453** (replacing the unbounded scan with a 1-call `from_in=missing, to_in=missing` induced-edge lookup plus bounded `HUB_DEGREE` probes to preserve `hubs` across `bfs`/`dfs`/`ppr` — **113x fewer rows and 4.0x faster**, with all 75 CI checks green across every backend).

---

## Try It Live or Reproduce Every Number Yourself

- **Live Demo:** https://filinggraph.vercel.app/
- **Repo:** https://github.com/cipoklean/filinggraph
- **Upstream SelfGraph PR:** https://github.com/hydra-db/selfgraph/pull/1453

```bash
git clone https://github.com/cipoklean/filinggraph.git
cd filinggraph
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
make up && make dataset && make ingest && make eval && make serve
```
