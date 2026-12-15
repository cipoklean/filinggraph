# Why Flat Vector RAG Drops Multi-Hop SEC 10-K Evidence — And What a Matched Non-Graph Control Actually Proves About HydraDB

Most GraphRAG articles compare a fancy graph pipeline against naive top-k cosine search and call the entire delta "the power of graphs."

We built **FilingGraph** on **HydraDB v0.5.0 + SelfGraph** for SEC 10-K financial diligence, ran a **4-arm paired benchmark** on the official **FinMultiHopQA** Real Estate test split — including a **matched non-graph control (`matched_nograph`)** with identical embeddings, BM25, company/year metadata, focused sub-queries, and quotas — and audited every single failure, truncation edge case, and temporal provenance bug in the open.

Here is the honest result, including the part most demos hide.

---

## Start With the Uncomfortable Finding

If you hold embeddings, BM25, company/year regex decomposition, and quotas 100% identical between `matched_nograph` (`graph_mode="none"`) and `filinggraph` on **N=60 stratified multi-hop QA questions** (shared QA model `DeepSeek-V4.1-Flash`, independent judge `z-ai/glm-5.3`, strict `<= 30,000`-char context):

- **FilingGraph crushed Dense Vector RAG** (**48.3% vs 16.7%** strict accuracy, **+31.7 pts**, 95% CI `[+20.0%, +45.0%]`, 20 strict wins / 1 loss) and **Hybrid BM25+Dense RAG** (**48.3% vs 26.7%**, **+21.7 pts**, 95% CI `[+10.0%, +35.0%]`, 15 strict wins / 2 losses).
- **But on N=60 end-to-end LLM QA, `filinggraph` (`48.3%` strict, `71.7%` score, `3/60` wrong) did NOT beat `matched_nograph` (`53.3%` strict, `72.5%` score, `5/60` wrong)** — `-5.0 pts` strict (95% CI `[-15.0%, +3.3%]`, `3W / 6L / 51T` strict, `5W / 6L / 49T` soft). That establishes neither QA superiority nor equivalence on N=60.

So why use HydraDB at all? Because once you isolate retrieval across **all 371 official Real Estate test questions** (zero LLM variance) — and once you need **point-in-time `as_of` financial diffs** — two concrete graph-native advantages emerge that flat retrieval cannot replicate.

---

## The Setup (Zero Graph Leakage, Explicit Scope)

- **Corpus (`data/corpus.jsonl`):** **410 unique raw SEC 10-K excerpts** across 13 FY2022-FY2024 filings (403 from American Tower `AMT` and Simon Property Group `SPG`, 7 from other tickers). *Scope disclosure:* this pool is the union of FinMultiHopQA Real Estate evidence excerpts, not full-document SEC EDGAR retrieval, and 61/371 questions have fewer distinct gold chunk UIDs than nominal hops. Zero gold answers or hop links enter HydraDB during ingestion.
- **Evaluations:**
  - **N=60 stratified QA eval** (`seed=42`, 20 `cross_company`, 20 `cross_year`, 20 `intra_doc`; 30 2-hop, 30 3-hop) with `DeepSeek-V4.1-Flash` QA and `z-ai/glm-5.3` judge (`0/240` unscored, `0/60` degraded).
  - **N=371 full deterministic retrieval ablation** (`make eval-ablation`) across every official Real Estate test question, with all 371 per-question records committed in `results/retrieval_ablation_371.json`.
- **Four arms under the same `<= 30,000`-character context ceiling:**
  1. `vector_rag` — Fair dense cosine (`all-MiniLM-L6-v2`)
  2. `hybrid_rag` — Fair BM25 + dense RRF
  3. `matched_nograph` — Identical dense + BM25 + company/year metadata + focused sub-queries + balanced quotas, **graph OFF**
  4. `filinggraph` — Chronological SelfGraph ingestion into HydraDB v0.5.0 (**3,694 entities**, **4,459 relations**, **8,254 Evidence targets / 15,879 mappings**, **410/410 sources**; `$0.3936` recorded for the 275-chunk resume pass / `~$0.59` extrapolated for a fresh 410-chunk ingest)

---

## 1. End-to-End 4-Arm QA Evaluation (N=60 Stratified)

All numbers rounded once directly from raw records in `results/eval_results.json` (`results/eval_report.md`):

| Arm | Strict Acc | Mean Score | All-Hops Recall | Complete-Block Recall | Wrong | Mean Cost / Q | p50 / p95 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense Vector RAG | 16.7% | 46.7% | 11.7% | 11.7% (7/60) | 14 / 60 | $0.00132 | 9.85 / 36.68 |
| Hybrid BM25 + Dense | 26.7% | 57.5% | 16.7% | 16.7% (10/60) | 7 / 60 | $0.00153 | 13.29 / 36.91 |
| Matched No-Graph Control | 53.3% | 72.5% | 36.7% | 36.7% (22/60) | 5 / 60 | $0.00132 | 14.24 / 39.25 |
| **FilingGraph (HydraDB + SelfGraph)** | **48.3%** | **71.7%** | **43.3%** | **40.0% (24/60)** | **3 / 60** | **$0.00118** | **15.49 / 37.50** |

- **vs Dense Vector RAG:** **+31.7 pts strict accuracy** (95% CI `[+20.0%, +45.0%]`, **28 soft wins / 2 losses**), **+31.7 pts all-hops recall** (`26/60 - 7/60 = 19/60 = 31.7%`), and lower mean QA cost (`$0.00118 vs $0.00132`).
  - `cross_company`: `5.0%` -> **`45.0%`** (`0.0%` -> `25.0%` all-hops)
  - `cross_year`: `10.0%` -> **`50.0%`** (`0.0%` -> `50.0%` all-hops)
  - `3_hop`: `13.3%` -> **`40.0%`** (`3.3%` -> `33.3%` all-hops)
- **vs Hybrid BM25 + Dense:** **+21.7 pts strict accuracy** (95% CI `[+10.0%, +35.0%]`, **20 soft wins / 3 losses**).
- **Truncation sensitivity:** Counting only gold chunks whose complete text block fit without partial final-chunk truncation changes FilingGraph N=60 all-hops recall from `26/60 (43.3%)` to **`24/60 (40.0%)`**, still ahead of `matched_nograph` (`22/60 = 36.7%`).

---

## 2. The Strongest Defensible Graph Claim (All 371 Questions)

| Arm (All N=371 Official Test Questions) | All-Hops Recall | Complete-Block Recall | 95% CI (Bootstrap) | Cross-Company | Cross-Year | Intra-Doc |
|---|---:|---:|---|---:|---:|---:|
| `vector_rag` | 55/371 (14.8%) | 54/371 (14.6%) | `[11.3%, 18.6%]` | 2.1% | 15.6% | 18.2% |
| `hybrid_rag` | 74/371 (19.9%) | 73/371 (19.7%) | `[15.6%, 24.3%]` | 6.2% | 21.0% | 23.4% |
| `matched_nograph` (graph OFF) | 143/371 (38.5%) | 137/371 (36.9%) | `[33.7%, 43.1%]` | 25.0% | 45.7% | 33.6% |
| **`filinggraph_evidence` (HydraDB Evidence ON)** | **155/371 (41.8%)** | **150/371 (40.4%)** | **`[36.7%, 46.6%]`** | **25.0%** | **45.2%** | **43.1%** |

Read those numbers precisely:
- Turning **ONLY** HydraDB 2-hop `Evidence` co-entity bridges (`df <= 12`) ON lifts all-hops recall by **+3.2 pts** (**23 wins / 11 losses / 337 ties**; 2,000-draw bootstrap 95% CI **`[+0.3%, +6.5%]`**; exact two-sided McNemar **`p = 0.0576`**). Complete-block-only sensitivity shows the same lift (**150/371 = 40.4%** vs **137/371 = 36.9%**, `+3.5 pts`).
- **The entire net gain comes from `intra_doc` retrieval (+13 hits: `59/137 = 43.1%` vs `46/137 = 33.6%`, `+9.5 pts`, versus `-1` cross-year and `0` cross-company).** That makes structural sense: company/year filters can split `AMT` from `SPG` or `2022` from `2023`, but they are blind when all 3 hops live in different footnotes of the **same** 10-K.

*(Chart source: `results/benchmark_chart.png`, generated directly from `results/eval_results.json` and `results/retrieval_ablation_371.json`.)*

---

## One Fully Sourced Graph-Only Win Over the Matched Control (`intra_doc`, 3-Hop)

In **`qualitative_3hop_intra_doc_type2-00012`** (from `results/retrieval_ablation_371.json`):

> *"How does the divestiture of ATC Australia factor into AMT's broader strategic realignment, particularly in relation to its segment restructuring and the financial impact reflected in the consolidated statements?"*

- **Gold 3-hop evidence (all inside `AMT_10k_2024.pdf`):** `page_6::chunk_1`, `page_92::chunk_1`, and `page_148::chunk_1`.
- **`matched_nograph` (graph OFF):** Retrieved only 1 of 3 gold chunks (`page_92::chunk_1`) and missed both `page_6::chunk_1` and `page_148::chunk_1`.
- **`filinggraph_evidence` (HydraDB Evidence bridges ON, everything else identical):** Followed rare shared canonical entities from `page_92::chunk_1` through HydraDB `Evidence` edges and retrieved **all 3 of 3** gold chunks (`page_92::chunk_1`, `page_6::chunk_1`, and `page_148::chunk_1`).

---

## Three Verbatim Excerpts Where Dense Vector RAG Dropped a Hop (N=60)

*Honest note: All three questions below were also answered correctly by `matched_nograph`; they illustrate why flat dense vector search fails multi-hop filings rather than isolating graph-only lift.*

**1. Cross-company 3-hop (`qualitative_3hop_cross_company_type1-00059` — Vector `wrong`, Hybrid `partial`, FilingGraph `correct`):**
- **Vector RAG verbatim opening (`eval_results.json`):** *"The provided context does not contain the $525.0 million Series 2015-2 Notes figure, nor does it describe AMT pledging subsidiary equity interests as collateral for those notes."* (Retrieved 6 FY2023/FY2024 chunks, missing both FY2022 gold chunks.)
- **FilingGraph verbatim opening (`eval_results.json`):** *"AMT's Series 2015-2 Notes ($525.0 million, issued May 2015 by wholly owned subsidiary GTP Acquisition Partners) are secured by mortgages on substantially all of the 2015 Secured Sites (3,338 sites in FY2024; 3,343 in FY2023; 3,531 in FY2022) and their operating cash flows..."* (Recalled both gold chunks `AMT_10k_2022.pdf::page_117::chunk_1` and `SPG_10k_2022.pdf::page_63::chunk_1`.)

**2. Cross-year 2-hop (`quantitative_2hop_cross_year-00111` — Vector `wrong`, FilingGraph `correct`):**
- **Vector RAG verbatim opening (`eval_results.json`):** *"The provided context does not contain the 2023 figures for acquired above market lease intangibles, so the 2022-to-2023 evolution of that specific line item cannot be determined."* (Vector pulled a non-gold 2023 chunk `SPG_10k_2023.pdf::page_153::chunk_5` plus FY2022 chunks, missing `SPG_10k_2023.pdf::page_103::chunk_4`.)
- **FilingGraph verbatim opening (`eval_results.json`):** *"SPG's acquired above market lease intangibles, net, declined from $10,696 thousand at year-end 2022 to $5,629 thousand at year-end 2023, a decrease of $5,067 thousand (about 47%) [2]."* (Recalled both gold chunks; `0` walked connecting paths recorded on this question.)

**3. Intra-doc 2-hop footnote cascade (`quantitative_2hop_intra_doc-00572` — Vector `wrong`, FilingGraph `correct`):**
- **Vector RAG verbatim opening (`eval_results.json`):** *"The provided 10-K context does not contain any figure for 'perpetual land easement payments' reported by American Tower Corporation (AMT) in cash flows from financing activities..."* (`0/2` gold chunks.)
- **FilingGraph verbatim opening (`eval_results.json`):** *"FY2024: $32.7 million [1] · FY2023: $38.7 million [2] · Total across both periods: $71.4 million ($32.7M + $38.7M)."* (Recalled both `AMT_10k_2024.pdf::page_136::chunk_3` and `chunk_5`, with 6 walked paths.)

---

## Four Graph-Native Capabilities Flat Retrieval Structurally Cannot Do

1. **Issuer-isolated temporal supersession (`contradiction="supersede"` + half-open `as_of` cutoffs):** Querying HydraDB's edge history grouped by `(from_entity, relation_type)` surfaces **62** global changed-target temporal chains across `TEMPORAL_REL_TYPES` — including verified, issuer-qualified bank credit-facility timelines (e.g., `AMT 2021 Multicurrency Credit Facility` `MATURES_ON`: `June 28, 2024` [2021-02-10] -> `June 30, 2025` [2022-12-31] -> `July 1, 2026` [2023-06-29, `$6.0B`] -> `January 28, 2028` [2025-01-28 subsequent event in FY2024 10-K]), with zero future-year source leakage and zero cross-issuer collision between AMT and SPG.
2. **Separated model-supplied evidence vs walked HydraDB paths:** Across the 60-Q eval, `graph.find_path` walked **229** connecting paths across **57/60** questions (`97` single-edge; `33/60` questions with a path fully covered by top-6 retrieved excerpts). The live Dossier explicitly separates model-supplied `[G1..Gn]` triples from walked connecting paths and lets analysts click any edge source chip to open the full SEC 10-K chunk modal (`/api/chunk/{uid}`).
3. **Deterministic pre-generation abstention & graceful degradation:** `/api/query` abstains pre-generation (`abstained: true`, `$0` LLM cost) when grounded evidence is absent, and returns structured HTTP `503` preserving live HydraDB graph paths and filing excerpts if an upstream LLM errors.
4. **Upstream SelfGraph + HydraDB OSS contributions:** Profiling `filinggraph_re_v1` on HydraDB 0.5.0 uncovered an unbounded frontier-hub edge scan in `SelfGraph._traverse()` (prototype measurement: 2,832 rows -> 25 rows, **113x fewer rows / 4.0x faster**). We shipped the full Python + TypeScript fix in **[PR #1453](https://github.com/hydra-db/selfgraph/pull/1453)** (closes [#1407](https://github.com/hydra-db/selfgraph/issues/1407), **MERGED** at `620f449`), plus **[PR #1500](https://github.com/hydra-db/selfgraph/pull/1500)** (merged) and four additional open HydraDB PRs (`#1485`, `#1555`, `#1563`, `#1614`).

---

## Try It Live or Reproduce Every Number

- **Live Demo:** https://filinggraph.vercel.app/
- **Repository:** https://github.com/cipoklean/filinggraph (`make dataset test`, `make eval-ablation`, `make eval`, `make serve`)
- **Merged SelfGraph PR:** https://github.com/hydra-db/selfgraph/pull/1453 (closes https://github.com/hydra-db/selfgraph/issues/1407)
