# Vector RAG missed 95% of cross-year and cross-company SEC 10-K questions. Here is what fixed it.

Every AI finance demo looks impressive on a single-page retrieval query: *"What was revenue in 2024?"*

Ask a real diligence question — how a credit facility's maturity shifted between the FY2022 and FY2023 10-Ks, or how one REIT's 90% distribution requirement compares to a peer's leverage — and flat chunk retrieval falls apart.

For the HydraDB **Prove It** hackathon, I built **FilingGraph** on **HydraDB** + **SelfGraph**, evaluated it honestly on the official test split of **domyn/FinMultiHopQA** (real SEC Form 10-K filings, FY2022–FY2024), and forced every arm to compete on the exact same text, same embedder, same top-k budget, and same QA LLM.

---

## The Setup (Zero Leakage, Fair Baselines)

- **Corpus:** 410 unique raw SEC 10-K excerpts across FY2022 (129), FY2023 (140), and FY2024 (141). All dataset graph/hop labels were stripped before ingestion.
- **Official test slice:** 60 stratified questions (`seed=42`, 20 `cross_company`, 20 `cross_year`, 20 `intra_doc`; 30 2-hop and 30 3-hop).
- **Three arms on identical text (`top_k=6`, `max_context_chars=30,000`, `all-MiniLM-L6-v2`):**
  1. `vector_rag` — dense cosine retrieval
  2. `hybrid_rag` — dense + BM25 hybrid ablation (no graph)
  3. `filinggraph` — SelfGraph chronological ingestion (`FY22 -> FY23 -> FY24`, `event_time`, `contradiction="supersede"`) into HydraDB v0.5+ (3,685 entities, 4,463 typed relations, 410/410 sources, $0.39 total ingestion cost)
- **Models:** Same `DeepSeek-V4.1-Flash` QA model for all three arms; independent cross-family judge (`z-ai/glm-5.3`, 0/180 unscored).
- **Reproducibility:** One command (`make eval`) regenerates every number, JSON trace, Markdown report, and chart.

---

## The Numbers (`make eval`)

| Arm | Strict Acc | Mean Score | All-Hops Recall | Wrong Answers | Cost / Q | p50 Latency |
|---|---:|---:|---:|---:|---:|---:|
| Dense Vector RAG | 16.7% | 45.0% | 11.7% | 16 / 60 | $0.00131 | 13.61s |
| Hybrid BM25 + Dense | 25.0% | 55.8% | 16.7% | 8 / 60 | $0.00141 | 14.81s |
| **FilingGraph (HydraDB + SelfGraph)** | **46.7%** | **71.7%** | **35.0%** | **2 / 60** | **$0.00163** | **20.74s** |

Look at where the margin comes from:

- **Cross-year (n=20):** Vector RAG **5.0%** → Hybrid **10.0%** → **FilingGraph 60.0%** (**+55.0 pts**, 12x)
- **Cross-company (n=20):** Vector RAG **5.0%** → Hybrid **20.0%** → **FilingGraph 35.0%** (**+30.0 pts**, 7x)
- **3-hop questions (n=30):** Vector RAG **10.0%** → Hybrid **16.7%** → **FilingGraph 40.0%** (**+30.0 pts**, 4x)
- **Paired significance:** **30 wins vs 3 losses** against Vector RAG (`+30.0%`, 95% bootstrap CI `[+18.3%, +43.3%]`) and **18 wins vs 5 losses** against Hybrid RAG (`+21.7%`, 95% CI `[+8.3%, +35.0%]`).
- **Incremental QA cost:** `+$0.00032` per question over Vector RAG.

*(Attach `results/benchmark_chart.png` here.)*

---

## Three Real Failures Vector RAG Couldn't Solve

**1. Cross-company 2-hop (both Vector and Hybrid failed):**
*"What is the combined total NRSF (in thousands) of data centers in Denver, CO, operated by AMT, and the total GLA of Cherry Creek Shopping Center in Denver, CO, in which SPG holds a 44.0% ownership interest?"*
- **Vector RAG (`wrong`):** Found AMT's 38k NRSF (`AMT_10k_2024::page_32::chunk_4`), missed SPG's property schedule, and refused to total them.
- **FilingGraph (`correct`, 2/2 hops):** Walked HydraDB entities across both issuers, pulled `SPG_10k_2024::page_41::chunk_2` (1,244,146 GLA), and returned the exact gold total (`1,282,146`).

**2. Cross-year 3-hop (both Vector and Hybrid failed):**
*"How did the net book value of AMT's acquired licenses and other intangibles change from 2022 to 2024?"*
- **Vector RAG (`wrong`):** Missed both the FY2022 and FY2024 intangible footnotes and refused.
- **FilingGraph (`correct`, 2/2 hops):** Followed HydraDB's cross-year entity bridge from `AMT_10k_2022::page_103::chunk_2` (`$1,758.7M`) to `AMT_10k_2024::page_106::chunk_4` (`$1,119.0M -> $926.4M`, ~47% decline as accumulated amortization rose from `$49.2M` to `$480.4M`).

**3. Three-year trajectory (both Vector and Hybrid failed):**
*"How did AMT's 'Other miscellaneous current assets' evolve from 2022 ($80.6M) to 2023 ($347.6M), and then to 2024 ($126.0M)?"*
- **Vector RAG (`wrong`, 0/3 hops):** Pulled unrelated 2024 cash-flow and tax chunks.
- **FilingGraph (`correct`, 3/3 hops):** Recovered all three exact balance-sheet footnotes across three separate annual filings (`AMT_10k_2022::page_98`, `AMT_10k_2023::page_98`, `AMT_10k_2024::page_101`).

---

## What the Graph Actually Did That Vectors Can't

1. **Temporal supersession (`event_time` + `contradiction="supersede"`):** Ingesting FY22 → FY23 → FY24 in order lets HydraDB mark older `MATURES_ON` and `HAS_CAPACITY` terms as `SUPERSEDED` while keeping `as_of` point-in-time queries intact (118 superseded edges surfaced during the 60-question run).
2. **Shortest-path bridging (`graph.find_path`):** 229 connecting paths walked live across HydraDB during the eval — explicitly linking issuers, instruments, risks, and regulations instead of relying on bag-of-chunks cosine overlap.
3. **2-hop HydraDB Evidence bridges:** Following rare extracted entities (`df <= 18`) from a high-confidence seed excerpt directly to its twin disclosure in another fiscal year, another issuer's filing, or a footnote table in the same 10-K.
4. **Bonus OSS finding on SelfGraph + HydraDB ([hydra-db/selfgraph#1407](https://github.com/hydra-db/selfgraph/issues/1407)):** While profiling our 3,685-entity SEC 10-K graph, we found that `SelfGraph._traverse()` fetches all outgoing edges of reached hub entities (`company:amt`, `company:spg` — 2,832 rows across 7 skip-paged queries) before discarding 97.4% of them in `_within()`. Restricting the induced-edge lookup to `from_in=missing, to_in=missing` returned the exact same 49 edges in 1 query and 25 rows (113x fewer rows, 4x faster on HydraDB 0.5.0).

---

## Why Analysts Would Pay for This

Credit, high-yield, REIT, and M&A diligence teams do not want a chatbot that paraphrases one chunk. They want an audit-ready **Diligence Dossier**: the answer, the exact traversed relation chain, the muted prior-year disclosure that got superseded, and the clickable 10-K page citation — runnable inside a private HydraDB VPC.

Clone the repo and rerun every number yourself:

**Repo:** https://github.com/cipoklean/filinggraph

```bash
git clone https://github.com/cipoklean/filinggraph.git
cd filinggraph
make up && make ingest && make eval && make serve
```
