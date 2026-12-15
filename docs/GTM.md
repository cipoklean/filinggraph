# FilingGraph — Go-to-Market Memo

## 1. Ideal Customer Profile (ICP) & Wedge

**Primary Beachhead: Buy-Side REIT & High-Yield Credit Analysts (5-30 person credit / special-situations / real-asset funds)**

Why this exact buyer first — not generic "enterprise finance":

- **High cost of dropped hops:** Credit committees reject memos that miss a cross-referenced debt footnote, a subsidiary collateral pledge, or a prior-year credit-facility maturity extension. Unlike retail research, a single missed covenant or maturity date can misprice a bond or credit line by 50-200 bps.
- **Repeated multi-year filing diffs on the same issuers:** REIT and high-yield credit analysts cover concentrated watchlists (15-40 issuers) across consecutive 10-Ks, 10-Qs, and 8-Ks where recurring named instruments (`2021 Multicurrency Credit Facility`, `2021 Credit Facility`, `Series 2015-2 Notes`) are amended year after year.
- **Faster procurement than bulge-bracket banks:** Independent credit funds and boutique diligence desks can run a paid 4-week watchlist pilot without a 12-month enterprise compliance cycle.

---

## 2. Competitive Matrix (Including In-House Matched Retrieval)

| Capability | Manual Analyst (Ctrl+F / EDGAR) | Bloomberg / BamSEC / Koyfin | AlphaSense / Hebbia / Perplexity Enterprise | Generic Vector / Hybrid RAG | In-House Metadata + Hybrid Control (`matched_nograph`) | **FilingGraph (HydraDB + SelfGraph)** |
|---|---|---|---|---|---|---|
| Cross-company multi-hop synthesis | Slow (30-60 min/query) | Single-filing search / tables | Strong doc search, flat retrieval | Fails (**5.0% strict**, **0.0% all-hops**) | Strong (**50.0% strict** on N=60) | **45.0% strict / 25.0% all-hops** + walked paths & full chunk audit |
| Intra-document footnote cascade retrieval (N=371) | Manual footnote chasing | Keyword / table links | Chunk-similarity ranking | 18.2% (vector) / 23.4% (hybrid) | 33.6% (46/137) | **43.1% (59/137, +9.5 pts via HydraDB Evidence bridges)** |
| Multi-year term supersession (`2022 -> 2023 -> 2024` diff) | Manual filing compare | Doc-diff / keyword alerts | Multi-doc matrix (no versioned graph) | Flat chunks overwrite or collide | Cannot track relation versions | **Native `contradiction="supersede"` + issuer-qualified `(entity, relation)` version chains** |
| Point-in-time `as_of` cutoff snapshots | Manual historical lookup | Historical filing archive | Not relation-versioned | Not supported | Not supported | **Half-open `[event_time, invalidated_at)` cutoff queries (`as_of=2022-12-31`, `2023-12-31`)** |
| Explicit pre-generation abstention | N/A | N/A | Often hallucinates or hedges | Frequently hallucinates | Not graph-verified | **Zero-LLM abstention when evidence/anchors are missing** |
| Auditable evidence trail | Manual page bookmarks | Page highlight | Snippet citations | Unconnected chunk list | Unconnected chunk list | **Separated model-supplied `[G1..Gn]` edges vs walked `find_path` chains + full chunk modal** |

---

## 3. Verified Proof Points & Honest Boundaries

All numbers below come directly from committed benchmark artifacts ([results/eval_results.json](../results/eval_results.json), [results/retrieval_ablation_371.json](../results/retrieval_ablation_371.json), [results/eval_report.md](../results/eval_report.md)) on the official **domyn/FinMultiHopQA** Real Estate test split (**410** benchmark-selected SEC 10-K excerpts across 13 filings, 403 from AMT and SPG; **not** full-document EDGAR retrieval):

- **vs Dense Vector RAG (N=60):** **48.3% vs 16.7% strict accuracy** (**+31.7 pts**, 95% CI `[+20.0%, +45.0%]`, 20 strict wins / 1 loss, 28 soft wins / 2 losses), **43.3% vs 11.7% all-hops recall**, **3/60 vs 14/60** wrong answers, at **$0.00118/question** (vs `$0.00132`).
- **vs Hybrid BM25+Dense RAG (N=60):** **48.3% vs 26.7% strict accuracy** (**+21.7 pts**, 95% CI `[+10.0%, +35.0%]`, 15 strict wins / 2 losses).
- **vs Matched Non-Graph Control (`graph_mode="none"`):**
  - On N=60 LLM QA, `filinggraph` (`48.3%` strict, `71.7%` score, `3/60` wrong) and `matched_nograph` (`53.3%` strict, `72.5%` score, `5/60` wrong) are statistically inconclusive (`-5.0 pts` strict, CI `[-15.0%, +3.3%]`). We do **not** claim QA superiority over the matched control on N=60.
  - On deterministic retrieval across all **371** official test questions (zero LLM variance), turning only HydraDB `Evidence` co-entity bridges ON improves all-hops recall from **143/371 (38.5%)** to **155/371 (41.8%)** (**23 wins / 11 losses**, **+3.2 pts**, 2,000-draw bootstrap 95% CI `[+0.3%, +6.5%]`, exact two-sided McNemar `p = 0.0576`; complete-block-only sensitivity **150/371 = 40.4%** vs **137/371 = 36.9%**), driven by **+9.5 pts on `intra_doc` footnotes** (`43.1% vs 33.6%`).
- **Graph-native capabilities flat retrieval cannot replicate:** **62** global changed-target temporal chains across `TEMPORAL_REL_TYPES` in HydraDB (including **5** verified issuer-qualified AMT/SPG bank credit-facility chains), issuer-isolated `as_of` cutoff snapshots, walked `find_path` chains across 57/60 questions, and pre-generation abstention.

---

## 4. Pilot Validation Plan & Illustrative Commercial Pricing

*No signed customers, revenue, or validated willingness-to-pay are claimed. All commercial tiers below are proposed targets to be validated through a structured paid pilot.*

### Step 1: Paid 4-Week Watchlist Pilot (Before Scaling Pricing)

- **Scope:** Ingest 15-25 public-domain SEC EDGAR issuers from a partner REIT/HY credit desk's actual watchlist (FY2022-FY2025 10-K/10-Q/8-K filings) into a dedicated HydraDB namespace.
- **Measured success criteria (replacing hypothetical ROI):**
  1. Timed credit-committee packet preparation (minutes per issuer diff vs the desk's incumbent workflow on BamSEC / Koyfin / Perplexity Enterprise and vs our in-house `matched_nograph` baseline).
  2. Citation correction rate (% of analyst-checked claims requiring manual page lookup or correction).
  3. Explicit conversion / renewal intent at the end of week 4.

### Step 2: Proposed Commercial Tiers (Post-Pilot)

| Tier | Proposed Pricing | Planned Scope | Target Buyer |
|---|---|---|---|
| **Desk** | **$2,500 / desk / month** (up to 5 seats; $30,000/yr) | Hosted single-tenant HydraDB, 1 GICS sector EDGAR feed, `as_of` snapshots, dossier export | Boutiques, REIT & HY credit funds |
| **Deal** | **$15,000 / deal** (90-day engagement) | Scoped multi-issuer diligence graph + private credit agreement / indenture ingestion | M&A, restructuring, special-situations sprints |
| **Enterprise VPC** | **$75,000+ / year** | Self-hosted HydraDB cluster + customer VPC LLM inference, SSO, audit log, custom ontology | Large asset managers, banks, legal-finance teams |

**Illustrative Desk-Tier Capacity Math (Not Demonstrated Cash Savings):**
- Under illustrative assumptions (4 analysts, `$200-$300/hr` loaded cost, 3 hrs/analyst/week saved), a desk frees **~600 analyst-hours/year** (`$120,000-$180,000/yr` gross capacity) against a `$30,000/yr` subscription.
- Break-even against `$30,000/yr` under those assumptions is roughly **0.5-0.75 hours per analyst per week**; whether analysts actually realize that time recovery is what the 4-week paid pilot must measure.
- Observed unit compute cost is tiny: ingesting 275 excerpts in our recorded resume pass cost **$0.3936** (`6,306.5s`; `~$0.59` extrapolated for 410 chunks), and benchmark QA cost averaged **$0.00118/query** (`~$0.0006/query` on Twigpine `deepseek/deepseek-v4.1-flash`).

---

## 5. Shipped Today vs Planned Architecture Boundary

To avoid confusing hackathon capabilities with planned commercial features:

| Capability | Status Today (Shipped) | Planned (Commercial Roadmap) |
|---|---|---|
| Graph storage & temporal versioning | **Shipped:** Docker HydraDB v0.5.0 (`deploy/docker-compose.yml`), SelfGraph 10-type ontology, issuer-qualified credit-facility temporal chains, half-open `as_of` cutoff queries | Managed multi-tenant / VPC HydraDB clusters with automated backup & WAL retention |
| Filing ingestion | **Shipped:** Resumable fail-closed CLI ingestion (`make ingest`) over JSONL excerpts (~1.5-2 hrs for 410 chunks) | Automated SEC EDGAR 10-K/10-Q/8-K polling, full-filing chunking, and private PDF/indenture ingestion |
| Query, provenance & workbench UI | **Shipped:** Live FastAPI + Vercel Dossier (`https://filinggraph.vercel.app/`), separated supplied vs walked paths, AMT/SPG timeline chips, Vector comparison toggle, full chunk modal, per-IP rate limiting & cache | Multi-user RBAC/SSO, committee PDF/Word export, saved watchlists & alert digests |
| LLM inference & data egress | **Shipped:** Cloud OpenAI-compatible endpoints (`DeepSeek-V4.1-Flash` + `qwen/qwen3.8-flash` fallback, `z-ai/glm-5.3` judge) over public SEC 10-K benchmark excerpts | Customer-hosted private VPC inference (`vLLM` / Azure Private Link / Bedrock) via the same `LLM_BASE_URL` interface so private deal-room documents never leave the customer VPC |

---

## 6. Data & Licensing Boundary

- **Hackathon benchmark AND public demo data:** Both offline benchmarking (`make eval`, `make eval-ablation`) and the public hackathon demo (`https://filinggraph.vercel.app/`) run on 410 SEC 10-K excerpts from `domyn/FinMultiHopQA`, which is licensed under **CC-BY-NC-4.0** (non-commercial). These files under `data/` are excluded from FilingGraph's MIT code license and are never redistributed in commercial products.
- **Commercial production data:** Paid pilots and commercial deployments must ingest directly from **public-domain SEC EDGAR filings** (10-K, 10-Q, 8-K, subject to SEC EDGAR fair-access rules) and **customer-owned documents** (credit agreements, bond indentures, virtual data room PDFs) after standard commercial data-rights review.

---

## 7. Distribution & Verification Wedge

1. **Fast local verification wedge:** Anyone can validate the dataset and run all 42 offline tests (`make dataset test`) in ~12 seconds, or reproduce the full 371-question deterministic retrieval ablation (`make eval-ablation`) in ~25 seconds against a populated HydraDB node. Full fresh 410-chunk LLM graph ingestion takes ~1.5-2 hours (`6,306.5s` recorded for the 275-chunk resume pass).
2. **Design-partner credit-desk pilots:** Convert inbound interest from credit analysts and open-source benchmark readers into 3-5 paid 4-week watchlist pilots evaluated on real committee memos.
3. **Document & sector expansion:** Extend from REIT 10-Ks to 10-Q/8-K filings, credit agreements, and indentures across high-yield sectors, appending new temporal relation versions into the same HydraDB graph.
