# FilingGraph — Go-to-Market

> Multi-hop SEC 10-K diligence for buy-side credit and REIT analysts: a
> versioned knowledge graph in HydraDB that traces multi-year term amendments,
> peer covenant links, and footnote cascades with walked relation paths and
> exact filing-page citations.

---

## 1. Primary ICP Wedge (Who Needs This Now)

**Primary Beachhead: Buy-Side REIT & High-Yield Credit Analysts (5–30 person credit / special-situations / real-asset funds)**

- **Urgent trigger:** Quarterly earnings, debt refinancing announcements, and
  investment-committee reviews where a missed maturity extension, collateral
  pledge, or changed covenant ceiling directly alters credit-spread pricing or
  sizing.
- **Daily pain:** Covering 15–40 issuers across 3+ fiscal years of 250–350 page
  Form 10-Ks means analysts spend hours manually diffing debt footnotes, credit
  facility amendments, and peer REIT distribution/leverage disclosures — and
  every committee memo must survive partner sign-off with exact filing-page
  citations.
- **Why this wedge first:** REIT and leveraged-credit filings are dense with
  recurring named instruments (`2021 Multicurrency Credit Facility`, `Series
  2015-2 Notes`), numerical maturities/capacities that amend year over year, and
  tight peer comparability (e.g., AMT vs SPG REIT qualification and liquidity
  rules). That exact structure maps cleanly onto a versioned knowledge graph.

**Secondary Expansion: Corporate M&A, Restructuring & Legal-Finance Diligence Desks**

- Map subsidiary guarantees, JV financing, divestiture cascades, and superseded
  risk-factor disclosures across multiple issuers during a 2–6 week deal sprint.
- Require strict single-tenant VPC isolation and audit-ready citation trails.

---

## 2. Competitive Positioning Matrix

Analysts already pay $20k–$35k+/seat/yr for incumbent terminals and search tools.
FilingGraph does not replace market-data feeds; it replaces the manual multi-year
footnote cross-referencing and diffing step that flat search tools still miss:

| Capability | Bloomberg Terminal | AlphaSense | Hebbia | Generic Vector RAG | **FilingGraph (HydraDB + SelfGraph)** |
|---|---|---|---|---|---|
| Multi-year term supersession (`2022 -> 2023 -> 2024` diff) | Manual filing compare | Keyword / doc-diff alerts | Multi-doc matrix (no versioned graph) | Flat chunks overwrite or collide | **Native `contradiction="supersede"` + `(entity, relation)` version chains (205 changed-target chains verified)** |
| Point-in-time committee audit (`as_of="2022-12-31"`) | Manual historical PDF lookup | Manual date filter | Manual date filter | Re-filter chunks (no edge validity) | **Native HydraDB `as_of` temporal graph reads** |
| Explicit multi-hop entity path across footnotes & peers | None | None | LLM synthesis across cells | Cosine similarity drops 2nd hop (`0.0%` cross-year/cross-company recall) | **Live `graph.find_path` + 2-hop HydraDB `Evidence` bridges (`41.8%` vs `14.8%` Vector on N=371)** |
| Verifiable per-edge filing-page citation | Manual | Passage highlight | Cell citation | Chunk list (no relation provenance) | **Every walked graph edge cites its exact `source_file::page_id::chunk_id`** |
| Pre-generation abstention when evidence is absent | N/A | N/A | Prompt-only | Frequently hallucinates or pads | **Deterministic unanswerable gate before calling QA LLM** |
| Private VPC / zero-egress deployment | Vendor cloud | Vendor cloud | Managed cloud / enterprise | Self-hostable | **Single Docker HydraDB node + OpenAI-compatible `LLM_BASE_URL` (vLLM / private endpoint)** |

---

## 3. Verified Proof of Pain (`make eval`)

On the official `domyn/FinMultiHopQA` Real Estate test split (410 raw SEC 10-K
chunks, identical embedder and `DeepSeek-V4.1-Flash` QA LLM, independent
`z-ai/glm-5.3` judge):

- **Fair Dense Vector RAG fails multi-hop diligence:** **16.7% strict accuracy**
  and **11.7% all-hops recall** on N=60 (`0.0%` all-hops recall on both
  `cross_company` and `cross_year`; `14.8%` across all 371 questions).
- **Hybrid BM25+Dense RAG still misses >80% of multi-hop sets:** **26.7% strict
  accuracy** and **16.7% all-hops recall** on N=60 (`20.0%` across all 371
  questions).
- **FilingGraph delivers +31.7 pts over Vector RAG and beats a matched non-graph
  control on deterministic retrieval:**
  - N=60 QA: **48.3% strict accuracy** (`+31.7 pts` vs Vector, 95% CI
    `[+20.0%, +45.0%]`; `+21.7 pts` vs Hybrid, 95% CI `[+10.0%, +35.0%]`),
    **43.3% all-hops recall**, **3/60** wrong answers (down from 14/60), at
    **$0.00119/question**.
  - N=371 matched ablation (identical dense+BM25+company/year metadata+quotas,
    graph ON vs OFF): **41.8% (155/371) vs 38.5% (143/371)** (`+3.2 pts`,
    23 wins / 11 losses, 95% CI `[+0.3%, +6.5%]` excluding zero), led by
    **+9.5 pts on `intra_doc` footnote cascades** (`43.1% vs 33.6%`).
  - **Graph-native capabilities flat RAG cannot replicate:** 229 live
    `find_path` chains across 57/60 questions, 205 changed-target temporal
    supersessions in HydraDB, `as_of` snapshots, and zero-LLM abstention.

---

## 4. Proposed Pricing & Analyst-Time ROI Math

*No signed customers or revenue are claimed — all figures below are a proposed
commercial pricing model for diligence desks.*

| Tier | Proposed Pricing | Included Scope | Target Buyer |
|---|---|---|---|
| **Desk** | **$2,500 / desk / month** (up to 5 seats; $30k/yr) | Hosted single-tenant HydraDB, 1 GICS sector EDGAR feed (10-K/10-Q/8-K), `as_of` snapshots, dossier export | Boutiques, REIT & HY credit funds |
| **Deal** | **$15,000 / deal** (90-day engagement) | Scoped multi-issuer diligence graph + private credit agreement / indenture ingestion | M&A, restructuring, special-situations sprints |
| **Enterprise VPC** | **$75,000+ / year** | Self-hosted HydraDB cluster + customer VPC LLM inference (`vLLM` / Azure Private Endpoint), SSO, audit log, custom ontology | Large asset managers, banks, legal-finance teams |

**Illustrative Buyer ROI (Desk Tier):**
- A buy-side credit analyst costs ~$200–$300/hr fully loaded.
- Saving **3 hours/analyst/week** on cross-year covenant/maturity diffs and peer
  footnote verification across a 4-analyst credit desk saves **~600
  analyst-hours/year** (`$120k–$180k/yr` of analyst capacity) against a
  `$30k/yr` Desk subscription (**4x–6x capacity ROI**), while cutting committee
  citation-error risk.
- Variable ingestion cost is negligible: ingesting 275 SEC 10-K excerpts in our
  recorded resume pass cost **$0.3936** (`~$0.59` extrapolated for a fresh
  410-chunk sector corpus) and live query QA cost averaged **$0.00119/query**.

---

## 5. Deployment & Inference Architecture Boundary

To avoid any ambiguity between hackathon evaluation and enterprise security:

| Environment | Graph Storage | LLM Inference | Filing Data Egress |
|---|---|---|---|
| **Hackathon Demo & `make eval`** | Local Docker HydraDB v0.5.0 (`deploy/docker-compose.yml`) | OpenAI-compatible cloud APIs (`DeepSeek-V4.1-Flash` QA, `z-ai/glm-5.3` judge) | Public SEC 10-K test excerpts sent to configured API |
| **Enterprise Private VPC** | Customer-hosted HydraDB cluster inside VPC | Customer-hosted OpenAI-compatible endpoint (`vLLM`, `Ollama`, AWS Bedrock/Azure Private Link) via the exact same `LLM_BASE_URL` env var | **Zero — no filing or deal-room text leaves the customer VPC** |

---

## 6. Data & Licensing Boundary

- **Benchmark evaluation data:** `domyn/FinMultiHopQA` is licensed under
  **CC-BY-NC-4.0** (non-commercial). FilingGraph uses it **strictly for open,
  reproducible offline benchmarking (`make eval`)** and never redistributes it
  inside any commercial product or model weights.
- **Commercial production data:** Commercial Desk, Deal, and Enterprise VPC
  deployments ingest **public-domain SEC EDGAR filings** (10-K, 10-Q, 8-K) and
  **customer-owned private documents** (credit agreements, bond indentures,
  virtual data room PDFs) through SelfGraph's `insert.text` pipeline.

---

## 7. Wedge -> Distribution -> Expansion

1. **Open-source proof wedge:** Publish the reproducible 4-arm `make eval`
   harness (including the matched non-graph control and full 371-Q ablation) so
   quant-minded analysts and fund CTOs can verify every claim locally in 5
   minutes.
2. **Sector pilot (REIT & HY Credit):** Onboard 3–5 design-partner credit desks
   with automated EDGAR ingestion across their existing 25-issuer watchlist and
   exportable credit-committee citation packets.
3. **Document & sector expansion:** Extend from 10-Ks to 10-Q/8-K filings,
   credit agreements, and bond indentures across all 11 GICS sectors — every new
   filing appends temporal relations and supersessions into the same HydraDB
   graph.
