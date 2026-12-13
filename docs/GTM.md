# FilingGraph — Go-to-Market

> Multi-hop SEC 10-K diligence for analysts: a versioned knowledge graph in
> HydraDB that answers cross-company and cross-year questions with the exact
> relation path and filing page — instead of a dense-retrieval guess.

## Buyer personas

**1. Buy-Side Credit / High-Yield & REIT Analysts**

- Read 10-Ks across 3+ fiscal years to track covenant terms, credit-facility
  maturities, borrowing capacity, leverage and liquidity disclosures.
- For REIT coverage (e.g. AMT, SPG), monitor the 90% taxable-income
  distribution requirement, TRS usage, and how distribution obligations
  constrain reinvestment vs. peers.
- Today they diff ~300-page filings by hand. FilingGraph gives them an
  `as_of` committee snapshot: what the disclosure said *then*, what it says
  *now*, and which relations were superseded — every claim cited to
  `10-K page → chunk`.

**2. Corporate M&A & Risk Diligence Desks**

- Map subsidiary, joint-venture, divestiture and guarantee cascades across
  multiple issuers' filings before a deal or committee review.
- Need audit-ready answers: not "the model said so" but the relation chain
  (`AMT → ISSUES_INSTRUMENT → 2021 Credit Facility → HAS_CAPACITY → $6.0B`)
  plus the page it came from.
- Run inside a private HydraDB deployment — filings never leave their VPC.

## Pain & cost of the status quo

- **Manual diffing.** A diligence pass over 3 fiscal years × peer issuers is
  days of analyst time per question; superseded terms (a maturity moved from
  2025 to 2026) are exactly the facts that get missed.
- **Dense retrieval fails the hard questions.** On the official FinMultiHopQA
  test split (N=60, GICS Real Estate, `make eval`), a fair vector-RAG baseline
  scored **16.7% strict accuracy** with **0.0% all-hops recall on both
  cross-company and cross-year questions** — the retriever pulls one hop and
  drops the other, so the answer can only ever be half-right. A BM25+dense
  hybrid improves to **25.0% strict accuracy** (16.7% all-hops) but stays near
  zero cross-topology (20.0% / 10.0% strict on cross-company / cross-year).
- **The graph arm clears the bar.** On the same run FilingGraph scored
  **46.7% strict accuracy** (28/60, 71.7% mean score, 35.0% all-hops recall),
  including **60.0% vs 5.0% on cross-year** and **35.0% vs 5.0% on
  cross-company** strict accuracy — **30 wins / 3 losses** paired against
  vector RAG (+30.0% strict accuracy, 95% CI [+18.3%, +43.3%]).
- **Flat chunks have no memory of change.** Vector stores return text;
  they cannot say which 2022 statement the 2023 filing replaced.

## Pricing & packaging (proposed model)

*No signed customers or revenue are claimed — this is the proposed model.*

| Tier | Shape | Fit |
|---|---|---|
| Desk | per-desk SaaS subscription, hosted HydraDB | single credit/REIT analyst teams |
| Deal | per-deal diligence license | M&A and risk desks, scoped engagements |
| Private | HydraDB cluster in customer VPC + support | regulated shops, bank diligence teams |

## Wedge → expansion

1. **Wedge:** free, reproducible open-source benchmark — `make eval` runs the
   official FinMultiHopQA split (vector, hybrid, graph arms) and emits a
   report + chart. The graph arm wins where dense retrieval is structurally
   blind, and every win is citable.
2. **Product proof:** the single-sector 10-K diligence dossier (this app) —
   live query, graph path, fiscal-year diff, page citation.
3. **Expand:** all 11 GICS sectors × EDGAR coverage; then 10-Q/8-K feeds,
   credit agreements and indentures as additional SelfGraph sources — every
   new document type lands as more temporal relations in the same graph.
