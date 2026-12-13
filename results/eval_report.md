# FilingGraph Benchmark Report

- Benchmark: **domyn/FinMultiHopQA (official test split, GICS Real Estate sector)**
- Evaluated questions: **60** (n_per_topology=20, seed=42)
- Corpus chunks: 410
- QA model: `DeepSeek-V4.1-Flash` | Judge: `z-ai/glm-5.3` | Embedder: `sentence-transformers/all-MiniLM-L6-v2`
- Generated: 2026-12-13T15:00:15.015180+00:00

## Overall

| Arm | N | Correct | Partial | Wrong | Unscored | Strict Acc | 95% CI | Mean Score | 95% CI | All-Hops Recall | Hop Recall | Mean Cost $ | p50 (s) | p95 (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vector_rag | 60 | 10 | 34 | 16 | 0 | 16.7% | [8.3%, 26.7%] | 45.0% | [37.5%, 52.5%] | 11.7% | 34.4% | 0.00131 | 13.61 | 29.42 |
| hybrid_rag | 60 | 15 | 37 | 8 | 0 | 25.0% | [15.0%, 36.7%] | 55.8% | [48.3%, 63.3%] | 16.7% | 46.1% | 0.00141 | 14.81 | 32.14 |
| filinggraph | 60 | 28 | 30 | 2 | 0 | 46.7% | [33.3%, 60.0%] | 71.7% | [64.2%, 78.3%] | 35.0% | 62.2% | 0.00163 | 20.74 | 47.85 |

## By Topology

| Arm | Topology | n | Strict Acc | Mean Score | All-Hops Recall | Hop Recall | Mean Cost $ | Mean Latency (s) |
|---|---|---|---|---|---|---|---|---|
| vector_rag | cross_company | 20 | 5.0% | 42.5% | 0.0% | 27.5% | 0.00142 | 12.73 |
| vector_rag | cross_year | 20 | 5.0% | 32.5% | 0.0% | 24.2% | 0.00125 | 18.22 |
| vector_rag | intra_doc | 20 | 40.0% | 60.0% | 35.0% | 51.7% | 0.00126 | 15.73 |
| hybrid_rag | cross_company | 20 | 20.0% | 57.5% | 5.0% | 42.5% | 0.00135 | 17.72 |
| hybrid_rag | cross_year | 20 | 10.0% | 40.0% | 5.0% | 33.3% | 0.00145 | 16.43 |
| hybrid_rag | intra_doc | 20 | 45.0% | 70.0% | 40.0% | 62.5% | 0.00143 | 17.67 |
| filinggraph | cross_company | 20 | 35.0% | 65.0% | 15.0% | 51.7% | 0.00172 | 26.78 |
| filinggraph | cross_year | 20 | 60.0% | 77.5% | 45.0% | 69.2% | 0.00155 | 24.13 |
| filinggraph | intra_doc | 20 | 45.0% | 72.5% | 45.0% | 65.8% | 0.00161 | 23.20 |

## By Hop Count

| Arm | Hops | n | Strict Acc | Mean Score | All-Hops Recall |
|---|---|---|---|---|---|
| vector_rag | 2_hop | 30 | 23.3% | 48.3% | 20.0% |
| vector_rag | 3_hop | 30 | 10.0% | 41.7% | 3.3% |
| hybrid_rag | 2_hop | 30 | 33.3% | 61.7% | 23.3% |
| hybrid_rag | 3_hop | 30 | 16.7% | 50.0% | 10.0% |
| filinggraph | 2_hop | 30 | 53.3% | 75.0% | 43.3% |
| filinggraph | 3_hop | 30 | 40.0% | 68.3% | 26.7% |

## Paired Comparison

- **filinggraph_vs_vector_rag**: better=30 worse=3 tied=27 | strict acc diff=30.0% CI=[0.1833, 0.4333] | score diff=26.7% CI=[0.175, 0.3583]
- **filinggraph_vs_hybrid_rag**: better=18 worse=5 tied=37 | strict acc diff=21.7% CI=[0.0833, 0.35] | score diff=15.8% CI=[0.0667, 0.2583]

