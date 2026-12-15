# FilingGraph Benchmark Report

- Benchmark: **domyn/FinMultiHopQA (official test split, GICS Real Estate sector)**
- Evaluated questions: **60** (n_per_topology=20, seed=42)
- Corpus chunks: 410
- QA model: `DeepSeek-V4.1-Flash` | Judge: `z-ai/glm-5.3` | Embedder: `sentence-transformers/all-MiniLM-L6-v2`
- Generated: 2026-12-13T19:33:11.933435+00:00

## Overall

| Arm | N | Correct | Partial | Wrong | Unscored | Strict Acc | 95% CI | Mean Score | 95% CI | All-Hops Recall | Hop Recall | Mean Cost $ | p50 (s) | p95 (s) | Med Retrieval (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vector_rag | 60 | 10 | 36 | 14 | 0 | 16.7% | [8.3%, 26.7%] | 46.7% | [39.2%, 54.2%] | 11.7% | 34.4% | 0.00132 | 9.85 | 36.68 | 0.04 |
| hybrid_rag | 60 | 16 | 37 | 7 | 0 | 26.7% | [16.7%, 38.3%] | 57.5% | [50.0%, 65.8%] | 16.7% | 46.1% | 0.00153 | 13.29 | 36.91 | 0.05 |
| matched_nograph | 60 | 32 | 23 | 5 | 0 | 53.3% | [41.7%, 66.7%] | 72.5% | [65.0%, 80.8%] | 36.7% | 67.5% | 0.00132 | 14.24 | 39.25 | 0.05 |
| filinggraph | 60 | 29 | 28 | 3 | 0 | 48.3% | [36.7%, 60.0%] | 71.7% | [64.2%, 79.2%] | 43.3% | 69.7% | 0.00118 | 15.49 | 37.50 | 3.17 |

## By Topology

| Arm | Topology | n | Strict Acc | Mean Score | All-Hops Recall | Hop Recall | Mean Cost $ | Mean Latency (s) |
|---|---|---|---|---|---|---|---|---|
| vector_rag | cross_company | 20 | 5.0% | 42.5% | 0.0% | 27.5% | 0.00144 | 20.63 |
| vector_rag | cross_year | 20 | 10.0% | 40.0% | 0.0% | 24.2% | 0.00129 | 10.27 |
| vector_rag | intra_doc | 20 | 35.0% | 57.5% | 35.0% | 51.7% | 0.00122 | 15.30 |
| hybrid_rag | cross_company | 20 | 25.0% | 60.0% | 5.0% | 42.5% | 0.00161 | 23.88 |
| hybrid_rag | cross_year | 20 | 10.0% | 42.5% | 5.0% | 33.3% | 0.00155 | 13.14 |
| hybrid_rag | intra_doc | 20 | 45.0% | 70.0% | 40.0% | 62.5% | 0.00144 | 14.69 |
| matched_nograph | cross_company | 20 | 50.0% | 72.5% | 20.0% | 57.5% | 0.00148 | 21.39 |
| matched_nograph | cross_year | 20 | 45.0% | 65.0% | 45.0% | 69.2% | 0.00100 | 19.45 |
| matched_nograph | intra_doc | 20 | 65.0% | 80.0% | 45.0% | 75.8% | 0.00147 | 11.73 |
| filinggraph | cross_company | 20 | 45.0% | 70.0% | 25.0% | 60.8% | 0.00134 | 18.05 |
| filinggraph | cross_year | 20 | 50.0% | 70.0% | 50.0% | 71.7% | 0.00091 | 15.95 |
| filinggraph | intra_doc | 20 | 50.0% | 75.0% | 55.0% | 76.7% | 0.00130 | 23.60 |

## By Hop Count

| Arm | Hops | n | Strict Acc | Mean Score | All-Hops Recall |
|---|---|---|---|---|---|
| vector_rag | 2_hop | 30 | 20.0% | 50.0% | 20.0% |
| vector_rag | 3_hop | 30 | 13.3% | 43.3% | 3.3% |
| hybrid_rag | 2_hop | 30 | 36.7% | 65.0% | 23.3% |
| hybrid_rag | 3_hop | 30 | 16.7% | 50.0% | 10.0% |
| matched_nograph | 2_hop | 30 | 60.0% | 76.7% | 43.3% |
| matched_nograph | 3_hop | 30 | 46.7% | 68.3% | 30.0% |
| filinggraph | 2_hop | 30 | 56.7% | 75.0% | 53.3% |
| filinggraph | 3_hop | 30 | 40.0% | 68.3% | 33.3% |

## Paired Comparison

- **filinggraph_vs_vector_rag**: strict W/L/T = **20/1/39**, soft-score W/L/T = **28/2/30** | strict acc diff = 31.7% CI=[0.2, 0.45] | score diff = 25.0% CI=[0.175, 0.3333]
- **filinggraph_vs_hybrid_rag**: strict W/L/T = **15/2/43**, soft-score W/L/T = **20/3/37** | strict acc diff = 21.7% CI=[0.1, 0.35] | score diff = 14.2% CI=[0.0667, 0.2167]
- **filinggraph_vs_matched_nograph**: strict W/L/T = **3/6/51**, soft-score W/L/T = **5/6/49** | strict acc diff = -5.0% CI=[-0.15, 0.0333] | score diff = -0.8% CI=[-0.0667, 0.0417]

## Full 371-Question Deterministic Retrieval Ablation (All Official Real Estate Test Questions)

Zero-LLM retrieval isolation holding dense embeddings, BM25, company/year metadata, focused sub-queries, and balanced quotas 100% identical between `matched_nograph` (`graph_mode='none'`) and graph arms:

| Arm | N | All-Hops Recall | 95% CI | Hop Recall | Cross-Company | Cross-Year | Intra-Doc | Max Ctx Chars |
|---|---|---|---|---|---|---|---|---|
| `vector_rag` | 371 | 55/371 (14.8%) | [11.3%, 18.6%] | 35.1% | 2.1% | 15.6% | 18.2% | 30000 |
| `hybrid_rag` | 371 | 74/371 (19.9%) | [15.6%, 24.3%] | 46.2% | 6.2% | 21.0% | 23.4% | 30000 |
| `matched_nograph` | 371 | 143/371 (38.5%) | [33.7%, 43.1%] | 67.8% | 25.0% | 45.7% | 33.6% | 30000 |
| `filinggraph_evidence` | 371 | 155/371 (41.8%) | [36.7%, 46.6%] | 68.4% | 25.0% | 45.2% | 43.1% | 30000 |

- **filinggraph_evidence_vs_vector_rag** (N=371): wins=116 losses=16 ties=239 | all-hops diff = 27.0% CI=[0.2156, 0.3181] | exact McNemar p=0.0
- **filinggraph_evidence_vs_hybrid_rag** (N=371): wins=94 losses=13 ties=264 | all-hops diff = 21.8% CI=[0.1698, 0.2695] | exact McNemar p=0.0
- **filinggraph_evidence_vs_matched_nograph** (N=371): wins=23 losses=11 ties=337 | all-hops diff = 3.2% CI=[0.0027, 0.0647] | exact McNemar p=0.057613

## Truncation Sensitivity (Complete-Block-Only All-Hops Recall)

All-hops recall counting only gold chunks whose FULL text block fit inside the strict max_context_chars budget (no `_TRUNC_MARKER` truncation):

| Source | Arm | N | Complete-Block All-Hops |
|---|---|---|---|
| eval | `vector_rag` | 60 | 7/60 (11.7%) |
| eval | `hybrid_rag` | 60 | 10/60 (16.7%) |
| eval | `matched_nograph` | 60 | 22/60 (36.7%) |
| eval | `filinggraph` | 60 | 24/60 (40.0%) |
| ablation-371 | `vector_rag` | 371 | 54/371 (14.6%) |
| ablation-371 | `hybrid_rag` | 371 | 73/371 (19.7%) |
| ablation-371 | `matched_nograph` | 371 | 137/371 (36.9%) |
| ablation-371 | `filinggraph_evidence` | 371 | 150/371 (40.4%) |

