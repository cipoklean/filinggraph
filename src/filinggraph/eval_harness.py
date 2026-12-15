from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import RESULTS_DIR, Settings, load_settings
from .corpus import (
    BenchmarkQuestion,
    FilingChunk,
    load_corpus,
    load_questions,
    select_stratified_questions,
)
from .graph_store import FilingGraphRetriever, LocalSentenceEmbedder, open_selfgraph
from .llm import OpenAICompatClient, build_judge_client, build_qa_client
from .vector_rag import FairVectorRAGIndex, HybridBM25RAGIndex, complete_chunk_uids


@dataclass
class ArmRunRecord:
    question_id: str
    topology: str
    hop_count: int
    question_type: str
    arm: str
    question: str
    gold_answer: str
    gold_chunk_uids: list[str]
    retrieved_chunk_uids: list[str]
    all_hops_recalled: bool
    hop_recall: float
    answer: str
    verdict: str
    judge_reason: str
    retrieval_s: float
    llm_s: float
    total_s: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    judge_cost_usd: float
    graph_edges: list[dict[str, Any]]
    connecting_paths_count: int
    superseded_edges_count: int
    answerability: str
    connecting_paths: list[list[dict[str, Any]]] = None  # type: ignore[assignment]
    superseded_edges: list[dict[str, Any]] = None  # type: ignore[assignment]
    context_chars: int = 0
    cost_source: str = "fallback"
    judge_cost_source: str = "fallback"
    attempts: int = 1
    degraded: bool = False

    def __post_init__(self) -> None:
        if self.connecting_paths is None:
            self.connecting_paths = []
        if self.superseded_edges is None:
            self.superseded_edges = []


def _verdict_score(verdict: str) -> float:
    if verdict == "correct":
        return 1.0
    if verdict == "partial":
        return 0.5
    return 0.0


def _bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_boot):
        s = sum(values[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return (round(lo, 4), round(hi, 4))


def _mcnemar_exact_p(wins: int, losses: int) -> float:
    """Exact two-sided McNemar p-value: binomial test on discordant pairs (p=0.5)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
    return s[idx]


def summarize_arm(records: list[ArmRunRecord]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}
    correct_flags = [1.0 if r.verdict == "correct" else 0.0 for r in records]
    soft_scores = [_verdict_score(r.verdict) for r in records]
    all_hops = [1.0 if r.all_hops_recalled else 0.0 for r in records]
    hop_recalls = [r.hop_recall for r in records]
    latencies = [r.total_s for r in records]
    costs = [r.cost_usd for r in records]
    in_toks = [r.prompt_tokens for r in records]
    out_toks = [r.completion_tokens for r in records]

    def _slice_summary(recs: list[ArmRunRecord]) -> dict[str, Any]:
        m = len(recs)
        if m == 0:
            return {}
        return {
            "n": m,
            "strict_accuracy": round(sum(1 for r in recs if r.verdict == "correct") / m, 4),
            "mean_score": round(sum(_verdict_score(r.verdict) for r in recs) / m, 4),
            "all_hops_recall": round(sum(1 for r in recs if r.all_hops_recalled) / m, 4),
            "hop_recall": round(sum(r.hop_recall for r in recs) / m, 4),
            "mean_cost_usd": round(sum(r.cost_usd for r in recs) / m, 6),
            "mean_latency_s": round(sum(r.total_s for r in recs) / m, 3),
        }

    by_topology: dict[str, Any] = {}
    for topo in sorted({r.topology for r in records}):
        by_topology[topo] = _slice_summary([r for r in records if r.topology == topo])

    by_hops: dict[str, Any] = {}
    for hc in sorted({r.hop_count for r in records}):
        by_hops[f"{hc}_hop"] = _slice_summary([r for r in records if r.hop_count == hc])

    by_qtype: dict[str, Any] = {}
    for qt in sorted({r.question_type for r in records}):
        by_qtype[qt] = _slice_summary([r for r in records if r.question_type == qt])

    return {
        "n": n,
        "correct": sum(1 for r in records if r.verdict == "correct"),
        "partial": sum(1 for r in records if r.verdict == "partial"),
        "wrong": sum(1 for r in records if r.verdict == "wrong"),
        "unscored": sum(1 for r in records if r.verdict == "unscored"),
        "strict_accuracy": round(sum(correct_flags) / n, 4),
        "strict_accuracy_ci95": list(_bootstrap_ci(correct_flags)),
        "mean_score": round(sum(soft_scores) / n, 4),
        "mean_score_ci95": list(_bootstrap_ci(soft_scores)),
        "all_hops_recall": round(sum(all_hops) / n, 4),
        "hop_recall": round(sum(hop_recalls) / n, 4),
        "mean_latency_s": round(sum(latencies) / n, 3),
        "p50_latency_s": round(_percentile(latencies, 0.50), 3),
        "p95_latency_s": round(_percentile(latencies, 0.95), 3),
        "mean_retrieval_s": round(sum(r.retrieval_s for r in records) / n, 4),
        "mean_prompt_tokens": round(sum(in_toks) / n, 1),
        "mean_completion_tokens": round(sum(out_toks) / n, 1),
        "mean_context_chars": round(sum(r.context_chars for r in records) / n, 1),
        "max_context_chars_observed": max((r.context_chars for r in records), default=0),
        "mean_cost_usd": round(sum(costs) / n, 6),
        "total_cost_usd": round(sum(costs), 5),
        "total_judge_cost_usd": round(sum(r.judge_cost_usd for r in records), 5),
        "cost_sources": {
            "provider": sum(1 for r in records if r.cost_source == "provider"),
            "fallback": sum(1 for r in records if r.cost_source != "provider"),
        },
        "judge_cost_sources": {
            "provider": sum(1 for r in records if r.judge_cost_source == "provider"),
            "fallback": sum(1 for r in records if r.judge_cost_source != "provider"),
        },
        "retry_calls": sum(max(0, r.attempts - 1) for r in records),
        "degraded_count": sum(1 for r in records if r.degraded),
        "by_topology": by_topology,
        "by_hops": by_hops,
        "by_question_type": by_qtype,
    }


def paired_comparison(baseline: list[ArmRunRecord], candidate: list[ArmRunRecord]) -> dict[str, Any]:
    b_map = {r.question_id: r for r in baseline}
    c_map = {r.question_id: r for r in candidate}
    shared_ids = sorted(set(b_map) & set(c_map))
    if not shared_ids:
        return {}
    strict_diffs: list[float] = []
    soft_diffs: list[float] = []
    recall_diffs: list[float] = []
    better = worse = tied = 0
    strict_better = strict_worse = strict_tied = 0
    for qid in shared_ids:
        bs = _verdict_score(b_map[qid].verdict)
        cs = _verdict_score(c_map[qid].verdict)
        soft_diffs.append(cs - bs)
        b_strict = 1.0 if b_map[qid].verdict == "correct" else 0.0
        c_strict = 1.0 if c_map[qid].verdict == "correct" else 0.0
        strict_diffs.append(c_strict - b_strict)
        recall_diffs.append(
            (1.0 if c_map[qid].all_hops_recalled else 0.0) - (1.0 if b_map[qid].all_hops_recalled else 0.0)
        )
        if cs > bs:
            better += 1
        elif cs < bs:
            worse += 1
        else:
            tied += 1
        if c_strict > b_strict:
            strict_better += 1
        elif c_strict < b_strict:
            strict_worse += 1
        else:
            strict_tied += 1
    return {
        "n": len(shared_ids),
        "better": better,
        "worse": worse,
        "tied": tied,
        "score_better": better,
        "score_worse": worse,
        "score_tied": tied,
        "strict_better": strict_better,
        "strict_worse": strict_worse,
        "strict_tied": strict_tied,
        "strict_accuracy_diff": round(sum(strict_diffs) / len(shared_ids), 4),
        "strict_accuracy_diff_ci95": list(_bootstrap_ci(strict_diffs)),
        "mean_score_diff": round(sum(soft_diffs) / len(shared_ids), 4),
        "mean_score_diff_ci95": list(_bootstrap_ci(soft_diffs)),
        "all_hops_recall_diff": round(sum(recall_diffs) / len(shared_ids), 4),
        "all_hops_recall_diff_ci95": list(_bootstrap_ci(recall_diffs)),
    }


async def run_evaluation(
    *,
    arms: list[str],
    n_per_topology: int | None,
    seed: int,
    concurrency: int,
    out_path: Path,
    settings: Settings | None = None,
) -> dict[str, Any]:
    cfg = settings or load_settings()
    corpus = load_corpus()
    all_questions = load_questions()
    if n_per_topology is not None and n_per_topology > 0:
        questions = select_stratified_questions(all_questions, n_per_topology=n_per_topology, seed=seed)
    else:
        questions = list(all_questions)

    print(
        f"[eval] Corpus={len(corpus)} SEC 10-K chunks | Questions={len(questions)} "
        f"| Arms={arms} | LLM={cfg.llm_model} | Judge={cfg.judge_model}",
        flush=True,
    )

    shared_encoder = SentenceTransformer(cfg.embed_model)
    results_by_arm: dict[str, list[ArmRunRecord]] = defaultdict(list)

    async with build_qa_client(cfg) as qa_llm, build_judge_client(cfg) as judge_llm:
        # Arm 1: Fair Dense Vector RAG
        if "vector_rag" in arms:
            print("[eval] Building Fair Vector RAG index...", flush=True)
            vindex = FairVectorRAGIndex(corpus, model_name=cfg.embed_model, encoder=shared_encoder)
            sem = asyncio.Semaphore(concurrency)

            async def _run_vec(q: BenchmarkQuestion, idx: int) -> ArmRunRecord:
                async with sem:
                    ret = vindex.retrieve(q.question, top_k=cfg.top_k_chunks, max_context_chars=cfg.max_context_chars)
                    llm_res = await qa_llm.answer_question(q.question, ret.context)
                    verdict, reason, jres = await judge_llm.judge_answer(q.question, q.answer, llm_res.content)
                    ret_uids = [c.chunk_uid for c in ret.chunks]
                    gold_set = set(q.gold_chunk_uids)
                    hit_cnt = len(gold_set & set(ret_uids))
                    rec = ArmRunRecord(
                        question_id=q.id,
                        topology=q.topology,
                        hop_count=q.hop_count,
                        question_type=q.question_type,
                        arm="vector_rag",
                        question=q.question,
                        gold_answer=q.answer,
                        gold_chunk_uids=q.gold_chunk_uids,
                        retrieved_chunk_uids=ret_uids,
                        all_hops_recalled=(hit_cnt == len(gold_set)),
                        hop_recall=hit_cnt / max(len(gold_set), 1),
                        answer=llm_res.content,
                        verdict=verdict,
                        judge_reason=reason,
                        retrieval_s=round(ret.retrieval_s, 4),
                        llm_s=round(llm_res.latency_s, 4),
                        total_s=round(ret.retrieval_s + llm_res.latency_s, 4),
                        prompt_tokens=llm_res.prompt_tokens,
                        completion_tokens=llm_res.completion_tokens,
                        cost_usd=llm_res.cost_usd,
                        judge_cost_usd=jres.cost_usd,
                        graph_edges=[],
                        connecting_paths_count=0,
                        superseded_edges_count=0,
                        answerability="n/a",
                        context_chars=len(ret.context),
                        cost_source=llm_res.cost_source,
                        judge_cost_source=jres.cost_source,
                        attempts=llm_res.attempts,
                        degraded=False,
                    )
                    if (idx + 1) % 10 == 0 or (idx + 1) == len(questions):
                        print(f"  [vector_rag] {idx + 1}/{len(questions)} last={verdict} all_hops={rec.all_hops_recalled}", flush=True)
                    return rec

            vec_records = await asyncio.gather(*[_run_vec(q, i) for i, q in enumerate(questions)])
            results_by_arm["vector_rag"] = list(vec_records)

        # Arm 2: Hybrid Dense + BM25 + Metadata-Boosted RAG (non-graph ablation)
        if "hybrid_rag" in arms:
            print("[eval] Building Hybrid BM25+Dense RAG index...", flush=True)
            hindex = HybridBM25RAGIndex(corpus, model_name=cfg.embed_model, encoder=shared_encoder)
            sem = asyncio.Semaphore(concurrency)

            async def _run_hyb(q: BenchmarkQuestion, idx: int) -> ArmRunRecord:
                async with sem:
                    ret = hindex.retrieve(q.question, top_k=cfg.top_k_chunks, max_context_chars=cfg.max_context_chars)
                    llm_res = await qa_llm.answer_question(q.question, ret.context)
                    verdict, reason, jres = await judge_llm.judge_answer(q.question, q.answer, llm_res.content)
                    ret_uids = [c.chunk_uid for c in ret.chunks]
                    gold_set = set(q.gold_chunk_uids)
                    hit_cnt = len(gold_set & set(ret_uids))
                    rec = ArmRunRecord(
                        question_id=q.id,
                        topology=q.topology,
                        hop_count=q.hop_count,
                        question_type=q.question_type,
                        arm="hybrid_rag",
                        question=q.question,
                        gold_answer=q.answer,
                        gold_chunk_uids=q.gold_chunk_uids,
                        retrieved_chunk_uids=ret_uids,
                        all_hops_recalled=(hit_cnt == len(gold_set)),
                        hop_recall=hit_cnt / max(len(gold_set), 1),
                        answer=llm_res.content,
                        verdict=verdict,
                        judge_reason=reason,
                        retrieval_s=round(ret.retrieval_s, 4),
                        llm_s=round(llm_res.latency_s, 4),
                        total_s=round(ret.retrieval_s + llm_res.latency_s, 4),
                        prompt_tokens=llm_res.prompt_tokens,
                        completion_tokens=llm_res.completion_tokens,
                        cost_usd=llm_res.cost_usd,
                        judge_cost_usd=jres.cost_usd,
                        graph_edges=[],
                        connecting_paths_count=0,
                        superseded_edges_count=0,
                        answerability="n/a",
                        context_chars=len(ret.context),
                        cost_source=llm_res.cost_source,
                        judge_cost_source=jres.cost_source,
                        attempts=llm_res.attempts,
                        degraded=False,
                    )
                    if (idx + 1) % 10 == 0 or (idx + 1) == len(questions):
                        print(f"  [hybrid_rag] {idx + 1}/{len(questions)} last={verdict} all_hops={rec.all_hops_recalled}", flush=True)
                    return rec

            hyb_records = await asyncio.gather(*[_run_hyb(q, i) for i, q in enumerate(questions)])
            results_by_arm["hybrid_rag"] = list(hyb_records)

        # Arms backed by FilingGraphRetriever (matched_nograph, graph_evidence_only, graph_traversal_only, filinggraph)
        graph_arm_modes = [
            ("matched_nograph", "none"),
            ("graph_evidence_only", "evidence_only"),
            ("graph_traversal_only", "traversal_only"),
            ("filinggraph", "full"),
        ]
        requested_graph_arms = [(arm_name, mode) for arm_name, mode in graph_arm_modes if arm_name in arms]
        if requested_graph_arms:
            print(f"[eval] Connecting to SelfGraph + HydraDB for {[a for a, _ in requested_graph_arms]}...", flush=True)
            embedder = LocalSentenceEmbedder(cfg.embed_model, encoder=shared_encoder)
            async with open_selfgraph(cfg, embedder=embedder) as graph:
                retriever = FilingGraphRetriever(graph, corpus, embedder)
                if any(mode != "none" for _, mode in requested_graph_arms):
                    await retriever.load_catalog()
                    print(f"[eval] Loaded {len(retriever._entities_by_id)} entities from HydraDB.", flush=True)

                for arm_name, g_mode in requested_graph_arms:
                    sem = asyncio.Semaphore(concurrency)

                    async def _run_graph_arm(
                        q: BenchmarkQuestion,
                        idx: int,
                        *,
                        _arm: str = arm_name,
                        _mode: str = g_mode,
                    ) -> ArmRunRecord:
                        async with sem:
                            ret = await retriever.retrieve(
                                q.question,
                                top_k=cfg.top_k_chunks,
                                max_context_chars=cfg.max_context_chars,
                                run_answerability=(_mode != "none"),
                                graph_mode=_mode,
                                strict_graph_errors=(_mode != "none"),
                            )
                            llm_res = await qa_llm.answer_question(q.question, ret.context)
                            verdict, reason, jres = await judge_llm.judge_answer(q.question, q.answer, llm_res.content)
                            ret_uids = [c.chunk_uid for c in ret.chunks]
                            gold_set = set(q.gold_chunk_uids)
                            hit_cnt = len(gold_set & set(ret_uids))
                            rec = ArmRunRecord(
                                question_id=q.id,
                                topology=q.topology,
                                hop_count=q.hop_count,
                                question_type=q.question_type,
                                arm=_arm,
                                question=q.question,
                                gold_answer=q.answer,
                                gold_chunk_uids=q.gold_chunk_uids,
                                retrieved_chunk_uids=ret_uids,
                                all_hops_recalled=(hit_cnt == len(gold_set)),
                                hop_recall=hit_cnt / max(len(gold_set), 1),
                                answer=llm_res.content,
                                verdict=verdict,
                                judge_reason=reason,
                                retrieval_s=round(ret.retrieval_s, 4),
                                llm_s=round(llm_res.latency_s, 4),
                                total_s=round(ret.retrieval_s + llm_res.latency_s, 4),
                                prompt_tokens=llm_res.prompt_tokens,
                                completion_tokens=llm_res.completion_tokens,
                                cost_usd=llm_res.cost_usd,
                                judge_cost_usd=jres.cost_usd,
                                graph_edges=[asdict(e) for e in ret.supplied_graph_edges],
                                connecting_paths=[[asdict(e) for e in p] for p in ret.connecting_paths],
                                superseded_edges=[asdict(e) for e in ret.superseded_edges],
                                connecting_paths_count=len(ret.connecting_paths),
                                superseded_edges_count=len(ret.superseded_edges),
                                answerability=str(ret.answerability.get("verdict", "n/a")),
                                context_chars=len(ret.context),
                                cost_source=llm_res.cost_source,
                                judge_cost_source=jres.cost_source,
                                attempts=llm_res.attempts,
                                degraded=ret.degraded,
                            )
                            if (idx + 1) % 10 == 0 or (idx + 1) == len(questions):
                                print(f"  [{_arm}] {idx + 1}/{len(questions)} last={verdict} all_hops={rec.all_hops_recalled}", flush=True)
                            return rec

                    arm_records = await asyncio.gather(*[_run_graph_arm(q, i) for i, q in enumerate(questions)])
                    results_by_arm[arm_name] = list(arm_records)

    summaries = {arm: summarize_arm(recs) for arm, recs in results_by_arm.items()}
    paired: dict[str, Any] = {}
    if "vector_rag" in results_by_arm and "filinggraph" in results_by_arm:
        paired["filinggraph_vs_vector_rag"] = paired_comparison(
            results_by_arm["vector_rag"], results_by_arm["filinggraph"]
        )
    if "hybrid_rag" in results_by_arm and "filinggraph" in results_by_arm:
        paired["filinggraph_vs_hybrid_rag"] = paired_comparison(
            results_by_arm["hybrid_rag"], results_by_arm["filinggraph"]
        )
    if "matched_nograph" in results_by_arm and "filinggraph" in results_by_arm:
        paired["filinggraph_vs_matched_nograph"] = paired_comparison(
            results_by_arm["matched_nograph"], results_by_arm["filinggraph"]
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": "domyn/FinMultiHopQA (official test split, GICS Real Estate sector)",
        "corpus_chunks": len(corpus),
        "evaluated_questions": len(questions),
        "n_per_topology": n_per_topology,
        "seed": seed,
        "qa_model": cfg.llm_model,
        "judge_model": cfg.judge_model,
        "embed_model": cfg.embed_model,
        "top_k_chunks": cfg.top_k_chunks,
        "max_context_chars": cfg.max_context_chars,
        "summaries": summaries,
        "paired": paired,
        "runs": {arm: [asdict(r) for r in recs] for arm, recs in results_by_arm.items()},
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_summary_table(payload)
    return payload


def _print_summary_table(payload: dict[str, Any]) -> None:
    print("\n=== FILINGGRAPH BENCHMARK SUMMARY ===")
    print(f"Benchmark: {payload['benchmark']} | N={payload['evaluated_questions']} | QA={payload['qa_model']} | Judge={payload['judge_model']}")
    header = f"{'Arm':14s} {'StrictAcc':>10s} {'MeanScore':>10s} {'AllHopsRec':>11s} {'MeanCost$':>10s} {'p50(s)':>8s} {'p95(s)':>8s}"
    print(header)
    print("-" * len(header))
    for arm, s in payload["summaries"].items():
        print(
            f"{arm:14s} {s['strict_accuracy']*100:9.1f}% {s['mean_score']*100:9.1f}% "
            f"{s['all_hops_recall']*100:10.1f}% ${s['mean_cost_usd']:9.5f} {s['p50_latency_s']:7.2f}s {s['p95_latency_s']:7.2f}s"
        )
    for arm, s in payload["summaries"].items():
        print(f"\n[{arm}] By topology:")
        for topo, ts in s["by_topology"].items():
            print(
                f"  {topo:15s} (n={ts['n']:3d}): strict={ts['strict_accuracy']*100:5.1f}% "
                f"score={ts['mean_score']*100:5.1f}% all_hops={ts['all_hops_recall']*100:5.1f}%"
            )
    if payload.get("paired"):
        for k, p in payload["paired"].items():
            print(
                f"\nPaired {k}: strict(W/L/T)={p.get('strict_better', 0)}/{p.get('strict_worse', 0)}/{p.get('strict_tied', 0)} "
                f"soft(W/L/T)={p['better']}/{p['worse']}/{p['tied']} | "
                f"strict_diff={p['strict_accuracy_diff']*100:+.1f}% CI={p['strict_accuracy_diff_ci95']} | "
                f"score_diff={p['mean_score_diff']*100:+.1f}% CI={p['mean_score_diff_ci95']}"
            )


async def run_retrieval_ablation_371(
    *,
    out_path: Path,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Deterministic zero-LLM retrieval ablation across ALL 371 official Real Estate test questions."""
    cfg = settings or load_settings()
    corpus = load_corpus()
    questions = load_questions()
    shared_encoder = SentenceTransformer(cfg.embed_model)
    vindex = FairVectorRAGIndex(corpus, model_name=cfg.embed_model, encoder=shared_encoder)
    hindex = HybridBM25RAGIndex(corpus, model_name=cfg.embed_model, encoder=shared_encoder)
    embedder = LocalSentenceEmbedder(cfg.embed_model, encoder=shared_encoder)

    arm_hits: dict[str, list[tuple[BenchmarkQuestion, bool, float, int, list[str], bool]]] = {}

    def _eval_sync(arm_name: str, index_obj: Any) -> None:
        rows = []
        for q in questions:
            ret = index_obj.retrieve(q.question, top_k=cfg.top_k_chunks, max_context_chars=cfg.max_context_chars)
            uids = [c.chunk_uid for c in ret.chunks]
            complete_uids = complete_chunk_uids(ret.chunks, cfg.max_context_chars)
            gold = set(q.gold_chunk_uids)
            hit = len(gold & set(uids))
            rows.append(
                (
                    q,
                    hit == len(gold),
                    hit / max(len(gold), 1),
                    len(ret.context),
                    uids,
                    len(gold & complete_uids) == len(gold),
                )
            )
        arm_hits[arm_name] = rows

    _eval_sync("vector_rag", vindex)
    _eval_sync("hybrid_rag", hindex)

    async with open_selfgraph(cfg, embedder=embedder) as graph:
        retriever = FilingGraphRetriever(graph, corpus, embedder)
        await retriever.load_catalog()

        for arm_name, g_mode in (
            ("matched_nograph", "none"),
            ("filinggraph_evidence", "evidence_only"),
        ):
            rows = []
            sem = asyncio.Semaphore(10)

            async def _one(q: BenchmarkQuestion, idx: int, _mode: str = g_mode, _arm: str = arm_name):
                async with sem:
                    ret = await retriever.retrieve(
                        q.question,
                        top_k=cfg.top_k_chunks,
                        max_context_chars=cfg.max_context_chars,
                        run_answerability=False,
                        graph_mode=_mode,
                        strict_graph_errors=(_mode != "none"),
                        include_temporal=False,
                    )
                    uids = [c.chunk_uid for c in ret.chunks]
                    complete_uids = complete_chunk_uids(ret.chunks, cfg.max_context_chars)
                    gold = set(q.gold_chunk_uids)
                    hit = len(gold & set(uids))
                    if (idx + 1) % 100 == 0 or (idx + 1) == len(questions):
                        print(f"  [ablation-371 {_arm}] {idx + 1}/{len(questions)}", flush=True)
                    return (
                        q,
                        hit == len(gold),
                        hit / max(len(gold), 1),
                        len(ret.context),
                        uids,
                        len(gold & complete_uids) == len(gold),
                    )

            rows = list(await asyncio.gather(*[_one(q, i) for i, q in enumerate(questions)]))
            arm_hits[arm_name] = rows

    summaries: dict[str, Any] = {}
    for arm_name, rows in arm_hits.items():
        n = len(rows)
        all_flags = [1.0 if ok else 0.0 for _, ok, _, _, _, _ in rows]
        complete_flags = [1.0 if cok else 0.0 for _, _, _, _, _, cok in rows]
        rec_vals = [rec for _, _, rec, _, _, _ in rows]
        by_topo: dict[str, Any] = {}
        for topo in sorted({q.topology for q, _, _, _, _, _ in rows}):
            sub = [r for r in rows if r[0].topology == topo]
            by_topo[topo] = {
                "n": len(sub),
                "all_hops_hits": sum(1 for _, ok, _, _, _, _ in sub if ok),
                "all_hops_recall": round(sum(1 for _, ok, _, _, _, _ in sub if ok) / max(len(sub), 1), 4),
                "hop_recall": round(sum(rec for _, _, rec, _, _, _ in sub) / max(len(sub), 1), 4),
            }
        summaries[arm_name] = {
            "n": n,
            "all_hops_hits": sum(1 for _, ok, _, _, _, _ in rows if ok),
            "all_hops_recall": round(sum(all_flags) / n, 4),
            "all_hops_recall_ci95": list(_bootstrap_ci(all_flags)),
            "complete_all_hops_hits": sum(1 for _, _, _, _, _, cok in rows if cok),
            "complete_all_hops_recall": round(sum(complete_flags) / n, 4),
            "hop_recall": round(sum(rec_vals) / n, 4),
            "max_context_chars_observed": max((cc for _, _, _, cc, _, _ in rows), default=0),
            "by_topology": by_topo,
        }

    # Per-question deterministic records for downstream audits and McNemar
    records: list[dict[str, Any]] = []
    for i, q in enumerate(questions):
        rec_arms: dict[str, Any] = {}
        for arm_name, rows in arm_hits.items():
            row = rows[i]
            rec_arms[arm_name] = {
                "retrieved_uids": row[4],
                "all_hops_recalled": bool(row[1]),
                "complete_all_hops_recalled": bool(row[5]),
                "hop_recall": row[2],
            }
        records.append(
            {
                "question_id": q.id,
                "topology": q.topology,
                "hop_count": q.hop_count,
                "gold_chunk_uids": q.gold_chunk_uids,
                "arms": rec_arms,
            }
        )

    paired: dict[str, Any] = {}
    for base_arm in ("vector_rag", "hybrid_rag", "matched_nograph"):
        for cand_arm in ("filinggraph_evidence",):
            b_rows = arm_hits[base_arm]
            c_rows = arm_hits[cand_arm]
            diffs = [(1.0 if c[1] else 0.0) - (1.0 if b[1] else 0.0) for b, c in zip(b_rows, c_rows)]
            wins = sum(1 for d in diffs if d > 0)
            losses = sum(1 for d in diffs if d < 0)
            paired[f"{cand_arm}_vs_{base_arm}"] = {
                "n": len(diffs),
                "wins": wins,
                "losses": losses,
                "ties": sum(1 for d in diffs if d == 0),
                "all_hops_recall_diff": round(sum(diffs) / len(diffs), 4),
                "all_hops_recall_diff_ci95": list(_bootstrap_ci(diffs)),
                "mcnemar_p": round(_mcnemar_exact_p(wins, losses), 6),
            }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": "domyn/FinMultiHopQA (ALL 371 official Real Estate test questions — deterministic retrieval ablation)",
        "corpus_chunks": len(corpus),
        "evaluated_questions": len(questions),
        "embed_model": cfg.embed_model,
        "top_k_chunks": cfg.top_k_chunks,
        "max_context_chars": cfg.max_context_chars,
        "summaries": summaries,
        "paired": paired,
        "records": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== FULL 371-Q DETERMINISTIC RETRIEVAL ABLATION ===")
    for arm, s in summaries.items():
        ts = " | ".join(
            f"{t}={d['all_hops_hits']}/{d['n']}({d['all_hops_recall']*100:.1f}%)"
            for t, d in s["by_topology"].items()
        )
        print(
            f"  {arm:22s}: all_hops={s['all_hops_hits']:3d}/{s['n']} ({s['all_hops_recall']*100:5.1f}%) "
            f"complete={s.get('complete_all_hops_hits', 0):3d}/{s['n']} ({s.get('complete_all_hops_recall', 0.0)*100:5.1f}%) "
            f"hop_rec={s['hop_recall']*100:5.1f}% max_ctx={s['max_context_chars_observed']} | {ts}"
        )
    return payload


async def rejudge_existing_results(path: Path, *, concurrency: int = 6, settings: Settings | None = None) -> dict[str, Any]:
    """Re-grade answers in an existing eval JSON without re-running QA LLM calls."""
    cfg = settings or load_settings()
    payload = json.loads(path.read_text(encoding="utf-8"))
    results_by_arm: dict[str, list[ArmRunRecord]] = {}
    async with build_judge_client(cfg) as judge_llm:
        sem = asyncio.Semaphore(concurrency)
        for arm, raw_runs in payload.get("runs", {}).items():
            recs = [ArmRunRecord(**r) for r in raw_runs]

            async def _grade(rec: ArmRunRecord, idx: int) -> ArmRunRecord:
                async with sem:
                    verdict, reason, jres = await judge_llm.judge_answer(rec.question, rec.gold_answer, rec.answer)
                    rec.verdict = verdict
                    rec.judge_reason = reason
                    rec.judge_cost_usd = jres.cost_usd
                    rec.judge_cost_source = jres.cost_source
                    if (idx + 1) % 10 == 0 or (idx + 1) == len(recs):
                        print(f"  [rejudge {arm}] {idx + 1}/{len(recs)} last={verdict}", flush=True)
                    return rec

            results_by_arm[arm] = list(await asyncio.gather(*[_grade(r, i) for i, r in enumerate(recs)]))

    payload["generated_at"] = datetime.now(timezone.utc).isoformat()
    payload["judge_model"] = cfg.judge_model
    payload["summaries"] = {arm: summarize_arm(recs) for arm, recs in results_by_arm.items()}
    paired: dict[str, Any] = {}
    if "vector_rag" in results_by_arm and "filinggraph" in results_by_arm:
        paired["filinggraph_vs_vector_rag"] = paired_comparison(results_by_arm["vector_rag"], results_by_arm["filinggraph"])
    if "hybrid_rag" in results_by_arm and "filinggraph" in results_by_arm:
        paired["filinggraph_vs_hybrid_rag"] = paired_comparison(results_by_arm["hybrid_rag"], results_by_arm["filinggraph"])
    if "matched_nograph" in results_by_arm and "filinggraph" in results_by_arm:
        paired["filinggraph_vs_matched_nograph"] = paired_comparison(results_by_arm["matched_nograph"], results_by_arm["filinggraph"])
    payload["paired"] = paired
    payload["runs"] = {arm: [asdict(r) for r in recs] for arm, recs in results_by_arm.items()}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_summary_table(payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FilingGraph vs Vector RAG benchmark on FinMultiHopQA")
    parser.add_argument(
        "--arms",
        default="vector_rag,hybrid_rag,matched_nograph,filinggraph",
        help="Comma-separated arms",
    )
    parser.add_argument("--n-per-topology", type=int, default=20, help="Questions per topology (0 = all 371 official test Qs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--out", default=str(RESULTS_DIR / "eval_results.json"))
    parser.add_argument("--rejudge", default="", help="Path to existing eval JSON to re-score with judge only")
    parser.add_argument("--ablation-371", action="store_true", help="Run zero-LLM 4-arm deterministic retrieval ablation across all 371 official test questions")
    args = parser.parse_args()

    if args.ablation_371:
        asyncio.run(run_retrieval_ablation_371(out_path=Path(args.out)))
        return

    if args.rejudge:
        asyncio.run(rejudge_existing_results(Path(args.rejudge), concurrency=max(args.concurrency, 6)))
        return

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    n_pt = None if args.n_per_topology <= 0 else args.n_per_topology
    asyncio.run(
        run_evaluation(
            arms=arms,
            n_per_topology=n_pt,
            seed=args.seed,
            concurrency=args.concurrency,
            out_path=Path(args.out),
        )
    )


if __name__ == "__main__":
    main()
