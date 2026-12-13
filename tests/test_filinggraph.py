"""Offline unit tests for FilingGraph — no LLM calls, no network access."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from filinggraph.corpus import (
    FilingChunk,
    load_corpus,
    load_questions,
    select_stratified_questions,
)
from filinggraph.eval_harness import (
    ArmRunRecord,
    _bootstrap_ci,
    paired_comparison,
    summarize_arm,
)
from filinggraph.graph_store import (
    FilingGraphSelfGraphLLM,
    _canonicalize_company_name,
    _normalize_entity_type,
)
from filinggraph.vector_rag import FairVectorRAGIndex, HybridBM25RAGIndex


class StubEncoder:
    """Deterministic hash-based sentence encoder (no model download)."""

    dim = 32

    def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in str(text).lower().split():
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                vecs[i, h % self.dim] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vecs = vecs / norms
        return vecs


def _chunk(uid: str, text: str, ticker: str = "AMT", fy: int = 2023) -> FilingChunk:
    src, rest = uid.split("::", 1)
    page, chunk_id = rest.split("::")
    return FilingChunk(
        chunk_uid=uid,
        source_file=src,
        ticker=ticker,
        company_name="American Tower Corporation",
        fiscal_year=fy,
        page_id=page,
        chunk_id=chunk_id,
        text=text,
    )


def _record(qid: str, verdict: str, topo: str = "intra_doc", hops: int = 2) -> ArmRunRecord:
    return ArmRunRecord(
        question_id=qid,
        topology=topo,
        hop_count=hops,
        question_type="qualitative",
        arm="vector_rag",
        question="q",
        gold_answer="g",
        gold_chunk_uids=["a", "b"],
        retrieved_chunk_uids=["a"],
        all_hops_recalled=False,
        hop_recall=0.5,
        answer="a",
        verdict=verdict,
        judge_reason="r",
        retrieval_s=0.01,
        llm_s=1.0,
        total_s=1.01,
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.001,
        judge_cost_usd=0.002,
        graph_edges=[],
        connecting_paths_count=0,
        superseded_edges_count=0,
        answerability="n/a",
    )


# ---------- corpus invariants ----------

def test_corpus_zero_leakage_invariants():
    chunks = load_corpus()
    questions = load_questions()
    assert len(chunks) == 410
    assert len(questions) == 371
    uids = [c.chunk_uid for c in chunks]
    assert len(set(uids)) == len(uids), "duplicate chunk_uids"
    chunk_set = set(uids)
    for q in questions:
        assert q.gold_chunk_uids, f"{q.id} has no gold chunks"
        assert set(q.gold_chunk_uids) <= chunk_set, f"{q.id} references missing chunks"


def test_stratified_sampling_deterministic():
    qs = load_questions()
    a = select_stratified_questions(qs, n_per_topology=20, seed=42)
    b = select_stratified_questions(qs, n_per_topology=20, seed=42)
    assert [q.id for q in a] == [q.id for q in b]
    assert len(a) == 60
    per_topo = {}
    for q in a:
        per_topo[q.topology] = per_topo.get(q.topology, 0) + 1
    assert per_topo == {"cross_company": 20, "cross_year": 20, "intra_doc": 20}


# ---------- graph_store helpers ----------

def test_canonicalize_company_name():
    assert _canonicalize_company_name("American Tower Corporation (AMT)") == "AMT"
    assert _canonicalize_company_name("Simon Property Group (SPG)") == "SPG"
    assert _canonicalize_company_name("Some Other Entity") == "Some Other Entity"


def test_normalize_entity_type():
    assert _normalize_entity_type("Company") == "Company"
    assert _normalize_entity_type("risk_factor") == "RiskFactor"
    assert _normalize_entity_type("completely-bogus-type") == "FinancialMetric"


def test_sanitize_entities_and_relations():
    raw = {
        "entities": [
            {"name": "American Tower Corporation (AMT)", "type": "Organization", "aliases": []},
            {"name": "", "type": "Company"},
            {"name": "one two three four five six seven", "type": "Thing", "aliases": []},
            {"name": "AMT", "type": "Company"},
        ]
    }
    out = FilingGraphSelfGraphLLM._sanitize_entities(raw)
    names = [e["name"] for e in out["entities"]]
    assert "AMT" in names
    assert all(len(n.split()) <= 5 for n in names)
    assert len(names) == len(set(n.lower() for n in names))

    rel = FilingGraphSelfGraphLLM._sanitize_relations(
        {"relations": [
            {"from_entity": "AMT", "type": "HAS_CAPACITY", "to_entity": "Facility"},
            {"from_entity": "X", "type": "PREFERS", "to_entity": "Y"},
        ]}
    )
    types = [r["type"] for r in rel["relations"]]
    assert "PREFERS" not in types


# ---------- eval_harness stats ----------

def test_bootstrap_ci_and_summarize():
    lo, hi = _bootstrap_ci([0.0, 1.0, 0.5, 1.0], n_boot=500)
    assert 0.0 <= lo <= hi <= 1.0

    recs = [_record("q1", "correct"), _record("q2", "wrong"), _record("q3", "partial")]
    s = summarize_arm(recs)
    assert s["n"] == 3
    assert s["correct"] == 1 and s["wrong"] == 1 and s["partial"] == 1
    assert s["strict_accuracy"] == pytest.approx(1 / 3, abs=1e-3)
    assert "by_topology" in s and "intra_doc" in s["by_topology"]


def test_paired_comparison():
    base = [_record("q1", "wrong"), _record("q2", "correct")]
    cand = [_record("q1", "correct"), _record("q2", "correct")]
    p = paired_comparison(base, cand)
    assert p["n"] == 2 and p["better"] == 1 and p["worse"] == 0 and p["tied"] == 1
    assert p["strict_accuracy_diff"] == pytest.approx(0.5)


# ---------- vector / hybrid indexes (stub encoder) ----------

def _mini_corpus() -> list[FilingChunk]:
    return [
        _chunk("AMT_10k_2023.pdf::p1::c1", "revolving credit facility borrowing capacity billion dollars maturity 2028"),
        _chunk("AMT_10k_2023.pdf::p2::c1", "site rental revenue towers tenant leases"),
        _chunk("SPG_10k_2023.pdf::p3::c1", "dividend distribution REIT taxable income shareholders"),
        _chunk("SPG_10k_2023.pdf::p4::c1", "loan to value ratio debt encumbrances properties"),
    ]


def test_fair_vector_rag_topk_and_context_cap():
    idx = FairVectorRAGIndex(_mini_corpus(), encoder=StubEncoder())
    res = idx.retrieve("borrowing capacity credit facility", top_k=2, max_context_chars=18_000)
    assert len(res.chunks) == 2
    assert res.chunks[0].chunk_uid == "AMT_10k_2023.pdf::p1::c1"
    small = idx.retrieve("facility", top_k=4, max_context_chars=200)
    assert len(small.context) <= 200 + 200  # cap enforced with per-block grace


def test_hybrid_bm25_ranking():
    idx = HybridBM25RAGIndex(_mini_corpus(), encoder=StubEncoder())
    res = idx.retrieve("REIT dividend distribution taxable income", top_k=2)
    assert res.chunks[0].chunk_uid == "SPG_10k_2023.pdf::p3::c1"


# ---------- report rendering ----------

def test_report_generates_md_and_png(tmp_path):
    from filinggraph.report import render_chart, render_markdown

    payload = json.loads(Path("results/baseline_60.json").read_text())
    md = render_markdown(payload)
    assert "Strict Acc" in md and "vector_rag" in md and "cross_company" in md
    # Overall table: 15-column header with matching 15-cell separator
    for line in md.splitlines():
        if line.startswith("| Arm | N |"):
            assert line.count("|") - 1 == 15
        if line.startswith("|-") and set(line) <= set("|-| "):
            assert line.count("|") - 1 in (6, 9, 15)
    assert "p50-ish" not in md and "Mean Latency (s)" in md
    chart = tmp_path / "chart.png"
    render_chart(payload, chart)
    assert chart.is_file() and chart.stat().st_size > 10_000

    md_path = tmp_path / "r.md"
    md_path.write_text(md)
    assert md_path.stat().st_size > 500


def test_source_payload_shape():
    from filinggraph.api import _source_payload

    c = _chunk("AMT_10k_2023.pdf::page_5::chunk_1", "x" * 600)
    s = _source_payload(c, 1, 0.123456)
    assert s["rank"] == 1
    assert s["chunk_uid"] == "AMT_10k_2023.pdf::page_5::chunk_1"
    assert s["ticker"] == "AMT"
    assert s["score"] == 0.1235
    assert len(s["excerpt"]) == 480
    for k in ("source_file", "company_name", "fiscal_year", "page_id", "chunk_id"):
        assert k in s


# ---------- api ----------

def test_api_routes_registered():
    from filinggraph.api import app

    paths = {r.path for r in app.routes}
    for p in ("/api/health", "/api/presets", "/api/query", "/api/timeline", "/api/benchmark", "/api/chunk/{chunk_uid:path}"):
        assert p in paths, f"missing route {p}"
