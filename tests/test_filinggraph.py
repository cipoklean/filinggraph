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
    validate_dataset_files,
)
from filinggraph.eval_harness import (
    ArmRunRecord,
    _bootstrap_ci,
    paired_comparison,
    summarize_arm,
)
from filinggraph.graph_store import (
    FilingGraphRetriever,
    FilingGraphSelfGraphLLM,
    LocalSentenceEmbedder,
    _canonicalize_company_name,
    _normalize_entity_type,
)
from filinggraph.vector_rag import FairVectorRAGIndex, HybridBM25RAGIndex, pack_context_strict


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
    for cap in (200, 600, 1500):
        small = idx.retrieve("facility", top_k=4, max_context_chars=cap)
        assert len(small.context) <= cap


def test_pack_context_strict_enforces_exact_budget():
    chunks = [_chunk(f"AMT_10k_2023.pdf::p{i}::c1", "A" * 2000) for i in range(1, 5)]
    scores = [0.9, 0.8, 0.7, 0.6]
    header = "HYDRADB GRAPH EVIDENCE PATHS:\n" + "\n".join(f"[G{i}] edge_{i}" for i in range(1, 13))
    for cap in (120, 600, 2500, 5000):
        _, _, ctx = pack_context_strict(chunks, scores, cap, header=header)
        assert len(ctx) <= cap, f"context {len(ctx)} exceeded strict cap {cap}"


def test_validate_dataset_files_without_parquet():
    chunks, questions = validate_dataset_files()
    assert len(chunks) == 410
    assert len(questions) == 371


def test_hybrid_bm25_ranking():
    idx = HybridBM25RAGIndex(_mini_corpus(), encoder=StubEncoder())
    res = idx.retrieve("REIT dividend distribution taxable income", top_k=2)
    assert res.chunks[0].chunk_uid == "SPG_10k_2023.pdf::p3::c1"


# ---------- graph ablation, temporal supersession, error surfacing, abstention ----------

def test_graph_mode_evidence_bridge_beats_matched_nograph():
    import asyncio
    from types import SimpleNamespace

    chunks = [
        _chunk("AMT_10k_2023.pdf::p10::c1", "AMT disclosed the 2021 Multicurrency Credit Facility covenant terms", "AMT", 2023),
        _chunk("AMT_10k_2023.pdf::p45::c1", "Footnote detail showing 3.5x leverage cap and $6.0B commitment", "AMT", 2023),
        _chunk("AMT_10k_2023.pdf::p11::c1", "AMT annual corporate disclosure overview for tower operations and leases", "AMT", 2023),
        _chunk("AMT_10k_2023.pdf::p12::c1", "AMT general portfolio commentary regarding regional communications sites", "AMT", 2023),
    ]

    class FakeEntitiesAPI:
        async def list(self, limit=500, cursor=None):
            return SimpleNamespace(
                items=[
                    SimpleNamespace(id="financialinstrument:2021_mcf", name="2021 Multicurrency Credit Facility", type="FinancialInstrument", aliases=[]),
                ],
                next_cursor=None,
            )

    class FakeStore:
        async def match_nodes(self, ns, label, limit=1000, id_gt=None):
            if id_gt is not None:
                return []
            return [
                {"id": "ev1", "target_id": "financialinstrument:2021_mcf", "source_id": "AMT_10k_2023.pdf::p10::c1", "source_version": "sv1"},
                {"id": "ev2", "target_id": "financialinstrument:2021_mcf", "source_id": "AMT_10k_2023.pdf::p45::c1", "source_version": "sv2"},
            ]

    fake_graph = SimpleNamespace(namespace="test_ns", entities=FakeEntitiesAPI(), store=FakeStore())
    embedder = LocalSentenceEmbedder("stub-model", encoder=StubEncoder())
    ret = FilingGraphRetriever(fake_graph, chunks, embedder)

    async def _run():
        r_none = await ret.retrieve("AMT 2021 Multicurrency Credit Facility covenant", top_k=2, max_context_chars=18000, graph_mode="none")
        r_ev = await ret.retrieve("AMT 2021 Multicurrency Credit Facility covenant", top_k=2, max_context_chars=18000, graph_mode="evidence_only")
        return [c.chunk_uid for c in r_none.chunks], [c.chunk_uid for c in r_ev.chunks]

    none_uids, ev_uids = asyncio.run(_run())
    assert "AMT_10k_2023.pdf::p10::c1" in none_uids
    assert "AMT_10k_2023.pdf::p45::c1" not in none_uids
    assert "AMT_10k_2023.pdf::p45::c1" in ev_uids


def test_changed_target_temporal_supersession_grouping():
    import asyncio
    from types import SimpleNamespace

    chunks = [
        _chunk("AMT_10k_2022.pdf::p50::c1", "Facility matures January 31, 2026", "AMT", 2022),
        _chunk("AMT_10k_2023.pdf::p52::c1", "Facility extended to mature January 31, 2027", "AMT", 2023),
    ]

    class FakeEntitiesAPI:
        async def list(self, limit=500, cursor=None):
            return SimpleNamespace(
                items=[
                    SimpleNamespace(id="financialinstrument:fac", name="2021 Credit Facility", type="FinancialInstrument", aliases=[]),
                    SimpleNamespace(id="termvalue:2026", name="January 31, 2026", type="TermValue", aliases=[]),
                    SimpleNamespace(id="termvalue:2027", name="January 31, 2027", type="TermValue", aliases=[]),
                ],
                next_cursor=None,
            )

    class FakeStore:
        async def match_nodes(self, ns, label, limit=1000, id_gt=None):
            if id_gt is not None:
                return []
            return [
                {"id": "ev1", "target_id": "rel:1", "source_id": "AMT_10k_2022.pdf::p50::c1", "source_version": "sv1"},
                {"id": "ev2", "target_id": "rel:2", "source_id": "AMT_10k_2023.pdf::p52::c1", "source_version": "sv2"},
            ]

        async def match_edges(self, ns, *, from_label, to_label, from_in, type, current_only=False, limit=200):
            if type != "MATURES_ON":
                return []
            return [
                {
                    "from_id": "financialinstrument:fac",
                    "to_id": "termvalue:2026",
                    "type": "MATURES_ON",
                    "props": {"id": "rel:1", "event_time": "2022-12-31", "invalidated_at": "2023-12-31", "invalidated_by": "rel:2", "source_version": "sv1"},
                },
                {
                    "from_id": "financialinstrument:fac",
                    "to_id": "termvalue:2027",
                    "type": "MATURES_ON",
                    "props": {"id": "rel:2", "event_time": "2023-12-31", "invalidated_at": None, "source_version": "sv2"},
                },
            ]

    fake_graph = SimpleNamespace(namespace="test_ns", entities=FakeEntitiesAPI(), store=FakeStore())
    embedder = LocalSentenceEmbedder("stub-model", encoder=StubEncoder())
    ret = FilingGraphRetriever(fake_graph, chunks, embedder)
    chains = asyncio.run(ret.get_temporal_history(["financialinstrument:fac"]))
    assert len(chains) == 1
    ch = chains[0]
    assert ch["has_superseded"] is True
    assert ch["changed_target"] is True
    assert ch["version_count"] == 2
    assert ch["versions"][0].is_current is False
    assert ch["versions"][0].to_name == "January 31, 2026"
    assert ch["versions"][0].source_uids == ["AMT_10k_2022.pdf::p50::c1"]
    assert ch["versions"][1].is_current is True
    assert ch["versions"][1].to_name == "January 31, 2027"


def test_strict_graph_errors_surface_instead_of_silent_fallback():
    import asyncio
    from types import SimpleNamespace

    chunks = _mini_corpus()

    class FakeEntitiesAPI:
        async def list(self, limit=500, cursor=None):
            return SimpleNamespace(
                items=[SimpleNamespace(id="company:amt", name="AMT", type="Company", aliases=[])],
                next_cursor=None,
            )

    class FakeStore:
        async def match_nodes(self, ns, label, limit=1000, id_gt=None):
            return []

    class BrokenGraph:
        namespace = "test_ns"
        entities = FakeEntitiesAPI()
        store = FakeStore()

        async def neighbors(self, *a, **kw):
            raise ConnectionError("HydraDB unreachable")

        async def find_path(self, *a, **kw):
            raise ConnectionError("HydraDB unreachable")

    embedder = LocalSentenceEmbedder("stub-model", encoder=StubEncoder())
    ret = FilingGraphRetriever(BrokenGraph(), chunks, embedder)

    with pytest.raises(RuntimeError, match="neighbors"):
        asyncio.run(ret.retrieve("AMT credit facility", graph_mode="full", strict_graph_errors=True))

    degraded_out = asyncio.run(ret.retrieve("AMT credit facility", graph_mode="full", strict_graph_errors=False))
    assert degraded_out.degraded is True
    assert any("neighbors" in err for err in degraded_out.graph_errors)


def test_api_query_abstains_without_calling_llm_when_unanswerable():
    import asyncio
    from types import SimpleNamespace
    from filinggraph import api
    from filinggraph.graph_store import GraphRetrievalOutput

    called = {"qa": 0}

    class FakeRetriever:
        async def retrieve(self, *args, **kwargs):
            return GraphRetrievalOutput(
                chunks=[],
                chunk_scores=[],
                context="",
                graph_edges=[],
                connecting_paths=[],
                superseded_edges=[],
                seed_entities=[],
                answerability={"verdict": "unanswerable", "missing": ["entity:unknown"], "connected": False},
                retrieval_s=0.01,
            )

    class FakeLLM:
        async def answer_question(self, *args, **kwargs):
            called["qa"] += 1
            raise AssertionError("QA LLM must NOT be called when unanswerable")

    api.app.state.cfg = SimpleNamespace(top_k_chunks=6, max_context_chars=30000)
    api.app.state.retriever = FakeRetriever()
    api.app.state.qa_llm = FakeLLM()

    resp = asyncio.run(api.query(api.QueryRequest(question="Unrelated query with no evidence", as_of="2020-12-31")))
    assert resp["abstained"] is True
    assert resp["cost_usd"] == 0.0
    assert called["qa"] == 0
    assert "Insufficient verified SEC 10-K evidence" in resp["answer"]


def test_llm_client_records_wall_time_attempts_and_cost_source():
    import asyncio
    import httpx
    from filinggraph.llm import OpenAICompatClient

    calls = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, text="temporary upstream error")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Verified answer"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 25, "cost": 0.00042},
            },
        )

    async def _run():
        client = OpenAICompatClient(
            base_url="https://example.test/v1",
            api_key="k",
            model="m",
            price_in_per_m=0.5,
            price_out_per_m=1.5,
            max_retries=3,
        )
        await client.aclose()
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://example.test/v1")
        try:
            return await client.complete(system="s", user="u")
        finally:
            await client.aclose()

    res = asyncio.run(_run())
    assert res.attempts == 2
    assert res.cost_source == "provider"
    assert res.cost_usd == pytest.approx(0.00042)
    assert res.latency_s >= 1.5  # includes retry backoff wall-clock time


# ---------- report rendering ----------

def test_report_generates_md_and_png(tmp_path):
    from filinggraph.report import render_chart, render_markdown

    payload = json.loads(Path("results/eval_results.json").read_text())
    md = render_markdown(payload)
    assert "Strict Acc" in md and "vector_rag" in md and "cross_company" in md
    for line in md.splitlines():
        if line.startswith("| Arm | N |"):
            assert line.count("|") - 1 == 16
        if line.startswith("|-") and set(line) <= set("|-| "):
            assert line.count("|") - 1 in (6, 9, 16)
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


def test_api_timeline_returns_changed_target_chains():
    import asyncio
    from types import SimpleNamespace
    from filinggraph import api
    from filinggraph.graph_store import GraphPathEdge

    class FakeGraph:
        async def neighbors(self, eid, **kwargs):
            return SimpleNamespace(
                neighbors=[SimpleNamespace(entity=SimpleNamespace(id="financialinstrument:fac"))]
            )

    class FakeRetriever:
        chunk_by_uid = {}
        _entities_by_id = {
            "company:amt": SimpleNamespace(id="company:amt", name="AMT", type="Company", aliases=[]),
            "financialinstrument:fac": SimpleNamespace(id="financialinstrument:fac", name="2021 Credit Facility", type="FinancialInstrument", aliases=[]),
        }

        async def load_catalog(self):
            return None

        async def get_temporal_history(self, entity_ids, rel_types=None, as_of=None, issuer_ticker=None):
            return [
                {
                    "from_id": "financialinstrument:fac",
                    "from_name": "2021 Credit Facility",
                    "relation_type": "MATURES_ON",
                    "current_to_name": "July 1, 2026",
                    "version_count": 2,
                    "has_superseded": True,
                    "changed_target": True,
                    "versions": [
                        GraphPathEdge(
                            from_id="financialinstrument:fac",
                            from_name="2021 Credit Facility",
                            relation_type="MATURES_ON",
                            to_id="termvalue:2025",
                            to_name="June 30, 2025",
                            event_time="2022-12-31",
                            invalidated_at="2023-12-31",
                            is_current=False,
                            relation_id="rel:1",
                            source_uids=["AMT_10k_2022.pdf::page_49::chunk_1"],
                        ),
                        GraphPathEdge(
                            from_id="financialinstrument:fac",
                            from_name="2021 Credit Facility",
                            relation_type="MATURES_ON",
                            to_id="termvalue:2026",
                            to_name="July 1, 2026",
                            event_time="2023-12-31",
                            invalidated_at=None,
                            is_current=True,
                            relation_id="rel:2",
                            source_uids=["AMT_10k_2023.pdf::page_52::chunk_1"],
                        ),
                    ],
                }
            ]

    api.app.state.graph = FakeGraph()
    api.app.state.retriever = FakeRetriever()
    resp = asyncio.run(api.timeline(entity="AMT"))
    assert resp["entity"] == "company:amt"
    assert resp["superseded_chains"] == 1
    assert resp["changed_target_chains"] == 1
    assert resp["timeline"][0]["versions"][0]["source_uids"] == ["AMT_10k_2022.pdf::page_49::chunk_1"]


def test_api_chunk_endpoint_found_and_404():
    import asyncio
    from fastapi import HTTPException
    from filinggraph import api

    c = _chunk("AMT_10k_2023.pdf::page_52::chunk_1", "Facility text here")
    api.app.state.chunks = [c]
    got = asyncio.run(api.chunk_detail(c.chunk_uid))
    assert got["chunk_uid"] == c.chunk_uid
    assert got["text"] == "Facility text here"
    with pytest.raises(HTTPException) as exc:
        asyncio.run(api.chunk_detail("nonexistent::page_1::chunk_1"))
    assert exc.value.status_code == 404


# ---------- api cache / rate limit / validation ----------


def test_query_request_validation():
    from filinggraph import api

    req = api.QueryRequest(question="  What is AMT's leverage?  ")
    assert req.question == "What is AMT's leverage?"
    assert req.as_of is None

    assert api.QueryRequest(question="q", as_of="").as_of is None
    assert api.QueryRequest(question="q", as_of="   ").as_of is None
    assert api.QueryRequest(question="q", as_of="2024-01-31").as_of == "2024-01-31"

    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        api.QueryRequest(question="x" * 601)
    with pytest.raises(ValidationError):
        api.QueryRequest(question="   ")
    with pytest.raises(ValidationError):
        api.QueryRequest(question="q", as_of="01/31/2024")
    with pytest.raises(ValidationError):
        api.QueryRequest(question="q", as_of="2024-1-1")
    with pytest.raises(ValidationError):
        api.QueryRequest(question="q", as_of="2024-13-99")


def test_query_response_cache_hit_miss_normalization_ttl_lru_and_degraded():
    from filinggraph import api

    cache = api.QueryResponseCache(max_entries=2, ttl_s=21600.0)
    req = api.QueryRequest(question="  What   IS amt's   Leverage? ", as_of="2024-01-31")
    key = api.QueryResponseCache.key_for(req)
    assert key == ("what is amt's leverage?", "2024-01-31", False)

    payload = {"answer": "x", "degraded": False}
    cache.put(key, payload)
    hit = cache.get(key)
    assert hit is not None and hit["cached"] is True and hit["answer"] == "x"
    # stored payload keeps cached=False; mutation of returned copy does not leak
    hit["answer"] = "mutated"
    assert cache.get(key)["answer"] == "x"

    miss_key = api.QueryResponseCache.key_for(api.QueryRequest(question="other"))
    assert cache.get(miss_key) is None

    # degraded payloads are never stored
    cache.put(miss_key, {"answer": "bad", "degraded": True})
    assert cache.get(miss_key) is None

    # LRU eviction at max_entries=2
    k1 = api.QueryResponseCache.key_for(api.QueryRequest(question="a"))
    k2 = api.QueryResponseCache.key_for(api.QueryRequest(question="b"))
    k3 = api.QueryResponseCache.key_for(api.QueryRequest(question="c"))
    cache.put(k1, {"answer": "1"})
    cache.put(k2, {"answer": "2"})
    cache.put(k3, {"answer": "3"})  # evicts least-recently-used
    assert len(cache._data) == 2
    evicted = [k for k in (k1, k2) if cache.get(k) is None]
    assert len(evicted) == 1
    assert cache.get(k3) is not None

    # TTL expiry
    fast = api.QueryResponseCache(ttl_s=0.0)
    fast.put(key, {"answer": "x"})
    assert fast.get(key) is None


def _stub_api_state(llm_calls, degraded=False):
    from types import SimpleNamespace
    from filinggraph import api
    from filinggraph.graph_store import GraphRetrievalOutput

    class FakeRetriever:
        async def retrieve(self, *args, **kwargs):
            return GraphRetrievalOutput(
                chunks=[_chunk("AMT_10k_2024.pdf::page_1::chunk_1", "chunk text")],
                chunk_scores=[0.9],
                context="ctx",
                graph_edges=[],
                connecting_paths=[],
                superseded_edges=[],
                seed_entities=[],
                answerability={"verdict": "answerable", "missing": [], "connected": True},
                retrieval_s=0.01,
                degraded=degraded,
                graph_errors=["boom"] if degraded else [],
            )

    class FakeLLM:
        async def answer_question(self, *args, **kwargs):
            llm_calls["qa"] += 1
            return SimpleNamespace(
                content="Stub answer",
                cost_usd=0.001,
                prompt_tokens=10,
                completion_tokens=5,
                cost_source="pricing",
            )

    api.app.state.cfg = SimpleNamespace(top_k_chunks=6, max_context_chars=30000)
    api.app.state.retriever = FakeRetriever()
    api.app.state.qa_llm = FakeLLM()


def test_api_query_rate_limit_429_and_cached_hit_skips_llm_quota():
    import asyncio
    from fastapi import HTTPException
    from filinggraph import api

    llm_calls = {"qa": 0}
    _stub_api_state(llm_calls)
    api.app.state.query_cache = api.QueryResponseCache()
    api.app.state.rate_limiter = api.SlidingWindowLimiter(
        total_per_minute=100, llm_per_minute=1, llm_per_hour=100
    )

    q1 = api.QueryRequest(question="What is AMT total debt?")
    r1 = asyncio.run(api.query(q1))
    assert r1["cached"] is False
    assert llm_calls["qa"] == 1

    # cached repeat does not consume the uncached LLM quota
    r2 = asyncio.run(api.query(api.QueryRequest(question=" what   is AMT   total debt? ")))
    assert r2["cached"] is True
    assert llm_calls["qa"] == 1

    # a fresh uncached question exceeds llm_per_minute=1 -> 429 + Retry-After
    with pytest.raises(HTTPException) as exc:
        asyncio.run(api.query(api.QueryRequest(question="What is SPG occupancy?")))
    assert exc.value.status_code == 429
    assert exc.value.headers["Retry-After"]
    assert "Rate limit exceeded" in exc.value.detail
    assert llm_calls["qa"] == 1


def test_api_query_total_rate_limit_429():
    import asyncio
    from fastapi import HTTPException
    from filinggraph import api

    llm_calls = {"qa": 0}
    _stub_api_state(llm_calls)
    api.app.state.query_cache = api.QueryResponseCache()
    api.app.state.rate_limiter = api.SlidingWindowLimiter(
        total_per_minute=1, llm_per_minute=100, llm_per_hour=100
    )
    asyncio.run(api.query(api.QueryRequest(question="first question")))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(api.query(api.QueryRequest(question="first question")))
    assert exc.value.status_code == 429


def test_api_query_degraded_not_cached():
    import asyncio
    from filinggraph import api

    llm_calls = {"qa": 0}
    _stub_api_state(llm_calls, degraded=True)
    api.app.state.query_cache = api.QueryResponseCache()
    api.app.state.rate_limiter = api.SlidingWindowLimiter()
    r = asyncio.run(api.query(api.QueryRequest(question="degraded run")))
    assert r["degraded"] is True
    key = api.QueryResponseCache.key_for(api.QueryRequest(question="degraded run"))
    assert api.app.state.query_cache.get(key) is None


def test_vercel_json_structure():
    import json as _json
    from filinggraph.config import ROOT_DIR

    cfg = _json.loads((ROOT_DIR / "vercel.json").read_text(encoding="utf-8"))
    assert cfg["outputDirectory"] == "web"
    rw = cfg["rewrites"]
    assert any(
        r["source"] == "/api/:path*"
        and r["destination"] == "https://filinggraph.158-180-57-167.sslip.io/api/:path*"
        for r in rw
    )


def _timeline_stub_state():
    from types import SimpleNamespace
    from filinggraph import api

    class FakeRetriever:
        _entities_by_id = {
            "company:amt": SimpleNamespace(
                id="company:amt", name="AMT", type="Company", aliases={}
            )
        }

        async def load_catalog(self):
            return None

        async def get_temporal_history(self, entity_ids, rel_types=None, as_of=None, issuer_ticker=None):
            return []

    api.app.state.retriever = FakeRetriever()


def test_api_timeline_404_when_neighbors_not_found():
    import asyncio
    from fastapi import HTTPException
    from selfgraph.errors import NotFoundError
    from filinggraph import api

    class FakeGraph:
        async def neighbors(self, eid, **kwargs):
            raise NotFoundError("entity", eid)

    _timeline_stub_state()
    api.app.state.graph = FakeGraph()
    with pytest.raises(HTTPException) as exc:
        asyncio.run(api.timeline(entity="AMT"))
    assert exc.value.status_code == 404
    assert "not found in graph" in exc.value.detail


def test_api_timeline_as_of_validation():
    import asyncio
    from types import SimpleNamespace
    from fastapi import HTTPException
    from filinggraph import api

    class FakeGraph:
        async def neighbors(self, eid, **kwargs):
            return SimpleNamespace(neighbors=[])

    _timeline_stub_state()
    api.app.state.graph = FakeGraph()

    for bad in ("bad", "2024-99-99", "2024-1-1", "31/12/2024"):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(api.timeline(entity="AMT", as_of=bad))
        assert exc.value.status_code == 422
        assert "YYYY-MM-DD" in exc.value.detail

    resp = asyncio.run(api.timeline(entity="AMT", as_of=""))
    assert resp["as_of"] is None
    resp = asyncio.run(api.timeline(entity="AMT", as_of="   "))
    assert resp["as_of"] is None
    resp = asyncio.run(api.timeline(entity="AMT", as_of="  2024-05-01  "))
    assert resp["as_of"] == "2024-05-01"


def test_api_health_namespace_populated(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from filinggraph import api

    class FakeResp:
        status_code = 200

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url):
            return FakeResp()

    monkeypatch.setattr(api.httpx, "AsyncClient", FakeClient)

    class FakeStore:
        def __init__(self, rows):
            self.rows = rows

        async def match_nodes(self, ns, label, limit=1):
            return self.rows

    api.app.state.cfg = SimpleNamespace(
        hydradb_namespace="test_ns", llm_model="m", llm_fallback_model="fb", judge_model="j"
    )
    api.app.state.retriever = SimpleNamespace(
        _catalog_loaded=True, _entities_by_id={}, _source_by_sv={}
    )
    api.app.state.chunks = []

    api.app.state.graph = SimpleNamespace(store=FakeStore([{"id": "entity:x"}]))
    resp = asyncio.run(api.health())
    assert resp["status"] == "ok"
    assert resp["hydradb_ready"] is True
    assert resp["hydradb_namespace_populated"] is True

    api.app.state.graph = SimpleNamespace(store=FakeStore([]))
    resp = asyncio.run(api.health())
    assert resp["status"] == "degraded"
    assert resp["hydradb_namespace_populated"] is False

    api.app.state.graph = None
    resp = asyncio.run(api.health())
    assert resp["status"] == "degraded"
    assert resp["hydradb_namespace_populated"] is False


def _mock_llm(handler, **kwargs):
    import httpx
    from filinggraph.llm import OpenAICompatClient

    kwargs.setdefault("base_url", "https://llm.test")
    kwargs.setdefault("api_key", "k")
    kwargs.setdefault("model", "primary/model")
    kwargs.setdefault("price_in_per_m", 0.0)
    kwargs.setdefault("price_out_per_m", 0.0)
    client = OpenAICompatClient(**kwargs)
    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="https://llm.test"
    )
    return client


def _ok_response(model_seen):
    import httpx

    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": f"answer-from-{model_seen}"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        },
    )


def test_llm_403_fails_fast_and_uses_fallback_model():
    import asyncio
    import httpx

    calls: list[str] = []

    def handler(request):
        calls.append(request.content and json.loads(request.content)["model"])
        if calls[-1] == "primary/model":
            return httpx.Response(403, json={"error": "access_expired"})
        return _ok_response(calls[-1])

    client = _mock_llm(handler, max_retries=10, fallback_model="fallback/model")
    res = asyncio.run(client.complete(system="s", user="u"))
    assert res.content == "answer-from-fallback/model"
    assert res.attempts == 2
    assert calls == ["primary/model", "fallback/model"]


def test_llm_403_without_fallback_raises_after_single_attempt():
    import asyncio
    import httpx

    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(403, json={"error": "access_expired"})

    client = _mock_llm(handler, max_retries=10)
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(client.complete(system="s", user="u"))
    assert len(calls) == 1
    assert "1 attempts" in str(exc.value)


def test_llm_empty_content_rejected():
    import asyncio
    import httpx

    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": ""}}], "usage": {}},
        )

    client = _mock_llm(handler, max_retries=2)
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(client.complete(system="s", user="u"))
    assert len(calls) == 2
    assert "empty content" in str(exc.value)


def test_llm_reasoning_effort_in_payload():
    import asyncio
    import httpx

    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return _ok_response("m")

    client = _mock_llm(handler, reasoning_effort="none")
    asyncio.run(client.complete(system="s", user="u"))
    assert seen[0]["reasoning"] == {"effort": "none"}


def test_qualify_issuer_instruments():
    from filinggraph.graph_store import qualify_issuer_instruments

    facts = {
        "entities": [
            {"type": "FinancialInstrument", "name": "2021 Credit Facility"},
            {"type": "FinancialInstrument", "name": "LIBOR"},
            {"type": "FinancialInstrument", "name": "SOFR"},
            {"type": "FinancialInstrument", "name": "AMT Senior Notes"},
            {"type": "FinancialMetric", "name": "Revenue"},
        ],
        "relations": [
            {"from_entity": "2021 Credit Facility", "type": "MATURES_ON", "to_entity": "January 31, 2026"},
            {"from_entity": "LIBOR", "type": "IMPACTS", "to_entity": "AMT"},
        ],
    }
    out = qualify_issuer_instruments(facts, "AMT")
    names = [e["name"] for e in out["entities"]]
    assert "AMT 2021 Credit Facility" in names
    assert "LIBOR" in names and "SOFR" in names
    assert "AMT Senior Notes" in names
    assert "Revenue" in names
    assert out["relations"][0]["from_entity"] == "AMT 2021 Credit Facility"
    assert out["relations"][1]["from_entity"] == "LIBOR"


def test_complete_chunk_uids_respects_budget():
    from filinggraph.vector_rag import complete_chunk_uids

    chunks = [
        _chunk("AMT_10k_2023.pdf::p1::c1", "short text", "AMT", 2023),
        _chunk("AMT_10k_2023.pdf::p2::c1", "short text", "AMT", 2023),
    ]
    all_uids = {c.chunk_uid for c in chunks}
    assert complete_chunk_uids(chunks, 30_000) == all_uids
    tiny = complete_chunk_uids(chunks, 10)
    assert len(tiny) < len(all_uids)


def test_pct_ratio_single_rounding():
    from filinggraph.report import _pct_ratio

    assert _pct_ratio(74, 371) == "19.9%"
    assert _pct_ratio(155, 371) == "41.8%"
    assert _pct_ratio(None, 371) == "n/a"


def test_ingest_fail_closed_exit_code():
    from filinggraph.ingest import _exit_code

    assert _exit_code({"failed": 0}, allow_partial=False) == 0
    assert _exit_code({"failed": 3}, allow_partial=False) == 1
    assert _exit_code({"failed": 3}, allow_partial=True) == 0


def _temporal_fake_graph(edges, evidence_rows):
    from types import SimpleNamespace

    class FakeEntitiesAPI:
        async def list(self, limit=500, cursor=None):
            return SimpleNamespace(
                items=[
                    SimpleNamespace(id="financialinstrument:fac", name="2021 Credit Facility", type="FinancialInstrument", aliases=[]),
                    SimpleNamespace(id="termvalue:2026", name="January 31, 2026", type="TermValue", aliases=[]),
                    SimpleNamespace(id="termvalue:2027", name="January 31, 2027", type="TermValue", aliases=[]),
                ],
                next_cursor=None,
            )

    class FakeStore:
        async def match_nodes(self, ns, label, limit=1000, id_gt=None):
            if id_gt is not None:
                return []
            return evidence_rows

        async def match_edges(self, ns, *, from_label, to_label, from_in, type, current_only=False, limit=200):
            if type != "MATURES_ON":
                return []
            return edges

    return SimpleNamespace(namespace="test_ns", entities=FakeEntitiesAPI(), store=FakeStore())


def _temporal_edges_and_evidence():
    edges = [
        {
            "from_id": "financialinstrument:fac",
            "to_id": "termvalue:2026",
            "type": "MATURES_ON",
            "props": {"id": "rel:1", "event_time": "2022-12-31", "invalidated_at": "2023-12-31", "invalidated_by": "rel:2"},
        },
        {
            "from_id": "financialinstrument:fac",
            "to_id": "termvalue:2027",
            "type": "MATURES_ON",
            "props": {"id": "rel:2", "event_time": "2023-12-31", "invalidated_at": None},
        },
    ]
    evidence = [
        {"id": "ev1", "target_id": "rel:1", "source_id": "AMT_10k_2022.pdf::p50::c1", "source_version": "sv1"},
        {"id": "ev2", "target_id": "rel:2", "source_id": "AMT_10k_2023.pdf::p52::c1", "source_version": "sv2"},
        {"id": "ev3", "target_id": "rel:2", "source_id": "AMT_10k_2024.pdf::p60::c1", "source_version": "sv3"},
    ]
    return edges, evidence


def test_temporal_history_as_of_interval_and_uid_filtering():
    import asyncio

    chunks = [
        _chunk("AMT_10k_2022.pdf::p50::c1", "Facility matures January 31, 2026", "AMT", 2022),
        _chunk("AMT_10k_2023.pdf::p52::c1", "Facility extended to January 31, 2027", "AMT", 2023),
        _chunk("AMT_10k_2024.pdf::p60::c1", "Facility re-mentioned in 2024 filing", "AMT", 2024),
    ]
    edges, evidence = _temporal_edges_and_evidence()
    fake_graph = _temporal_fake_graph(edges, evidence)
    embedder = LocalSentenceEmbedder("stub-model", encoder=StubEncoder())
    ret = FilingGraphRetriever(fake_graph, chunks, embedder)

    chains = asyncio.run(ret.get_temporal_history(["financialinstrument:fac"], as_of="2022-12-31"))
    assert len(chains) == 1
    ch = chains[0]
    assert ch["active_at_cutoff"] is True
    assert ch["current_to_name"] == "January 31, 2026"
    assert ch["versions"][0].is_current is True
    # Edge valid only from 2023-12-31 is invisible at the 2022 cutoff
    assert ch["version_count"] == 1
    # No FY2023/FY2024 source uids may leak into the 2022 cutoff
    all_uids = [u for v in ch["versions"] for u in v.source_uids]
    assert all("2022" in u for u in all_uids), all_uids

    chains = asyncio.run(ret.get_temporal_history(["financialinstrument:fac"], as_of="2023-12-31"))
    assert chains[0]["current_to_name"] == "January 31, 2027"
    assert chains[0]["versions"][1].is_current is True
    all_uids = [u for v in chains[0]["versions"] for u in v.source_uids]
    assert not any("2024" in u for u in all_uids), all_uids


def test_temporal_history_issuer_isolation():
    import asyncio

    chunks = [
        _chunk("AMT_10k_2022.pdf::p50::c1", "AMT facility maturity", "AMT", 2022),
        _chunk("SPG_10k_2022.pdf::p6::c1", "SPG facility maturity", "SPG", 2022),
    ]
    edges, _ = _temporal_edges_and_evidence()
    # All evidence on these edges comes from SPG chunks only
    evidence = [
        {"id": "ev1", "target_id": "rel:1", "source_id": "SPG_10k_2022.pdf::p6::c1", "source_version": "sv1"},
        {"id": "ev2", "target_id": "rel:2", "source_id": "SPG_10k_2022.pdf::p6::c1", "source_version": "sv2"},
    ]
    fake_graph = _temporal_fake_graph(edges, evidence)
    embedder = LocalSentenceEmbedder("stub-model", encoder=StubEncoder())
    ret = FilingGraphRetriever(fake_graph, chunks, embedder)

    assert asyncio.run(
        ret.get_temporal_history(["financialinstrument:fac"], issuer_ticker="AMT")
    ) == []
    chains = asyncio.run(
        ret.get_temporal_history(["financialinstrument:fac"], issuer_ticker="SPG")
    )
    assert len(chains) == 1


def test_api_query_returns_503_with_evidence_when_llm_fails():
    import asyncio
    from types import SimpleNamespace
    from filinggraph import api

    class FailingLLM:
        async def answer_question(self, question, context):
            raise RuntimeError("upstream 403 access_expired")

    class FakeRetriever:
        _catalog_loaded = True

        async def retrieve(self, question, **kwargs):
            return SimpleNamespace(
                chunks=[_chunk("AMT_10k_2023.pdf::p52::c1", "facility extended", "AMT", 2023)],
                chunk_scores=[0.9],
                context="ctx",
                graph_edges=[],
                supplied_graph_edges=[],
                connecting_paths=[[{"from_id": "a", "to_id": "b", "relation_type": "MATURES_ON"}]],
                superseded_edges=[],
                seed_entities=["company:amt"],
                answerability={"verdict": "answerable"},
                retrieved_uid_set=set(),
                degraded=False,
                graph_errors=[],
                retrieval_s=0.01,
            )

        async def load_catalog(self):
            return None

    api.app.state.retriever = FakeRetriever()
    api.app.state.qa_llm = FailingLLM()
    api.app.state.cfg = SimpleNamespace(top_k_chunks=6, max_context_chars=30000)
    api.app.state.chunks = []
    api.app.state.query_cache = api.QueryResponseCache(max_entries=4, ttl_s=60)

    resp = asyncio.run(
        api.query(
            api.QueryRequest(question="How did the facility change?", as_of=None),
            SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={}),
        )
    )
    assert resp.status_code == 503
    body = json.loads(resp.body.decode())
    assert body["degraded"] is True
    assert "access_expired" in body["llm_error"]
    assert body["connecting_paths"] == [[{"from_id": "a", "to_id": "b", "relation_type": "MATURES_ON"}]]
    assert body["seed_entities"] == ["company:amt"]
    assert body["sources"][0]["chunk_uid"] == "AMT_10k_2023.pdf::p52::c1"
    assert body["answerability"]["verdict"] == "answerable"


def test_load_catalog_concurrent_reload_never_shows_empty():
    import asyncio
    from types import SimpleNamespace

    chunks = [_chunk("AMT_10k_2022.pdf::p50::c1", "facility text", "AMT", 2022)]

    ent = SimpleNamespace(id="financialinstrument:fac", name="2021 Credit Facility", type="FinancialInstrument", aliases=[])

    class FakeEntitiesAPI:
        async def list(self, limit=500, cursor=None):
            await asyncio.sleep(0.001)
            return SimpleNamespace(items=[ent], next_cursor=None)

    class FakeStore:
        async def match_nodes(self, ns, label, limit=1000, id_gt=None):
            await asyncio.sleep(0.001)
            if id_gt is not None:
                return []
            return [{"id": "ev1", "target_id": "rel:1", "source_id": "AMT_10k_2022.pdf::p50::c1", "source_version": "sv1"}]

    fake_graph = SimpleNamespace(namespace="test_ns", entities=FakeEntitiesAPI(), store=FakeStore())
    embedder = LocalSentenceEmbedder("stub-model", encoder=StubEncoder())
    ret = FilingGraphRetriever(fake_graph, chunks, embedder, catalog_ttl_s=0.0)

    async def reader():
        for _ in range(30):
            if ret._catalog_loaded:
                assert ret._entities_by_id, "entities_by_id observed empty after swap"
                assert ret._evidence_by_target, "evidence_by_target observed empty after swap"
                assert ret._alias_index, "alias_index observed empty after swap"
            await asyncio.sleep(0)

    async def reloader():
        for _ in range(5):
            await ret.load_catalog(force=True)
            await asyncio.sleep(0)

    async def runner():
        await asyncio.gather(reloader(), reader(), reader(), reader())

    asyncio.run(runner())
    assert ret._catalog_loaded is True
    assert "financialinstrument:fac" in ret._entities_by_id
