"""FastAPI surface for FilingGraph: health, presets, query, timeline, benchmark."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import os

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from .config import DATA_DIR, RESULTS_DIR, ROOT_DIR, Settings, load_settings
from .corpus import BenchmarkQuestion, FilingChunk, load_corpus, load_questions, select_stratified_questions
from .graph_store import FilingGraphRetriever, LocalSentenceEmbedder, open_selfgraph
from .llm import OpenAICompatClient, build_qa_client
from .vector_rag import FairVectorRAGIndex

TEMPORAL_REL_TYPES = ("MATURES_ON", "HAS_CAPACITY", "RENAMED_TO", "HAS_REDEMPTION_TERM", "MODIFIES")


class QueryRequest(BaseModel):
    question: str
    as_of: str | None = None
    compare_vector: bool = False


def _tickers_of(q: BenchmarkQuestion) -> list[str]:
    out: list[str] = []
    for uid in q.gold_chunk_uids:
        t = uid.split("_10k_", 1)[0]
        if t not in out:
            out.append(t)
    return out


def _rel_version_payload(v: Any) -> dict[str, Any]:
    source_uids = [
        ev.source_id
        for ev in (getattr(v, "evidence", None) or [])
        if getattr(ev, "source_id", None)
    ]
    if not source_uids:
        source_uids = list(getattr(v, "source_ids", getattr(v, "source_uids", [])) or [])
    return {
        "revision": getattr(v, "revision", 1),
        "event_time": str(v.event_time) if getattr(v, "event_time", None) else None,
        "is_current": bool(getattr(v, "is_current", True)),
        "invalidated_at": str(v.invalidated_at) if getattr(v, "invalidated_at", None) else None,
        "properties": dict(getattr(v, "properties", {}) or {}),
        "source_uids": source_uids,
    }


def _source_payload(c: FilingChunk, idx: int, score: float | None = None) -> dict[str, Any]:
    return {
        "rank": idx,
        "chunk_uid": c.chunk_uid,
        "source_file": c.source_file,
        "ticker": c.ticker,
        "company_name": c.company_name,
        "fiscal_year": c.fiscal_year,
        "page_id": c.page_id,
        "chunk_id": c.chunk_id,
        "score": round(float(score), 4) if score is not None else None,
        "excerpt": c.text[:480],
    }


def _edge_payload(e: Any) -> dict[str, Any]:
    if isinstance(e, dict):
        return e
    return {
        "from_id": getattr(e, "from_id", None),
        "from_name": getattr(e, "from_name", None),
        "relation_type": getattr(e, "relation_type", None),
        "to_id": getattr(e, "to_id", None),
        "to_name": getattr(e, "to_name", None),
        "event_time": getattr(e, "event_time", None),
        "is_current": getattr(e, "is_current", None),
        "invalidated_at": getattr(e, "invalidated_at", None),
        "properties": getattr(e, "properties", {}),
        "source_uids": getattr(e, "source_uids", []),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg: Settings = load_settings()
    chunks: list[FilingChunk] = load_corpus()
    questions: list[BenchmarkQuestion] = load_questions()

    encoder = SentenceTransformer(cfg.embed_model)
    embedder = LocalSentenceEmbedder(cfg.embed_model, encoder=encoder)
    vindex = FairVectorRAGIndex(chunks, model_name=cfg.embed_model, encoder=encoder)
    qa_llm = build_qa_client(cfg)

    graph_cm = open_selfgraph(cfg, embedder=embedder)
    graph = await graph_cm.__aenter__()
    retriever = FilingGraphRetriever(graph, chunks, embedder)

    app.state.cfg = cfg
    app.state.chunks = chunks
    app.state.questions = questions
    app.state.encoder = encoder
    app.state.embedder = embedder
    app.state.vindex = vindex
    app.state.qa_llm = qa_llm
    app.state.graph = graph
    app.state.retriever = retriever

    yield

    await graph_cm.__aexit__(None, None, None)
    await qa_llm.aclose()


app = FastAPI(title="FilingGraph", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost", "http://localhost:*", "http://127.0.0.1", "http://127.0.0.1:*"],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    cfg: Settings = app.state.cfg
    hydradb_ready = False
    try:
        async with httpx.AsyncClient(timeout=3.0) as c:
            admin_url = os.environ.get("HYDRADB_ADMIN_URL", "http://127.0.0.1:19090")
            r = await c.get(f"{admin_url.rstrip('/')}/readyz")
            hydradb_ready = r.status_code == 200
    except Exception:
        hydradb_ready = False

    graph_counts: dict[str, Any] = {}
    retriever: FilingGraphRetriever = app.state.retriever
    summary_path = RESULTS_DIR / "ingest_summary.json"
    if summary_path.is_file():
        try:
            graph_counts = dict(json.loads(summary_path.read_text(encoding="utf-8")).get("graph_counts") or {})
        except Exception:
            graph_counts = {}
    if retriever._catalog_loaded:
        graph_counts["entities"] = len(retriever._entities_by_id)
        graph_counts["sources"] = len(retriever._source_by_sv) or graph_counts.get("sources", 0)
    elif not graph_counts:
        try:
            readiness = await app.state.graph.readiness()
            graph_counts = dict(readiness.counts)
        except Exception:
            graph_counts = {}

    return {
        "status": "ok",
        "hydradb_ready": hydradb_ready,
        "namespace": cfg.hydradb_namespace,
        "graph_counts": graph_counts,
        "corpus_chunks": len(app.state.chunks),
        "qa_model": cfg.llm_model,
        "judge_model": cfg.judge_model,
    }


@app.get("/api/presets")
async def presets() -> dict[str, Any]:
    questions: list[BenchmarkQuestion] = app.state.questions
    stratified = {q.id for q in select_stratified_questions(questions, n_per_topology=20, seed=42)}

    out: list[dict[str, Any]] = []
    for topo in ("cross_company", "cross_year", "intra_doc"):
        pool = [q for q in questions if q.topology == topo]
        pool.sort(key=lambda q: (q.id not in stratified, q.id))
        for q in pool[:3]:
            out.append(
                {
                    "id": q.id,
                    "question": q.question,
                    "topology": q.topology,
                    "hop_count": q.hop_count,
                    "question_type": q.question_type,
                    "tickers": _tickers_of(q),
                }
            )
    return {"presets": out}


@app.post("/api/query")
async def query(req: QueryRequest) -> dict[str, Any]:
    cfg: Settings = app.state.cfg
    retriever: FilingGraphRetriever = app.state.retriever
    qa_llm: OpenAICompatClient = app.state.qa_llm

    t0 = time.perf_counter()
    ret = await retriever.retrieve(
        req.question,
        top_k=cfg.top_k_chunks,
        max_context_chars=cfg.max_context_chars,
        as_of=req.as_of,
        run_answerability=True,
    )
    llm_res = await qa_llm.answer_question(req.question, ret.context)
    latency_s = time.perf_counter() - t0

    vector_comparison: dict[str, Any] | None = None
    if req.compare_vector:
        vindex: FairVectorRAGIndex = app.state.vindex
        vret = vindex.retrieve(req.question, top_k=cfg.top_k_chunks, max_context_chars=cfg.max_context_chars)
        vres = await qa_llm.answer_question(req.question, vret.context)
        vector_comparison = {
            "answer": vres.content,
            "sources": [
                _source_payload(c, i + 1, sc)
                for i, (c, sc) in enumerate(zip(vret.chunks, getattr(vret, "scores", []) or [None] * len(vret.chunks)))
            ],
            "retrieval_s": vret.retrieval_s,
            "cost_usd": vres.cost_usd,
            "prompt_tokens": vres.prompt_tokens,
            "completion_tokens": vres.completion_tokens,
        }

    return {
        "question": req.question,
        "as_of": req.as_of,
        "answer": llm_res.content,
        "answerability": ret.answerability,
        "latency_s": round(latency_s, 3),
        "retrieval_s": round(ret.retrieval_s, 3),
        "cost_usd": llm_res.cost_usd,
        "prompt_tokens": llm_res.prompt_tokens,
        "completion_tokens": llm_res.completion_tokens,
        "sources": [
            _source_payload(c, i + 1, sc)
            for i, (c, sc) in enumerate(zip(ret.chunks, ret.chunk_scores or [None] * len(ret.chunks)))
        ],
        "graph_edges": [_edge_payload(e) for e in ret.graph_edges],
        "connecting_paths": [[_edge_payload(e) for e in p] for p in ret.connecting_paths],
        "superseded_edges": [_edge_payload(e) for e in ret.superseded_edges],
        "seed_entities": ret.seed_entities,
        "vector_comparison": vector_comparison,
    }


@app.get("/api/chunk/{chunk_uid:path}")
async def chunk_detail(chunk_uid: str) -> dict[str, Any]:
    for c in app.state.chunks:
        if c.chunk_uid == chunk_uid:
            return {
                "chunk_uid": c.chunk_uid,
                "source_file": c.source_file,
                "ticker": c.ticker,
                "company_name": c.company_name,
                "fiscal_year": c.fiscal_year,
                "page_id": c.page_id,
                "chunk_id": c.chunk_id,
                "text": c.text,
            }
    raise HTTPException(status_code=404, detail=f"chunk {chunk_uid!r} not found")


@app.get("/api/timeline")
async def timeline(entity: str) -> dict[str, Any]:
    graph = app.state.graph

    # Resolve entity name/ticker -> canonical entity id via the retriever's catalog
    retriever: FilingGraphRetriever = app.state.retriever
    await retriever.load_catalog()
    ent_id: str | None = None
    target = entity.strip().lower()
    for eid, ent in retriever._entities_by_id.items():
        names = [ent.name] + list(ent.aliases or [])
        if target == eid.lower() or any(target == n.strip().lower() for n in names):
            ent_id = eid
            break
    if ent_id is None and ":" not in target:
        candidate = f"company:{target}"
        if candidate in retriever._entities_by_id:
            ent_id = candidate
    if ent_id is None:
        raise HTTPException(status_code=404, detail=f"entity {entity!r} not found in graph catalog")

    nb = await graph.neighbors(ent_id, depth=2, direction="both", limit=120)
    name_of: dict[str, str] = {ent_id: entity}
    for item in nb.neighbors:
        name_of[item.entity.id] = item.entity.name

    timeline_entries: list[dict[str, Any]] = []
    seen_rids: set[str] = set()
    for rel in nb.relations:
        if rel.type not in TEMPORAL_REL_TYPES or rel.id in seen_rids:
            continue
        seen_rids.add(rel.id)
        try:
            versions = await graph.relations.versions(rel.id)
        except Exception:
            versions = [rel]
        fallback_uids = list(retriever._evidence_by_target.get(rel.id, []))
        ver_payloads = []
        for v in versions:
            vp = _rel_version_payload(v)
            if not vp["source_uids"] and fallback_uids:
                vp["source_uids"] = fallback_uids
            ver_payloads.append(vp)
        timeline_entries.append(
            {
                "relation_id": rel.id,
                "relation_type": rel.type,
                "from_name": name_of.get(rel.from_entity, rel.from_entity),
                "to_name": name_of.get(rel.to_entity, rel.to_entity),
                "has_supersession": len(ver_payloads) > 1 or any(not vp["is_current"] for vp in ver_payloads),
                "versions": ver_payloads,
            }
        )
    timeline_entries.sort(key=lambda e: (not e["has_supersession"], -len(e["versions"]), e["from_name"]))
    return {"entity": ent_id, "timeline": timeline_entries[:25]}


@app.get("/api/benchmark")
async def benchmark() -> dict[str, Any]:
    path = RESULTS_DIR / "eval_results.json"
    if not path.is_file():
        path = RESULTS_DIR / "baseline_60.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="no eval results found")

    payload = json.loads(path.read_text(encoding="utf-8"))
    runs: dict[str, list[dict[str, Any]]] = payload.get("runs", {})

    paired_examples: list[dict[str, Any]] = []
    vec = {r["question_id"]: r for r in runs.get("vector_rag", [])}
    fg = {r["question_id"]: r for r in runs.get("filinggraph", [])}

    def _score(v: str) -> float:
        return {"correct": 1.0, "partial": 0.5}.get(v, 0.0)

    if fg:
        qids = [qid for qid, v in vec.items() if v["verdict"] in ("wrong", "unscored") or _score(v["verdict"]) < _score(fg.get(qid, {}).get("verdict", "correct"))]
    else:
        qids = [qid for qid in vec if vec[qid]["verdict"] in ("wrong", "unscored", "partial")]
    for qid in qids[:10]:
        entry: dict[str, Any] = {"question_id": qid, "vector_rag": vec.get(qid)}
        if qid in fg:
            entry["filinggraph"] = fg[qid]
        paired_examples.append(entry)

    payload["paired_examples"] = paired_examples
    payload["_source_file"] = str(path)
    return payload


# Static web UI mounted LAST so /api/* routes take precedence.
_web_dir = ROOT_DIR / "web"
if _web_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(_web_dir), html=True), name="web")
