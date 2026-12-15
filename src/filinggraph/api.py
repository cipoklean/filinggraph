"""FastAPI surface for FilingGraph: health, presets, query, timeline, benchmark."""

from __future__ import annotations

import copy
import json
import math
import re
import time
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any

import os

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from selfgraph.errors import NotFoundError
from sentence_transformers import SentenceTransformer

from .config import DATA_DIR, RESULTS_DIR, ROOT_DIR, Settings, load_settings
from .corpus import TICKER_TO_COMPANY, BenchmarkQuestion, FilingChunk, load_corpus, load_questions, select_stratified_questions
from .graph_store import FilingGraphRetriever, LocalSentenceEmbedder, open_selfgraph
from .llm import OpenAICompatClient, build_qa_client
from .vector_rag import FairVectorRAGIndex

TEMPORAL_REL_TYPES = ("MATURES_ON", "HAS_CAPACITY", "RENAMED_TO", "HAS_REDEMPTION_TERM", "MODIFIES")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=600)
    as_of: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    compare_vector: bool = False

    @field_validator("question")
    @classmethod
    def _strip_question(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be blank")
        return v

    @field_validator("as_of", mode="before")
    @classmethod
    def _blank_as_of(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("as_of")
    @classmethod
    def _valid_as_of_date(cls, v: str | None) -> str | None:
        if v is not None:
            date.fromisoformat(v)
        return v


RATE_LIMIT_DETAIL = "Rate limit exceeded — please wait a moment before running another live query."


class QueryResponseCache:
    """OrderedDict LRU + TTL cache for POST /api/query payloads (pure stdlib)."""

    def __init__(self, max_entries: int = 256, ttl_s: float = 21600.0):
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self._data: OrderedDict[tuple[str, str, bool], tuple[float, dict[str, Any]]] = OrderedDict()

    @staticmethod
    def key_for(req: QueryRequest) -> tuple[str, str, bool]:
        return (re.sub(r"\s+", " ", req.question.strip().lower()), req.as_of or "", bool(req.compare_vector))

    def get(self, key: tuple[str, str, bool]) -> dict[str, Any] | None:
        item = self._data.get(key)
        if item is None:
            return None
        ts, payload = item
        if time.monotonic() - ts > self.ttl_s:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        out = copy.deepcopy(payload)
        out["cached"] = True
        return out

    def put(self, key: tuple[str, str, bool], payload: dict[str, Any]) -> None:
        if payload.get("degraded"):
            return
        stored = copy.deepcopy(payload)
        stored["cached"] = False
        self._data[key] = (time.monotonic(), stored)
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)


class SlidingWindowLimiter:
    """Per-client-IP sliding-window limiter (pure stdlib, time.monotonic)."""

    def __init__(self, total_per_minute: int = 60, llm_per_minute: int = 12, llm_per_hour: int = 60):
        self.total_per_minute = total_per_minute
        self.llm_per_minute = llm_per_minute
        self.llm_per_hour = llm_per_hour
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def _check_only(self, bucket: str, ip: str, limit: int, window_s: float, now: float) -> int:
        if limit <= 0:
            return 0
        hits = self._buckets[f"{bucket}:{ip}"]
        while hits and now - hits[0] >= window_s:
            hits.popleft()
        if len(hits) >= limit:
            return max(1, int(math.ceil(window_s - (now - hits[0]))))
        return 0

    def _record(self, bucket: str, ip: str, limit: int, now: float) -> None:
        if limit > 0:
            self._buckets[f"{bucket}:{ip}"].append(now)

    def check_total(self, ip: str) -> int:
        now = time.monotonic()
        ra = self._check_only("total", ip, self.total_per_minute, 60.0, now)
        if ra:
            return ra
        self._record("total", ip, self.total_per_minute, now)
        return 0

    def check_llm(self, ip: str) -> int:
        now = time.monotonic()
        ra_min = self._check_only("llm_min", ip, self.llm_per_minute, 60.0, now)
        ra_hour = self._check_only("llm_hour", ip, self.llm_per_hour, 3600.0, now)
        if ra_min or ra_hour:
            return max(ra_min, ra_hour)
        self._record("llm_min", ip, self.llm_per_minute, now)
        self._record("llm_hour", ip, self.llm_per_hour, now)
        return 0


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


def _query_cache() -> QueryResponseCache:
    cache = getattr(app.state, "query_cache", None)
    if cache is None:
        cache = QueryResponseCache(
            max_entries=_env_int("FILINGGRAPH_CACHE_MAX", 256),
            ttl_s=float(_env_int("FILINGGRAPH_CACHE_TTL_S", 21600)),
        )
        app.state.query_cache = cache
    return cache


def _rate_limiter() -> SlidingWindowLimiter:
    limiter = getattr(app.state, "rate_limiter", None)
    if limiter is None:
        limiter = SlidingWindowLimiter(
            total_per_minute=_env_int("FILINGGRAPH_TOTAL_RATE_LIMIT_PER_MIN", 60),
            llm_per_minute=_env_int("FILINGGRAPH_RATE_LIMIT_PER_MIN", 12),
            llm_per_hour=_env_int("FILINGGRAPH_RATE_LIMIT_PER_HOUR", 60),
        )
        app.state.rate_limiter = limiter
    return limiter


def _client_ip(request: Request | None) -> str:
    if request is None:
        return "unknown"
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",", 1)[0].strip() or "unknown"
    return request.client.host if request.client else "unknown"


def _raise_rate_limited(retry_after: int) -> None:
    raise HTTPException(
        status_code=429,
        detail=RATE_LIMIT_DETAIL,
        headers={"Retry-After": str(retry_after)},
    )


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
        "in_retrieved_sources": bool(getattr(e, "in_retrieved_sources", False)),
        "supplied_to_model": bool(getattr(e, "supplied_to_model", False)),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg: Settings = load_settings()
    chunks: list[FilingChunk] = load_corpus()
    questions: list[BenchmarkQuestion] = load_questions()

    encoder = SentenceTransformer(cfg.embed_model)
    embedder = LocalSentenceEmbedder(cfg.embed_model, encoder=encoder)
    vindex = FairVectorRAGIndex(chunks, model_name=cfg.embed_model, encoder=encoder)
    qa_llm = build_qa_client(cfg, max_retries=3)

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
    app.state.query_cache = QueryResponseCache(
        max_entries=_env_int("FILINGGRAPH_CACHE_MAX", 256),
        ttl_s=float(_env_int("FILINGGRAPH_CACHE_TTL_S", 21600)),
    )
    app.state.rate_limiter = SlidingWindowLimiter(
        total_per_minute=_env_int("FILINGGRAPH_TOTAL_RATE_LIMIT_PER_MIN", 60),
        llm_per_minute=_env_int("FILINGGRAPH_RATE_LIMIT_PER_MIN", 12),
        llm_per_hour=_env_int("FILINGGRAPH_RATE_LIMIT_PER_HOUR", 60),
    )

    yield

    await graph_cm.__aexit__(None, None, None)
    await qa_llm.aclose()


app = FastAPI(title="FilingGraph", lifespan=lifespan)

_cors_origins = ["http://localhost", "http://127.0.0.1"]
_cors_origins += [
    o.strip()
    for o in os.environ.get("FILINGGRAPH_CORS_ORIGINS", "").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=(
        r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"
        r"|^https://[a-zA-Z0-9-]+\.vercel\.app$"
        r"|^https://filinggraph\.158-180-57-167\.sslip\.io$"
    ),
    allow_credentials=False,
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

    namespace_populated = False
    if hydradb_ready and getattr(app.state, "graph", None) is not None:
        try:
            probe = await app.state.graph.store.match_nodes(cfg.hydradb_namespace, "Entity", limit=1)
            namespace_populated = bool(probe)
        except Exception:
            namespace_populated = False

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
        "status": "ok" if (hydradb_ready and namespace_populated) else "degraded",
        "hydradb_ready": hydradb_ready,
        "hydradb_namespace_populated": namespace_populated,
        "namespace": cfg.hydradb_namespace,
        "graph_counts": graph_counts,
        "corpus_chunks": len(app.state.chunks),
        "qa_model": cfg.llm_model,
        "qa_fallback_model": cfg.llm_fallback_model,
        "judge_model": cfg.judge_model,
    }


@app.get("/api/presets")
async def presets() -> dict[str, Any]:
    questions: list[BenchmarkQuestion] = app.state.questions
    stratified = {q.id for q in select_stratified_questions(questions, n_per_topology=20, seed=42)}

    out: list[dict[str, Any]] = []
    for topo in ("cross_company", "cross_year", "intra_doc"):
        pool2 = sorted(
            [q for q in questions if q.topology == topo and q.hop_count == 2],
            key=lambda q: (q.id not in stratified, q.id),
        )
        pool3 = sorted(
            [q for q in questions if q.topology == topo and q.hop_count >= 3],
            key=lambda q: (q.id not in stratified, q.id),
        )
        picked = pool2[:2] + pool3[:1]
        if len(picked) < 3:
            seen = {q.id for q in picked}
            rest = [q for q in pool2 + pool3 if q.id not in seen]
            picked.extend(rest[: 3 - len(picked)])
        for q in picked:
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
async def query(req: QueryRequest, request: Request = None) -> dict[str, Any]:
    cfg: Settings = app.state.cfg
    retriever: FilingGraphRetriever = app.state.retriever
    qa_llm: OpenAICompatClient = app.state.qa_llm

    ip = _client_ip(request)
    limiter = _rate_limiter()
    ra = limiter.check_total(ip)
    if ra:
        _raise_rate_limited(ra)

    cache = _query_cache()
    cache_key = QueryResponseCache.key_for(req)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    ra = limiter.check_llm(ip)
    if ra:
        _raise_rate_limited(ra)

    t0 = time.perf_counter()
    ret = await retriever.retrieve(
        req.question,
        top_k=cfg.top_k_chunks,
        max_context_chars=cfg.max_context_chars,
        as_of=req.as_of,
        run_answerability=True,
    )

    abstained = False
    if not ret.chunks or ret.answerability.get("verdict") == "unanswerable":
        abstained = True
        missing = ret.answerability.get("missing") or []
        reason_detail = (
            f" Missing grounded graph anchors: {', '.join(missing[:4])}."
            if missing
            else " No grounded SEC 10-K excerpts or HydraDB graph evidence backed this query."
        )
        as_of_note = f" (as_of={req.as_of})" if req.as_of else ""
        answer_text = f"Insufficient verified SEC 10-K evidence to answer this question{as_of_note}.{reason_detail}"
        cost_usd = 0.0
        prompt_tokens = 0
        completion_tokens = 0
        cost_source = "abstained"
    else:
        try:
            llm_res = await qa_llm.answer_question(req.question, ret.context)
        except Exception as exc:
            return _degraded_query_response(req, ret, llm_error=str(exc), t0=t0)
        answer_text = llm_res.content
        cost_usd = llm_res.cost_usd
        prompt_tokens = llm_res.prompt_tokens
        completion_tokens = llm_res.completion_tokens
        cost_source = llm_res.cost_source
    latency_s = time.perf_counter() - t0

    vector_comparison: dict[str, Any] | None = None
    if req.compare_vector:
        vindex: FairVectorRAGIndex = app.state.vindex
        vret = vindex.retrieve(req.question, top_k=cfg.top_k_chunks, max_context_chars=cfg.max_context_chars)
        try:
            vres = await qa_llm.answer_question(req.question, vret.context)
        except Exception as exc:
            return _degraded_query_response(req, ret, llm_error=str(exc), t0=t0)
        vector_comparison = {
            "answer": vres.content,
            "sources": [
                _source_payload(c, i + 1, sc)
                for i, (c, sc) in enumerate(zip(vret.chunks, getattr(vret, "scores", []) or [None] * len(vret.chunks)))
            ],
            "retrieval_s": vret.retrieval_s,
            "cost_usd": vres.cost_usd,
            "cost_source": vres.cost_source,
            "prompt_tokens": vres.prompt_tokens,
            "completion_tokens": vres.completion_tokens,
        }

    payload = {
        "cached": False,
        "question": req.question,
        "as_of": req.as_of,
        "answer": answer_text,
        "abstained": abstained,
        "answerability": ret.answerability,
        "degraded": ret.degraded,
        "graph_errors": ret.graph_errors,
        "latency_s": round(latency_s, 3),
        "retrieval_s": round(ret.retrieval_s, 3),
        "cost_usd": cost_usd,
        "cost_source": cost_source,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "sources": [
            _source_payload(c, i + 1, sc)
            for i, (c, sc) in enumerate(zip(ret.chunks, ret.chunk_scores or [None] * len(ret.chunks)))
        ],
        "graph_edges": [_edge_payload(e) for e in ret.graph_edges],
        "supplied_graph_edges": [_edge_payload(e) for e in ret.supplied_graph_edges],
        "connecting_paths": [[_edge_payload(e) for e in p] for p in ret.connecting_paths],
        "superseded_edges": [_edge_payload(e) for e in ret.superseded_edges],
        "seed_entities": ret.seed_entities,
        "vector_comparison": vector_comparison,
    }
    cache.put(cache_key, payload)
    return payload


def _degraded_query_response(
    req: QueryRequest,
    ret: Any,
    *,
    llm_error: str,
    t0: float,
) -> JSONResponse:
    """503 degraded payload preserving every retrieved graph artifact on an upstream LLM outage."""
    return JSONResponse(
        status_code=503,
        content={
            "detail": "QA LLM unavailable; returning retrieved HydraDB graph evidence without a synthesized answer",
            "cached": False,
            "degraded": True,
            "llm_error": llm_error,
            "question": req.question,
            "as_of": req.as_of,
            "abstained": True,
            "answer": None,
            "answerability": ret.answerability,
            "graph_errors": ret.graph_errors,
            "latency_s": round(time.perf_counter() - t0, 3),
            "retrieval_s": round(ret.retrieval_s, 3),
            "sources": [
                _source_payload(c, i + 1, sc)
                for i, (c, sc) in enumerate(zip(ret.chunks, ret.chunk_scores or [None] * len(ret.chunks)))
            ],
            "graph_edges": [_edge_payload(e) for e in ret.graph_edges],
            "supplied_graph_edges": [_edge_payload(e) for e in ret.supplied_graph_edges],
            "connecting_paths": [[_edge_payload(e) for e in p] for p in ret.connecting_paths],
            "superseded_edges": [_edge_payload(e) for e in ret.superseded_edges],
            "seed_entities": ret.seed_entities,
        },
    )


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
async def timeline(entity: str, as_of: str | None = None) -> dict[str, Any]:
    graph = app.state.graph
    if as_of is not None:
        as_of = as_of.strip() or None
    if as_of is not None:
        try:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", as_of):
                raise ValueError("bad format")
            date.fromisoformat(as_of)
        except ValueError:
            raise HTTPException(status_code=422, detail="as_of must be a valid YYYY-MM-DD date") from None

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

    issuer_ticker: str | None = ent_id.split(":", 1)[1].upper() if ent_id.startswith("company:") else None

    # Collect entity + 1-hop related instruments/metrics so company-level queries surface instrument-level supersessions
    try:
        nb = await graph.neighbors(ent_id, depth=1, direction="both", limit=120, as_of=as_of)
    except NotFoundError:
        raise HTTPException(status_code=404, detail=f"entity {ent_id!r} not found in graph") from None

    other_tickers = {t for t in TICKER_TO_COMPANY if t != issuer_ticker} if issuer_ticker else set()

    def _other_issuer_entity(eid: str) -> bool:
        if eid.startswith("company:"):
            return issuer_ticker is not None and eid != ent_id
        if issuer_ticker is None:
            return False
        slug = eid.split(":", 1)[1]
        return any(slug.startswith(f"{t.lower()}-") for t in other_tickers)

    from_ids: list[str] = [ent_id]
    for item in nb.neighbors:
        nid = item.entity.id
        if _other_issuer_entity(nid):
            continue
        if nid not in from_ids:
            from_ids.append(nid)
        if len(from_ids) >= 80:
            break

    # Query HydraDB store.match_edges(..., current_only=False) grouped by (from_entity, relation_type)
    # so BOTH changed-target supersessions (e.g. maturity 2026 -> 2029) AND same-target revisions surface!
    chains = await retriever.get_temporal_history(
        from_ids, rel_types=TEMPORAL_REL_TYPES, as_of=as_of, issuer_ticker=issuer_ticker
    )
    timeline_entries: list[dict[str, Any]] = []
    for ch in chains:
        ver_payloads = []
        for idx_v, edge in enumerate(ch["versions"], start=1):
            ver_payloads.append(
                {
                    "revision": idx_v,
                    "relation_id": edge.relation_id,
                    "to_id": edge.to_id,
                    "to_name": edge.to_name,
                    "event_time": edge.event_time,
                    "is_current": edge.is_current,
                    "invalidated_at": edge.invalidated_at,
                    "invalidated_by": edge.invalidated_by,
                    "properties": edge.properties,
                    "source_uids": edge.source_uids,
                    "valid_from": edge.event_time,
                    "valid_until": edge.invalidated_at,
                    "filing_years": sorted(
                        {
                            retriever.chunk_by_uid[u].fiscal_year
                            for u in edge.source_uids
                            if u in retriever.chunk_by_uid
                        }
                    ),
                    "in_retrieved_sources": bool(getattr(edge, "in_retrieved_sources", False)),
                    "supplied_to_model": bool(getattr(edge, "supplied_to_model", False)),
                }
            )
        timeline_entries.append(
            {
                "relation_id": ver_payloads[-1]["relation_id"] if ver_payloads else None,
                "relation_type": ch["relation_type"],
                "from_id": ch["from_id"],
                "from_name": ch["from_name"],
                "to_name": ch["current_to_name"],
                "active_at_cutoff": ch.get("active_at_cutoff", True),
                "has_supersession": ch["has_superseded"],
                "changed_target": ch["changed_target"],
                "versions": ver_payloads,
            }
        )
    return {
        "entity": ent_id,
        "as_of": as_of,
        "changed_target_chains": sum(1 for e in timeline_entries if e["changed_target"]),
        "superseded_chains": sum(1 for e in timeline_entries if e["has_supersession"]),
        "timeline": timeline_entries[:30],
    }


@app.get("/api/benchmark")
async def benchmark() -> dict[str, Any]:
    path = RESULTS_DIR / "eval_results.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="no eval_results.json found; run `make eval`")

    payload = json.loads(path.read_text(encoding="utf-8"))
    runs: dict[str, list[dict[str, Any]]] = payload.get("runs", {})

    paired_examples: list[dict[str, Any]] = []
    vec = {r["question_id"]: r for r in runs.get("vector_rag", [])}
    hyb = {r["question_id"]: r for r in runs.get("hybrid_rag", [])}
    mng = {r["question_id"]: r for r in runs.get("matched_nograph", [])}
    fg = {r["question_id"]: r for r in runs.get("filinggraph", [])}

    def _score(v: str) -> float:
        return {"correct": 1.0, "partial": 0.5}.get(v, 0.0)

    if fg:
        qids = [
            qid
            for qid, v in vec.items()
            if _score(fg.get(qid, {}).get("verdict", "wrong")) > _score(v["verdict"])
            or v["verdict"] in ("wrong", "unscored")
        ]
    else:
        qids = [qid for qid in vec if vec[qid]["verdict"] in ("wrong", "unscored", "partial")]
    for qid in qids[:12]:
        entry: dict[str, Any] = {"question_id": qid, "vector_rag": vec.get(qid)}
        if qid in hyb:
            entry["hybrid_rag"] = hyb[qid]
        if qid in mng:
            entry["matched_nograph"] = mng[qid]
        if qid in fg:
            entry["filinggraph"] = fg[qid]
        paired_examples.append(entry)

    ablation_path = RESULTS_DIR / "retrieval_ablation_371.json"
    if ablation_path.is_file():
        payload["retrieval_ablation_371"] = json.loads(ablation_path.read_text(encoding="utf-8"))

    payload["paired_examples"] = paired_examples
    payload["_source_file"] = str(path)
    return payload


# Static web UI mounted LAST so /api/* routes take precedence.
_web_dir = ROOT_DIR / "web"
if _web_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(_web_dir), html=True), name="web")
