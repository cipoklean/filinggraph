from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, TypeVar

import numpy as np
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from selfgraph import HydraDBStore, SelfGraph
from selfgraph.extraction.extractor import DecisionsOut, EntitiesOut, PreferencesOut, RelationsOut

from .config import DATA_DIR, Settings
from .corpus import TICKER_TO_COMPANY, FilingChunk
from .llm import OpenAICompatClient, _extract_json_object
from .schema import EXTRACTION_INSTRUCTIONS, FINANCIAL_SCHEMA
from .vector_rag import encode_corpus_cached, pack_context_strict

TEMPORAL_REL_TYPES: tuple[str, ...] = (
    "MATURES_ON",
    "HAS_CAPACITY",
    "RENAMED_TO",
    "HAS_REDEMPTION_TERM",
    "MODIFIES",
)

T = TypeVar("T", bound=BaseModel)

_WORD_RE = re.compile(r"[A-Za-z0-9$%.]+")
_YEAR_RE = re.compile(r"\b(201\d|202\d)\b")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "what", "how", "did", "does",
        "was", "were", "are", "its", "their", "compare", "contrast", "between", "under",
        "about", "into", "over", "have", "has", "had", "been", "being", "than", "then",
        "when", "where", "which", "who", "why", "such", "also", "more", "most", "both",
        "each", "other", "same", "these", "those", "through", "during", "after", "before",
        "impact", "relate", "affect", "evolve", "evolved", "change", "changed", "specific",
        "financial", "strategy", "approach", "results", "ended", "year", "december",
        "total", "reported", "disclosed", "based", "respective", "company", "million", "billion",
    }
)


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _WORD_RE.findall(text) if len(t) >= 2 and t.lower() not in _STOPWORDS]


class LocalSentenceEmbedder:
    """SelfGraph Embedder protocol using the exact same local MiniLM model as Vector RAG."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", encoder: SentenceTransformer | None = None) -> None:
        self.model = model_name
        self.encoder = encoder or SentenceTransformer(model_name)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = await asyncio.to_thread(
            self.encoder.encode,
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in np.asarray(vecs, dtype=np.float32)]


_ALLOWED_ENTITY_TYPES = (
    "Company",
    "Subsidiary",
    "FinancialInstrument",
    "FinancialMetric",
    "Regulation",
    "RiskFactor",
    "Geography",
    "Segment",
    "Transaction",
    "TermValue",
)
_TYPE_LOOKUP = {t.lower(): t for t in _ALLOWED_ENTITY_TYPES}
_TYPE_FALLBACK = {
    "org": "Company",
    "organization": "Company",
    "corporation": "Company",
    "issuer": "Company",
    "jv": "Subsidiary",
    "affiliate": "Subsidiary",
    "partnership": "Subsidiary",
    "instrument": "FinancialInstrument",
    "facility": "FinancialInstrument",
    "debt": "FinancialInstrument",
    "metric": "FinancialMetric",
    "kpi": "FinancialMetric",
    "policy": "Regulation",
    "law": "Regulation",
    "risk": "RiskFactor",
    "location": "Geography",
    "gpe": "Geography",
    "country": "Geography",
    "region": "Geography",
    "division": "Segment",
    "event": "Transaction",
    "deal": "Transaction",
    "date": "TermValue",
    "amount": "TermValue",
    "value": "TermValue",
    "term": "TermValue",
}

_COMPANY_CANON_MAP: dict[str, str] = {}
for _tkr, _full in TICKER_TO_COMPANY.items():
    _short = _full.split(",")[0].replace(" Corporation", "").replace(" Inc.", "").replace(" Incorporated", "").strip()
    for _variant in (_tkr, _full, _short, f"{_full} ({_tkr})", f"{_short} ({_tkr})"):
        _COMPANY_CANON_MAP[_variant.lower()] = _tkr


def _canonicalize_company_name(name: str) -> str:
    s = name.strip()
    low = s.lower()
    if low in _COMPANY_CANON_MAP:
        return _COMPANY_CANON_MAP[low]
    # Also strip trailing "(AMT)" etc. if it matches a known ticker
    m = re.search(r"\(([A-Z]{2,5})\)\s*$", s)
    if m and m.group(1) in TICKER_TO_COMPANY:
        return m.group(1)
    return s


_MARKET_WIDE_BENCHMARKS = frozenset({"libor", "sofr", "euribor", "prime rate", "federal funds rate"})
_INSTRUMENT_NAME_RE = re.compile(r"\b(facility|facilities|term loan|loan|securitization|notes?|bonds?|indenture|revolver)\b", re.I)


def qualify_issuer_instruments(facts: dict[str, Any], ticker: str) -> dict[str, Any]:
    """Prefix generic issuer-owned FinancialInstrument names with the filing ticker.

    Keeps market-wide benchmarks (LIBOR, SOFR, ...) and names already carrying the ticker
    or company name untouched; applies the same rename map to relation endpoints.
    """
    ticker = (ticker or "").upper()
    if not ticker or not isinstance(facts, dict):
        return facts
    company = TICKER_TO_COMPANY.get(ticker, "")
    renames: dict[str, str] = {}

    def _qualified(name: str) -> str | None:
        s = name.strip()
        if not s or s.lower() in _MARKET_WIDE_BENCHMARKS:
            return None
        if s.upper().startswith(ticker) or (company and company.lower() in s.lower()):
            return None
        if not _INSTRUMENT_NAME_RE.search(s):
            return None
        qualified = f"{ticker} {s}"
        if len(qualified.split()) > 5:
            qualified = " ".join(qualified.split()[:5])
        return qualified if qualified != s else None

    for item in facts.get("entities") or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("type") or "") != "FinancialInstrument":
            continue
        name = str(item.get("name") or "")
        qualified = _qualified(name)
        if qualified:
            renames[name.strip()] = qualified
            item["name"] = qualified
            aliases = item.get("aliases")
            if isinstance(aliases, list) and name.strip() not in aliases:
                aliases.append(name.strip())
    for rel in facts.get("relations") or []:
        if not isinstance(rel, dict):
            continue
        for key in ("from_entity", "to_entity"):
            raw = str(rel.get(key) or "")
            qualified = renames.get(raw.strip()) or _qualified(raw)
            if qualified:
                rel[key] = qualified
    return facts


def _normalize_entity_type(raw_type: str) -> str:
    low = re.sub(r"[^a-z]+", "", raw_type.lower())
    if low in _TYPE_LOOKUP:
        return _TYPE_LOOKUP[low]
    if low in _TYPE_FALLBACK:
        return _TYPE_FALLBACK[low]
    return "FinancialMetric"


class FilingGraphSelfGraphLLM:
    """SelfGraph LLMClient adapter over OpenAICompatClient with JSON mode & exact cost telemetry.

    Executes full LLM EntitiesOut and RelationsOut extraction through SelfGraph's insert.text
    with strict schema-type enforcement and canonical ticker alignment to avoid Thing-node fragmentation.
    """

    def __init__(self, client: OpenAICompatClient, *, concurrency: int = 3) -> None:
        self.client = client
        self.base_url = client.base_url
        self.concurrency = concurrency
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost_usd = 0.0
        self.calls = 0

    async def generate(self, *, system: str, user: str, output: type[T]) -> T:
        if output is PreferencesOut:
            return output()  # type: ignore[return-value]
        if output is DecisionsOut:
            return output()  # type: ignore[return-value]

        if output is EntitiesOut:
            allowed = " | ".join(_ALLOWED_ENTITY_TYPES)
            schema_hint = (
                "Return ONLY a valid JSON object matching:\n"
                '{"entities": [{"type": "<ONE OF: ' + allowed + '>", "name": "<1 to 5 words>", "aliases": ["..."]}]}\n'
                "Use ONLY the listed types (never 'Thing'). For any filing company (AMT, SPG, etc.), set type='Company' and name='<TICKER>'."
            )
        elif output is RelationsOut:
            schema_hint = (
                "Return ONLY a valid JSON object matching:\n"
                '{"relations": [{"from_entity": "<exact 1-5 word entity name>", "type": "<RELATION_TYPE>", '
                '"to_entity": "<exact 1-5 word entity name>", "properties": {"key": "value"}, "event_time": "YYYY-MM-DD or null"}]}\n'
                "Use exact ticker (AMT, SPG, etc.) for any filing company endpoint."
            )
        else:
            schema_hint = f"Return ONLY valid JSON matching schema: {json.dumps(output.model_json_schema())}"

        sys_prompt = f"{system}\n\n{schema_hint}"
        res = await self.client.complete(
            system=sys_prompt,
            user=user,
            max_tokens=800,
            temperature=0.0,
            json_mode=True,
        )
        self.prompt_tokens += res.prompt_tokens
        self.completion_tokens += res.completion_tokens
        self.cost_usd += res.cost_usd
        self.calls += 1

        raw = _extract_json_object(res.content)
        chunk_ticker = ""
        m_tick = re.search(r"\(([A-Z]{2,5})\)", user.split("\n", 1)[0])
        if m_tick and m_tick.group(1) in TICKER_TO_COMPANY:
            chunk_ticker = m_tick.group(1)
        if output is EntitiesOut:
            raw = self._sanitize_entities(raw)
            raw = qualify_issuer_instruments(raw, chunk_ticker)
        elif output is RelationsOut:
            raw = self._sanitize_relations(raw)
            raw = qualify_issuer_instruments(raw, chunk_ticker)
        return output.model_validate(raw)

    @staticmethod
    def _sanitize_entities(raw: dict[str, Any]) -> dict[str, Any]:
        """Keep entity names <= 5 words, schema-valid types, and canonical tickers."""
        cleaned = []
        seen_names: set[str] = set()
        for item in raw.get("entities") or []:
            if not isinstance(item, dict):
                continue
            orig_name = str(item.get("name") or "").strip()
            raw_type = str(item.get("type") or "").strip()
            if not orig_name or not raw_type or not any(ch.isalpha() for ch in orig_name):
                continue
            name = _canonicalize_company_name(orig_name)
            etype = "Company" if name in TICKER_TO_COMPANY else _normalize_entity_type(raw_type)
            aliases = [str(a).strip() for a in (item.get("aliases") or []) if str(a).strip()]
            if name != orig_name and orig_name not in aliases:
                aliases.append(orig_name)
            if name in TICKER_TO_COMPANY:
                full_co = TICKER_TO_COMPANY[name]
                if full_co not in aliases:
                    aliases.append(full_co)
            words = name.split()
            if len(words) > 5:
                aliases.append(name)
                name = " ".join(words[:5])
            key = name.lower()
            if key in seen_names:
                continue
            seen_names.add(key)
            cleaned.append({"type": etype, "name": name, "aliases": aliases[:5]})
        return {"entities": cleaned}

    @staticmethod
    def _sanitize_relations(raw: dict[str, Any]) -> dict[str, Any]:
        reserved = {
            "AVOIDS", "CONSIDERED", "FROM", "HAS_CHUNK", "HAS_PROFILE", "HAS_STEP",
            "HAS_VERSION", "MADE_DECISION", "PREFERS", "RESULTED_IN", "TO",
        }
        cleaned = []
        for item in raw.get("relations") or []:
            if not isinstance(item, dict):
                continue
            fe = _canonicalize_company_name(str(item.get("from_entity") or item.get("from_name") or "").strip())
            te = _canonicalize_company_name(str(item.get("to_entity") or item.get("to_name") or "").strip())
            rtype = re.sub(r"[^A-Za-z0-9]+", "_", str(item.get("type") or "").strip()).strip("_").upper()
            if not fe or not te or not rtype or rtype in reserved or fe.lower() == te.lower():
                continue
            if len(fe.split()) > 5:
                fe = " ".join(fe.split()[:5])
            if len(te.split()) > 5:
                te = " ".join(te.split()[:5])
            props = item.get("properties")
            if not isinstance(props, dict):
                props = {}
            props = {str(k): v for k, v in props.items() if str(k) != "__proto__" and v is not None}
            ev = item.get("event_time")
            cleaned.append(
                {
                    "from_entity": fe,
                    "type": rtype,
                    "to_entity": te,
                    "properties": props,
                    "event_time": str(ev) if ev else None,
                }
            )
        return {"relations": cleaned}


def open_selfgraph(
    settings: Settings,
    *,
    llm_client: FilingGraphSelfGraphLLM | None = None,
    embedder: LocalSentenceEmbedder | None = None,
    namespace: str | None = None,
) -> SelfGraph:
    store = HydraDBStore(
        settings.hydradb_uri,
        auth=settings.hydradb_auth_token,
        database=settings.hydradb_database,
    )
    llm_tasks = (
        {
            "entities": {"enabled": True, "model": llm_client},
            "relations": {"enabled": True, "model": llm_client},
            "preferences": {"enabled": False},
            "decisions": {"enabled": False},
        }
        if llm_client is not None
        else None
    )
    return SelfGraph(
        store=store,
        llm=llm_client,
        llm_tasks=llm_tasks,
        embedder=embedder,
        namespace=namespace or settings.hydradb_namespace,
        schema=FINANCIAL_SCHEMA,
        schema_mode="warn",
        contradiction="supersede",
        instructions=EXTRACTION_INSTRUCTIONS,
        seeds="synonyms",
        rerank="lexical",
    )


async def ingest_corpus_into_hydradb(
    chunks: list[FilingChunk],
    settings: Settings,
    *,
    llm_client: OpenAICompatClient,
    embedder: LocalSentenceEmbedder,
    concurrency: int = 4,
    namespace: str | None = None,
    skip_existing: bool = True,
) -> dict[str, Any]:
    """Ingest raw SEC 10-K chunks chronologically (FY2022 -> FY2023 -> FY2024) via SelfGraph into HydraDB."""
    sg_llm = FilingGraphSelfGraphLLM(llm_client, concurrency=concurrency)
    t0 = time.perf_counter()

    ingested = 0
    skipped = 0
    failed = 0
    total_entities = 0
    total_relations = 0
    warnings_count = 0
    warning_codes: dict[str, int] = {}

    # Group by fiscal year so chronological supersession (FY22 -> FY23 -> FY24) is strictly respected!
    by_year: dict[int, list[FilingChunk]] = {}
    for c in chunks:
        by_year.setdefault(c.fiscal_year, []).append(c)

    async with open_selfgraph(settings, llm_client=sg_llm, embedder=embedder, namespace=namespace) as graph:
        existing_sources: set[str] = set()
        if skip_existing:
            try:
                id_gt: str | None = None
                while True:
                    nodes = await graph.store.match_nodes(graph.namespace, "Source", limit=500, id_gt=id_gt)
                    if not nodes:
                        break
                    for n in nodes:
                        sid = n.get("source_id") or n.get("id")
                        if isinstance(sid, str) and sid:
                            existing_sources.add(sid)
                    if len(nodes) < 500:
                        break
                    last_id = nodes[-1].get("id")
                    if not isinstance(last_id, str) or last_id == id_gt:
                        break
                    id_gt = last_id
                print(
                    f"  [ingest] namespace={graph.namespace} existing_sources={len(existing_sources)}/{len(chunks)}",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [WARN] existing_sources lookup failed: {exc}", flush=True)
                existing_sources = set()

        for fy in sorted(by_year):
            year_chunks = by_year[fy]
            sem = asyncio.Semaphore(concurrency)

            async def _ingest_one(chunk: FilingChunk) -> None:
                nonlocal ingested, skipped, failed, total_entities, total_relations, warnings_count
                if skip_existing and chunk.chunk_uid in existing_sources:
                    skipped += 1
                    return
                async with sem:
                    try:
                        res = await graph.insert.text(
                            chunk.formatted_text(),
                            source_id=chunk.chunk_uid,
                            event_time=f"{chunk.fiscal_year}-12-31",
                            metadata={
                                "source_file": chunk.source_file,
                                "ticker": chunk.ticker,
                                "company_name": chunk.company_name,
                                "fiscal_year": chunk.fiscal_year,
                                "page_id": chunk.page_id,
                                "chunk_id": chunk.chunk_id,
                            },
                        )
                        ingested += 1
                        total_entities += len(res.entities)
                        total_relations += len(res.relations)
                        warnings_count += len(res.warnings)
                        for w in res.warnings:
                            code = getattr(w, "code", None) or type(w).__name__
                            warning_codes[str(code)] = warning_codes.get(str(code), 0) + 1
                        if ingested % 10 == 0 or (ingested + skipped) == len(chunks):
                            print(
                                f"  [FY{fy}] progress={ingested + skipped}/{len(chunks)} "
                                f"(ingested={ingested}, skipped={skipped}, failed={failed}, "
                                f"cost=${sg_llm.cost_usd:.4f}, elapsed={time.perf_counter()-t0:.1f}s)",
                                flush=True,
                            )
                    except Exception as exc:
                        failed += 1
                        print(f"  [WARN] failed {chunk.chunk_uid}: {exc}", flush=True)

            await asyncio.gather(*[_ingest_one(c) for c in year_chunks])

        readiness = await graph.readiness()
        counts = dict(readiness.counts)

    return {
        "ingested": ingested,
        "skipped": skipped,
        "total_corpus_chunks": len(chunks),
        "is_resume_run": skipped > 0,
        "failed": failed,
        "written_entities_sum": total_entities,
        "written_relations_sum": total_relations,
        "warnings": warnings_count,
        "warning_codes": warning_codes,
        "graph_counts": counts,
        "llm_calls": sg_llm.calls,
        "prompt_tokens": sg_llm.prompt_tokens,
        "completion_tokens": sg_llm.completion_tokens,
        "cost_usd": sg_llm.cost_usd,
        "cost_scope": "resume_run_only" if skipped > 0 else "full_corpus",
        "elapsed_s": time.perf_counter() - t0,
    }


@dataclass
class GraphPathEdge:
    from_id: str
    from_name: str
    relation_type: str
    to_id: str
    to_name: str
    event_time: str | None
    is_current: bool
    invalidated_at: str | None
    properties: dict[str, Any] = field(default_factory=dict)
    source_uids: list[str] = field(default_factory=list)
    invalidated_by: str | None = None
    relation_id: str | None = None
    in_retrieved_sources: bool = False
    supplied_to_model: bool = False


@dataclass
class GraphRetrievalOutput:
    chunks: list[FilingChunk]
    chunk_scores: list[float]
    context: str
    graph_edges: list[GraphPathEdge]
    connecting_paths: list[list[GraphPathEdge]]
    superseded_edges: list[GraphPathEdge]
    seed_entities: list[dict[str, Any]]
    answerability: dict[str, Any]
    retrieval_s: float
    graph_mode: str = "full"
    supplied_graph_edges: list[GraphPathEdge] = field(default_factory=list)
    graph_errors: list[str] = field(default_factory=list)
    degraded: bool = False


class FilingGraphRetriever:
    """Graph-first multi-hop & temporal retriever backed live by SelfGraph + HydraDBStore."""

    def __init__(
        self,
        graph: SelfGraph,
        chunks: list[FilingChunk],
        embedder: LocalSentenceEmbedder,
        catalog_ttl_s: float = 300.0,
    ) -> None:
        self.graph = graph
        self.chunks = list(chunks)
        self.chunk_by_uid: dict[str, FilingChunk] = {c.chunk_uid: c for c in self.chunks}
        self.embedder = embedder

        # Precompute (or load cached) dense chunk embeddings using the exact same MiniLM encoder
        self.chunk_embeddings = encode_corpus_cached(self.chunks, self.embedder.encoder, self.embedder.model)
        self.uid_to_idx: dict[str, int] = {c.chunk_uid: i for i, c in enumerate(self.chunks)}

        # Cache full entity catalog + Evidence provenance index from HydraDB
        self._entities_by_id: dict[str, Any] = {}
        self._alias_index: list[tuple[str, str, int]] = []  # (normalized_term, entity_id, word_len)
        self._entity_ids_order: list[str] = []
        self._entity_embeddings: np.ndarray | None = None
        self._evidence_by_target: dict[str, list[str]] = {}
        self._entities_by_chunk: dict[str, list[str]] = {}
        self._source_by_sv: dict[str, str] = {}
        self._entity_chunk_df: dict[str, int] = {}

        # Precompute BM25 statistics over the exact same corpus chunks
        self._chunk_tokens: dict[str, set[str]] = {}
        self._doc_tf: dict[str, dict[str, int]] = {}
        self._doc_len: dict[str, int] = {}
        self._df: dict[str, int] = {}
        for c in self.chunks:
            toks = _tokenize(c.formatted_text())
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self._chunk_tokens[c.chunk_uid] = set(tf.keys())
            self._doc_tf[c.chunk_uid] = tf
            self._doc_len[c.chunk_uid] = len(toks)
            for t in tf:
                self._df[t] = self._df.get(t, 0) + 1
        self._avg_dl = sum(self._doc_len.values()) / max(len(self.chunks), 1)
        self._catalog_loaded = False
        self._catalog_loaded_at = 0.0
        self.catalog_ttl_s = catalog_ttl_s
        self._catalog_lock = asyncio.Lock()

    def invalidate_catalog(self) -> None:
        self._catalog_loaded = False
        self._catalog_loaded_at = 0.0

    def _bm25_scores(self, q_tokens: list[str]) -> dict[str, float]:
        if not q_tokens:
            return {}
        n_docs = max(len(self.chunks), 1)
        k1, b = 1.5, 0.75
        scores: dict[str, float] = {}
        q_set = set(q_tokens)
        for c in self.chunks:
            uid = c.chunk_uid
            tf_map = self._doc_tf[uid]
            dl = self._doc_len[uid]
            s = 0.0
            for t in q_set:
                tf = tf_map.get(t, 0)
                if tf == 0:
                    continue
                df = self._df.get(t, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                s += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(self._avg_dl, 1.0)))
            scores[uid] = s
        mx = max(scores.values()) if scores else 0.0
        if mx > 0:
            return {u: v / mx for u, v in scores.items()}
        return {u: 0.0 for u in scores}

    async def load_catalog(self, *, force: bool = False) -> None:
        if (
            self._catalog_loaded
            and not force
            and (time.monotonic() - self._catalog_loaded_at) < self.catalog_ttl_s
        ):
            return
        async with self._catalog_lock:
            if (
                self._catalog_loaded
                and not force
                and (time.monotonic() - self._catalog_loaded_at) < self.catalog_ttl_s
            ):
                return

            # Build every catalog structure in locals, then swap atomically so concurrent
            # readers never observe a partially cleared index.
            entities_by_id: dict[str, Any] = {}
            alias_index: list[tuple[str, str, int]] = []
            evidence_by_target: dict[str, list[str]] = {}
            entities_by_chunk: dict[str, list[str]] = {}
            source_by_sv: dict[str, str] = {}
            entity_chunk_df: dict[str, int] = {}

            cur = None
            while True:
                page = await self.graph.entities.list(limit=500, cursor=cur)
                for ent in page.items:
                    entities_by_id[ent.id] = ent
                    names = [ent.name] + list(ent.aliases or [])
                    for raw_name in names:
                        norm = raw_name.strip().lower()
                        if len(norm) >= 2:
                            alias_index.append((norm, ent.id, len(norm.split())))
                if not page.next_cursor:
                    break
                cur = page.next_cursor
            # Prefer longer/more specific names first
            alias_index.sort(key=lambda x: (-x[2], -len(x[0])))

            # Load Evidence nodes from HydraDB once for O(1) relation/entity/source_version -> SEC chunk_uid mapping
            ev_id_gt: str | None = None
            while True:
                ev_nodes = await self.graph.store.match_nodes(self.graph.namespace, "Evidence", limit=1000, id_gt=ev_id_gt)
                if not ev_nodes:
                    break
                for ev in ev_nodes:
                    sid = ev.get("source_id")
                    if not isinstance(sid, str) or sid not in self.chunk_by_uid:
                        continue
                    tid = ev.get("target_id")
                    if isinstance(tid, str) and tid:
                        lst = evidence_by_target.setdefault(tid, [])
                        if sid not in lst:
                            lst.append(sid)
                    sv = ev.get("source_version")
                    if isinstance(sv, str) and sv and sv not in source_by_sv:
                        source_by_sv[sv] = sid
                if len(ev_nodes) < 1000:
                    break
                last_id = ev_nodes[-1].get("id")
                if not isinstance(last_id, str) or last_id == ev_id_gt:
                    break
                ev_id_gt = last_id

            for tid, uids in evidence_by_target.items():
                if not tid.startswith("relation:"):
                    entity_chunk_df[tid] = len(uids)
                    for uid in uids:
                        entities_by_chunk.setdefault(uid, []).append(tid)

            # Precompute (or load disk-cached) normalized MiniLM embeddings over short entity names for fast semantic seeding
            entity_ids_order = list(entities_by_id.keys())
            entity_embeddings: np.ndarray | None = None
            if entity_ids_order:
                ent_texts = [
                    f"{entities_by_id[eid].name} ({entities_by_id[eid].type})"
                    for eid in entity_ids_order
                ]
                cache_key = hashlib.sha256(
                    (self.embedder.model + "\n" + str(len(entity_ids_order)) + "\n" + "\n".join(entity_ids_order)).encode("utf-8")
                ).hexdigest()[:16]
                ent_cache = DATA_DIR / f"entity_emb_{cache_key}.npy"
                if ent_cache.is_file():
                    arr = np.load(ent_cache)
                    if arr.shape[0] == len(entity_ids_order):
                        entity_embeddings = np.asarray(arr, dtype=np.float32)
                if entity_embeddings is None:
                    e_vecs = await asyncio.to_thread(
                        self.embedder.encoder.encode,
                        ent_texts,
                        batch_size=128,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )
                    entity_embeddings = np.asarray(e_vecs, dtype=np.float32)
                    ent_cache.parent.mkdir(parents=True, exist_ok=True)
                    np.save(ent_cache, entity_embeddings)

            # Atomic swap: no awaits inside this block.
            self._entities_by_id = entities_by_id
            self._alias_index = alias_index
            self._evidence_by_target = evidence_by_target
            self._entities_by_chunk = entities_by_chunk
            self._source_by_sv = source_by_sv
            self._entity_chunk_df = entity_chunk_df
            self._entity_ids_order = entity_ids_order
            self._entity_embeddings = entity_embeddings
            self._catalog_loaded = True
            self._catalog_loaded_at = time.monotonic()

    def _semantic_anchor_entities(self, q_vec: np.ndarray, *, top_n: int = 6, min_sim: float = 0.48) -> list[str]:
        if self._entity_embeddings is None or not self._entity_ids_order:
            return []
        sims = self._entity_embeddings @ np.asarray(q_vec, dtype=np.float32)
        top_idx = np.argsort(-sims)[: top_n * 2]
        out: list[str] = []
        for i in top_idx:
            if float(sims[int(i)]) < min_sim:
                break
            eid = self._entity_ids_order[int(i)]
            # Avoid pure company hubs dominating semantic entity matches
            if eid.startswith("company:") and eid.split(":", 1)[1].upper() in TICKER_TO_COMPANY:
                continue
            out.append(eid)
            if len(out) >= top_n:
                break
        return out

    def _detect_mentioned_tickers(self, query: str) -> list[str]:
        q_low = query.lower()
        found: list[str] = []
        for ticker, full_name in TICKER_TO_COMPANY.items():
            # Whole-word ticker match OR distinctive company name match
            short_co = full_name.split(",")[0].replace(" Corporation", "").replace(" Inc.", "").replace(" Incorporated", "").strip().lower()
            if re.search(rf"\b{re.escape(ticker.lower())}\b", q_low) or (len(short_co) >= 4 and short_co in q_low):
                found.append(ticker)
        return found

    def _detect_mentioned_years(self, query: str) -> list[int]:
        return sorted({int(y) for y in _YEAR_RE.findall(query)})

    def _match_anchor_entities(self, query: str, max_anchors: int = 10) -> list[str]:
        q_low = query.lower()
        matched: list[str] = []
        seen: set[str] = set()
        for norm, eid, _ in self._alias_index:
            if eid in seen:
                continue
            if norm in _STOPWORDS or len(norm) < 3 and norm.upper() not in TICKER_TO_COMPANY:
                continue
            if re.search(rf"(?<![a-z0-9]){re.escape(norm)}(?![a-z0-9])", q_low):
                matched.append(eid)
                seen.add(eid)
                if len(matched) >= max_anchors:
                    break
        return matched

    def _rel_to_edge(self, rel: Any) -> GraphPathEdge:
        f_ent = self._entities_by_id.get(rel.from_entity)
        t_ent = self._entities_by_id.get(rel.to_entity)
        ev_uids: list[str] = list(self._evidence_by_target.get(rel.id, []))
        for ev in getattr(rel, "evidence", None) or []:
            sid = getattr(ev, "source_id", None)
            if sid and sid in self.chunk_by_uid and sid not in ev_uids:
                ev_uids.append(sid)
        sv = getattr(rel, "source_version", None)
        if isinstance(sv, str) and sv in self._source_by_sv:
            sv_uid = self._source_by_sv[sv]
            if sv_uid not in ev_uids:
                ev_uids.append(sv_uid)
        ev_time = None
        if getattr(rel, "event_time", None) is not None:
            ev_time = rel.event_time.isoformat()[:10] if hasattr(rel.event_time, "isoformat") else str(rel.event_time)[:10]
        inv_at = None
        if getattr(rel, "invalidated_at", None) is not None:
            inv_at = rel.invalidated_at.isoformat()[:10] if hasattr(rel.invalidated_at, "isoformat") else str(rel.invalidated_at)[:10]
        return GraphPathEdge(
            from_id=rel.from_entity,
            from_name=f_ent.name if f_ent else rel.from_entity,
            relation_type=rel.type,
            to_id=rel.to_entity,
            to_name=t_ent.name if t_ent else rel.to_entity,
            event_time=ev_time,
            is_current=bool(getattr(rel, "is_current", True)),
            invalidated_at=inv_at,
            properties=dict(getattr(rel, "properties", None) or {}),
            source_uids=ev_uids,
            invalidated_by=getattr(rel, "invalidated_by", None),
            relation_id=getattr(rel, "id", None),
        )

    def _raw_edge_to_graph_edge(self, raw: dict[str, Any]) -> GraphPathEdge:
        from_id = str(raw.get("from_id") or "")
        to_id = str(raw.get("to_id") or "")
        rtype = str(raw.get("type") or "")
        props = dict(raw.get("props") or {})
        rel_id = props.get("id")
        f_ent = self._entities_by_id.get(from_id)
        t_ent = self._entities_by_id.get(to_id)

        ev_uids: list[str] = []
        if isinstance(rel_id, str) and rel_id:
            ev_uids.extend(self._evidence_by_target.get(rel_id, []))
        sv = props.get("source_version")
        if isinstance(sv, str) and sv in self._source_by_sv:
            sv_uid = self._source_by_sv[sv]
            if sv_uid not in ev_uids:
                ev_uids.append(sv_uid)

        raw_ev_time = props.get("event_time")
        ev_time = str(raw_ev_time)[:10] if raw_ev_time else None
        raw_inv = props.get("invalidated_at")
        inv_at = str(raw_inv)[:10] if raw_inv else None
        inv_by = props.get("invalidated_by")
        is_current = inv_at is None

        user_props: dict[str, Any] = {}
        raw_user_props = props.get("properties")
        if isinstance(raw_user_props, str):
            try:
                parsed = json.loads(raw_user_props)
                if isinstance(parsed, dict):
                    user_props = parsed
            except Exception:
                user_props = {}
        elif isinstance(raw_user_props, dict):
            user_props = dict(raw_user_props)

        return GraphPathEdge(
            from_id=from_id,
            from_name=f_ent.name if f_ent else from_id,
            relation_type=rtype,
            to_id=to_id,
            to_name=t_ent.name if t_ent else to_id,
            event_time=ev_time,
            is_current=is_current,
            invalidated_at=inv_at,
            properties=user_props,
            source_uids=ev_uids,
            invalidated_by=str(inv_by) if inv_by else None,
            relation_id=str(rel_id) if rel_id else None,
        )

    async def get_temporal_history(
        self,
        from_entity_ids: list[str],
        *,
        rel_types: tuple[str, ...] = TEMPORAL_REL_TYPES,
        as_of: str | None = None,
        issuer_ticker: str | None = None,
        limit_per_type: int = 200,
    ) -> list[dict[str, Any]]:
        """Query HydraDB for BOTH current and superseded Entity->Entity edges grouped by (from_entity, relation_type).

        SelfGraph's max_count=1 supersession creates a new relation id when the target entity changes
        (e.g., maturity year 2026 -> 2029), invalidating the prior edge on the same (from_entity, type).
        Grouping by (from_entity, type) across current_only=False surfaces all changed-target supersessions.
        Provenance is filtered point-in-time at `as_of` and per `issuer_ticker`, and each version's
        `is_current` is recomputed as a half-open [event_time, invalidated_at) validity at the cutoff.
        """
        await self.load_catalog()
        clean_ids = list(dict.fromkeys(eid for eid in from_entity_ids if eid))
        if not clean_ids:
            return []

        as_of_cut = str(as_of)[:10] if as_of else None
        as_of_year = int(as_of_cut[:4]) if as_of_cut else None
        tkr = issuer_ticker.upper() if issuer_ticker else None
        max_corpus_fy = max((c.fiscal_year for c in self.chunks), default=0)
        grouped: dict[tuple[str, str], list[GraphPathEdge]] = {}
        seen_sig: set[tuple[str, str, str, str | None, str | None]] = set()

        def _filter_uids(edge: GraphPathEdge) -> list[str]:
            uids = edge.source_uids
            if as_of_year is not None:
                uids = [
                    u
                    for u in uids
                    if u in self.chunk_by_uid and self.chunk_by_uid[u].fiscal_year <= as_of_year
                ]
            if tkr is not None:
                uids = [
                    u
                    for u in uids
                    if u in self.chunk_by_uid and self.chunk_by_uid[u].ticker.upper() == tkr
                ]
            if edge.event_time:
                try:
                    ey = int(str(edge.event_time)[:4])
                except ValueError:
                    ey = 0
                if ey:
                    # Prefer revision-matched provenance: a version disclosed in FY ey, or (for
                    # subsequent events past the last filing year) in the latest filing FY ey-1.
                    matched = [
                        u
                        for u in uids
                        if self.chunk_by_uid[u].fiscal_year == ey
                        or (ey > max_corpus_fy and self.chunk_by_uid[u].fiscal_year == ey - 1)
                    ]
                    if matched:
                        uids = matched
            return uids

        async def _fetch_type(rtype: str) -> list[dict[str, Any]]:
            return await self.graph.store.match_edges(
                self.graph.namespace,
                from_label="Entity",
                to_label="Entity",
                from_in=clean_ids,
                type=rtype,
                current_only=False,
                limit=limit_per_type,
            )

        batches = await asyncio.gather(*[_fetch_type(rt) for rt in rel_types])
        for batch in batches:
            for raw in batch:
                edge = self._raw_edge_to_graph_edge(raw)
                if as_of_cut and edge.event_time and edge.event_time > as_of_cut:
                    continue
                edge.source_uids = _filter_uids(edge)
                if tkr is not None and not edge.source_uids:
                    continue
                if as_of_cut is None:
                    valid_at_cutoff = bool(edge.is_current)
                else:
                    valid_at_cutoff = (edge.event_time is None or edge.event_time <= as_of_cut) and (
                        edge.invalidated_at is None or edge.invalidated_at > as_of_cut
                    )
                edge.is_current = valid_at_cutoff
                sig = (edge.from_id, edge.relation_type, edge.to_id, edge.event_time, edge.invalidated_at)
                if sig in seen_sig:
                    continue
                seen_sig.add(sig)
                grouped.setdefault((edge.from_id, edge.relation_type), []).append(edge)

        chains: list[dict[str, Any]] = []
        for (fid, rtype), edges in grouped.items():
            # Sort chronologically: oldest event_time first, superseded before current
            edges.sort(key=lambda e: (e.event_time or "", 1 if e.is_current else 0, e.to_name))
            has_superseded = any(not e.is_current for e in edges)
            has_changed_target = len({e.to_id for e in edges}) > 1
            f_ent = self._entities_by_id.get(fid)
            current_edges = [e for e in edges if e.is_current]
            active = bool(current_edges)
            latest = current_edges[-1] if active else None
            chains.append(
                {
                    "from_id": fid,
                    "from_name": f_ent.name if f_ent else fid,
                    "relation_type": rtype,
                    "current_to_id": latest.to_id if latest else None,
                    "current_to_name": latest.to_name if latest else None,
                    "active_at_cutoff": active,
                    "has_superseded": has_superseded,
                    "changed_target": has_changed_target,
                    "version_count": len(edges),
                    "versions": edges,
                }
            )
        chains.sort(key=lambda c: (not c["changed_target"], not c["has_superseded"], -c["version_count"], c["from_name"], c["relation_type"]))
        return chains

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 6,
        max_context_chars: int = 18_000,
        as_of: str | None = None,
        run_answerability: bool = True,
        graph_mode: str = "full",
        strict_graph_errors: bool = False,
        include_temporal: bool = True,
    ) -> GraphRetrievalOutput:
        """Retrieve SEC 10-K evidence with controlled ablation modes.

        graph_mode:
          - "none": Matched non-graph control (identical focused BM25 + dense + company/year metadata + quotas; zero HydraDB graph boost or graph prompt facts).
          - "evidence_only": Matched base + HydraDB 2-hop Evidence co-entity bridges (no live neighbors/find_path boost).
          - "traversal_only": Matched base + live HydraDB neighbors / find_path / temporal history (no Evidence co-entity bridge boost).
          - "full": Complete FilingGraph (matched base + HydraDB 2-hop Evidence bridges + live HydraDB neighbors / find_path / changed-target temporal supersession + graph evidence paths header).
        """
        if graph_mode not in ("full", "evidence_only", "traversal_only", "none"):
            raise ValueError(f"Unsupported graph_mode: {graph_mode!r}")

        t0 = time.perf_counter()
        graph_errors: list[str] = []

        use_evidence = graph_mode in ("full", "evidence_only")
        use_traversal = graph_mode in ("full", "traversal_only")

        if graph_mode != "none":
            try:
                await self.load_catalog()
            except Exception as exc:
                msg = f"load_catalog failed: {exc}"
                graph_errors.append(msg)
                if strict_graph_errors:
                    raise RuntimeError(msg) from exc

        q_vec = self.embedder.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        mentioned_tickers = self._detect_mentioned_tickers(query)
        mentioned_ticker_set = set(mentioned_tickers)
        mentioned_years = self._detect_mentioned_years(query)
        filing_years_mentioned = [y for y in mentioned_years if y in (2022, 2023, 2024)]

        # Restrict eligible chunks if as_of is explicitly set (e.g. UI fiscal-year slider)
        as_of_year: int | None = None
        if as_of:
            m_yr = _YEAR_RE.search(as_of)
            if m_yr:
                as_of_year = int(m_yr.group(1))

        # 1. IDENTICAL non-graph base scoring across ALL modes (matched_nograph vs graph arms)
        q_tok_list = _tokenize(query)
        q_tokens = set(q_tok_list)
        bm25_norm = self._bm25_scores(q_tok_list)
        dense_sims = self.chunk_embeddings @ np.asarray(q_vec, dtype=np.float32)

        co_focused_bm25: dict[str, dict[str, float]] = {}
        co_focused_dense: dict[str, np.ndarray] = {}
        if len(mentioned_tickers) >= 2:
            co_name_tokens: dict[str, set[str]] = {
                tkr: set(_tokenize(f"{tkr} {TICKER_TO_COMPANY.get(tkr, '')}"))
                for tkr in mentioned_tickers
            }
            clauses = [
                cl.strip()
                for cl in re.split(
                    r"\b(?:and|while|whereas|versus|vs\.?|compared to|compared with)\b|[,;?]",
                    query,
                    flags=re.I,
                )
                if cl.strip()
            ]
            co_queries: list[tuple[str, str]] = []
            for tkr in mentioned_tickers:
                other_toks: set[str] = set()
                for ot in mentioned_tickers:
                    if ot != tkr:
                        other_toks |= co_name_tokens[ot]
                other_toks -= co_name_tokens[tkr]
                filtered_q = [t for t in q_tok_list if t not in other_toks]
                co_focused_bm25[tkr] = self._bm25_scores(filtered_q)
                kept_clauses = [
                    cl
                    for cl in clauses
                    if not (set(_tokenize(cl)) & other_toks) or (set(_tokenize(cl)) & co_name_tokens[tkr])
                ]
                co_q_text = " ".join(kept_clauses) if kept_clauses else query
                co_queries.append((tkr, co_q_text))
            co_vecs = self.embedder.encoder.encode(
                [txt for _, txt in co_queries],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for (tkr, _), vec in zip(co_queries, co_vecs):
                co_focused_dense[tkr] = self.chunk_embeddings @ np.asarray(vec, dtype=np.float32)

        base_score: dict[str, float] = {}
        for uid, chunk in self.chunk_by_uid.items():
            if as_of_year is not None and chunk.fiscal_year > as_of_year:
                continue
            idx = self.uid_to_idx[uid]
            d_sim = float(dense_sims[idx])
            if chunk.ticker in co_focused_dense:
                d_sim = 0.45 * d_sim + 0.55 * float(co_focused_dense[chunk.ticker][idx])
            bm25_s = (
                float(co_focused_bm25[chunk.ticker].get(uid, 0.0))
                if chunk.ticker in co_focused_bm25
                else float(bm25_norm.get(uid, 0.0))
            )
            co_bonus = 0.0
            if mentioned_ticker_set:
                co_bonus = 0.16 if chunk.ticker in mentioned_ticker_set else -0.22

            fy_bonus = 0.0
            if len(filing_years_mentioned) == 1:
                y0 = filing_years_mentioned[0]
                if chunk.fiscal_year == y0:
                    fy_bonus = 0.22
                elif chunk.fiscal_year == y0 + 1:
                    fy_bonus = 0.05
                else:
                    fy_bonus = -0.08
            elif len(filing_years_mentioned) >= 2:
                fy_bonus = 0.16 if chunk.fiscal_year in filing_years_mentioned else -0.06
            elif mentioned_years:
                if any((y + 1) == chunk.fiscal_year for y in mentioned_years if y < 2022):
                    fy_bonus = 0.08

            base_score[uid] = 0.30 * d_sim + 0.70 * bm25_s + co_bonus + fy_bonus

        is_multi_co = len(mentioned_tickers) >= 2
        is_multi_yr = (not is_multi_co) and len(filing_years_mentioned) >= 2

        # 2. Pure matched non-graph control short-circuit (zero HydraDB calls, identical quotas & strict packer)
        if graph_mode == "none":
            selected_uids: list[str] = []

            def _pick_nograph(predicate) -> str | None:
                best_uid, best_val = None, -1e9
                for uid, val in base_score.items():
                    if uid in selected_uids:
                        continue
                    if predicate(self.chunk_by_uid[uid]):
                        if val > best_val:
                            best_val, best_uid = val, uid
                if best_uid is not None:
                    selected_uids.append(best_uid)
                return best_uid

            if is_multi_co:
                per_co = max(1, min(3, top_k // len(mentioned_tickers)))
                for _ in range(per_co):
                    for tkr in mentioned_tickers:
                        if len(selected_uids) >= top_k:
                            break
                        _pick_nograph(lambda c, t=tkr: c.ticker == t)
            if is_multi_yr and len(selected_uids) < top_k:
                per_yr = max(1, min(3, (top_k - len(selected_uids)) // len(filing_years_mentioned)))
                for _ in range(per_yr):
                    for yr in filing_years_mentioned:
                        if len(selected_uids) >= top_k:
                            break
                        if mentioned_ticker_set:
                            _pick_nograph(lambda c, y=yr: c.fiscal_year == y and c.ticker in mentioned_ticker_set)
                        else:
                            _pick_nograph(lambda c, y=yr: c.fiscal_year == y)
            for uid, _ in sorted(base_score.items(), key=lambda kv: -kv[1]):
                if len(selected_uids) >= top_k:
                    break
                if uid not in selected_uids:
                    selected_uids.append(uid)

            picked_chunks = [self.chunk_by_uid[u] for u in selected_uids]
            picked_scores = [base_score[u] for u in selected_uids]
            final_chunks, final_scores, context = pack_context_strict(picked_chunks, picked_scores, max_context_chars)
            return GraphRetrievalOutput(
                chunks=final_chunks,
                chunk_scores=final_scores,
                context=context,
                graph_edges=[],
                connecting_paths=[],
                superseded_edges=[],
                seed_entities=[],
                answerability={"verdict": "skipped", "reason": "graph_mode=none"},
                retrieval_s=time.perf_counter() - t0,
                graph_mode="none",
                supplied_graph_edges=[],
                graph_errors=[],
                degraded=False,
            )

        def _is_co_hub(eid: str) -> bool:
            return eid.startswith("company:") and eid.split(":", 1)[1].upper() in TICKER_TO_COMPANY

        # 3. Seed chunks for topology-clean HydraDB 2-hop Evidence co-entity bridge expansion
        seed_chunks: list[tuple[str, float]] = []
        if is_multi_co:
            for tkr in mentioned_tickers:
                co_top = sorted(
                    ((u, s) for u, s in base_score.items() if self.chunk_by_uid[u].ticker == tkr),
                    key=lambda kv: -kv[1],
                )[:2]
                seed_chunks.extend(co_top)
        elif is_multi_yr:
            for yr in filing_years_mentioned:
                yr_top = sorted(
                    (
                        (u, s)
                        for u, s in base_score.items()
                        if self.chunk_by_uid[u].fiscal_year == yr
                        and (not mentioned_ticker_set or self.chunk_by_uid[u].ticker in mentioned_ticker_set)
                    ),
                    key=lambda kv: -kv[1],
                )[:2]
                seed_chunks.extend(yr_top)
        else:
            seed_chunks = sorted(base_score.items(), key=lambda kv: -kv[1])[:2]

        # 4. HydraDB 2-Hop Evidence Co-Entity Bridges (Chunk_A <-[Evidence]- Rare Canonical Entity -[Evidence]-> Chunk_B)
        graph_boost: dict[str, float] = {}
        if use_evidence and not graph_errors:
            for rank_i, (s_uid, _) in enumerate(seed_chunks):
                s_chunk = self.chunk_by_uid[s_uid]
                s_conf = 1.0 if rank_i == 0 else 0.7
                for eid in self._entities_by_chunk.get(s_uid, []):
                    if _is_co_hub(eid):
                        continue
                    ev_uids = self._evidence_by_target.get(eid, [])
                    df = len(ev_uids)
                    if df < 2 or df > 12:
                        continue
                    ent = self._entities_by_id.get(eid)
                    type_mul = 0.45 if (ent and ent.type == "Thing") else 1.0
                    ent_toks = set(_tokenize(ent.name + " " + " ".join(ent.aliases or []))) if ent else set()
                    ov = len(ent_toks & q_tokens)
                    q_mul = 1.45 if ov >= 2 else (1.15 if ov == 1 else 0.75)
                    idf_w = s_conf * type_mul * q_mul / math.log(2.0 + df)
                    for t_uid in ev_uids:
                        if t_uid == s_uid or t_uid not in base_score:
                            continue
                        t_chunk = self.chunk_by_uid[t_uid]
                        if is_multi_co:
                            if t_chunk.ticker != s_chunk.ticker and t_chunk.ticker in mentioned_ticker_set:
                                graph_boost[t_uid] = graph_boost.get(t_uid, 0.0) + 0.08 * idf_w
                            elif df <= 6 and t_chunk.ticker == s_chunk.ticker and t_chunk.page_id != s_chunk.page_id:
                                graph_boost[t_uid] = graph_boost.get(t_uid, 0.0) + 0.05 * idf_w
                        elif is_multi_yr:
                            if (
                                t_chunk.ticker == s_chunk.ticker
                                and t_chunk.fiscal_year != s_chunk.fiscal_year
                                and t_chunk.fiscal_year in filing_years_mentioned
                            ):
                                graph_boost[t_uid] = graph_boost.get(t_uid, 0.0) + 0.09 * idf_w
                        else:
                            if (
                                df <= 8
                                and t_chunk.ticker == s_chunk.ticker
                                and t_chunk.fiscal_year == s_chunk.fiscal_year
                                and t_chunk.page_id != s_chunk.page_id
                            ):
                                graph_boost[t_uid] = graph_boost.get(t_uid, 0.0) + 0.18 * idf_w
                            elif (
                                df <= 6
                                and t_chunk.ticker == s_chunk.ticker
                                and t_chunk.fiscal_year != s_chunk.fiscal_year
                                and not filing_years_mentioned
                            ):
                                graph_boost[t_uid] = graph_boost.get(t_uid, 0.0) + 0.08 * idf_w

        # 5. Live HydraDB Graph Traversal (neighbors, find_path, and changed-target (from_entity, type) temporal supersession)
        exact_anchors = self._match_anchor_entities(query, max_anchors=10) if not graph_errors else []
        sem_anchors = self._semantic_anchor_entities(q_vec, top_n=8, min_sim=0.45) if not graph_errors else []
        matched_anchors: list[str] = list(exact_anchors)
        for aid in sem_anchors:
            if aid not in matched_anchors:
                matched_anchors.append(aid)
        for tkr in mentioned_tickers:
            cid = f"company:{tkr.lower()}"
            if cid in self._entities_by_id and cid not in matched_anchors:
                matched_anchors.append(cid)

        # Also seed anchor entities from top seed chunks so non-named concepts still traverse HydraDB!
        for s_uid, _ in seed_chunks[:2]:
            for eid in self._entities_by_chunk.get(s_uid, []):
                if not _is_co_hub(eid) and eid not in matched_anchors and self._entity_chunk_df.get(eid, 0) <= 10:
                    ent = self._entities_by_id.get(eid)
                    if ent and ent.type != "Thing":
                        matched_anchors.append(eid)
                        if len(matched_anchors) >= 14:
                            break
            if len(matched_anchors) >= 14:
                break

        specific_anchors = [aid for aid in matched_anchors if not _is_co_hub(aid)]
        hub_anchors = [aid for aid in matched_anchors if _is_co_hub(aid)]
        seed_ids: list[str] = list(matched_anchors[:12])

        relations_by_key: dict[tuple[str, int], Any] = {}
        walked_neighbor_ids: set[str] = set()
        superseded_edges: list[GraphPathEdge] = []
        connecting_paths: list[list[GraphPathEdge]] = []
        chunk_edges: dict[str, list[GraphPathEdge]] = {}
        traversal_boost: dict[str, float] = {}

        if use_traversal and not graph_errors:
            async def _safe_neighbors(aid: str, lim: int):
                try:
                    return aid, await self.graph.neighbors(
                        aid,
                        depth=1,
                        direction="both",
                        limit=lim,
                        as_of=as_of,
                    )
                except Exception as exc:
                    msg = f"neighbors({aid}) failed: {exc}"
                    graph_errors.append(msg)
                    if strict_graph_errors:
                        raise RuntimeError(msg) from exc
                    return aid, None

            nb_targets: list[tuple[str, int]] = [(aid, 40) for aid in specific_anchors[:6]] + [
                (hid, 20) for hid in hub_anchors[:1]
            ]
            if nb_targets:
                nb_results = await asyncio.gather(*[_safe_neighbors(aid, lim) for aid, lim in nb_targets])
                for aid, nb in nb_results:
                    if nb is None:
                        continue
                    for nitem in nb.neighbors:
                        self._entities_by_id[nitem.entity.id] = nitem.entity
                        walked_neighbor_ids.add(nitem.entity.id)
                    for rel in nb.relations:
                        relations_by_key[(rel.id, getattr(rel, "revision", 1))] = rel

            # Changed-target temporal supersession lookup via HydraDB store.match_edges(..., current_only=False)
            # Only inspect specific non-hub anchors (never company hubs like company:amt) to avoid unrelated entity noise
            if include_temporal and as_of is None:
                temporal_from_ids: list[str] = list(dict.fromkeys(specific_anchors[:6]))
                for rel in relations_by_key.values():
                    if (
                        rel.type in TEMPORAL_REL_TYPES
                        and not _is_co_hub(rel.from_entity)
                        and rel.from_entity not in temporal_from_ids
                    ):
                        temporal_from_ids.append(rel.from_entity)
                        if len(temporal_from_ids) >= 10:
                            break
                if temporal_from_ids:
                    try:
                        chains = await self.get_temporal_history(temporal_from_ids, as_of=as_of, limit_per_type=60)
                        for ch in chains:
                            if ch["has_superseded"]:
                                for edge in ch["versions"]:
                                    if not edge.is_current:
                                        superseded_edges.append(edge)
                                    for uid in edge.source_uids:
                                        if uid in self.chunk_by_uid:
                                            chunk_edges.setdefault(uid, []).append(edge)
                    except Exception as exc:
                        msg = f"get_temporal_history failed: {exc}"
                        graph_errors.append(msg)
                        if strict_graph_errors:
                            raise RuntimeError(msg) from exc

            # Parallelized shortest-path bridging in HydraDB between top specific anchors + mentioned company hubs
            path_endpoints = (specific_anchors[:3] + hub_anchors[:1])[:4]
            anchor_pairs = [
                (path_endpoints[i], path_endpoints[j])
                for i in range(len(path_endpoints))
                for j in range(i + 1, len(path_endpoints))
            ]

            async def _safe_path(a: str, b: str):
                if _is_co_hub(a) and _is_co_hub(b):
                    return None
                d_max = 2 if (_is_co_hub(a) or _is_co_hub(b)) else 3
                try:
                    return await self.graph.find_path(a, b, max_depth=d_max, direction="both", as_of=as_of)
                except Exception as exc:
                    msg = f"find_path({a}, {b}) failed: {exc}"
                    graph_errors.append(msg)
                    if strict_graph_errors:
                        raise RuntimeError(msg) from exc
                    return None

            if anchor_pairs:
                path_results = await asyncio.gather(*[_safe_path(a, b) for a, b in anchor_pairs])
                for p in path_results:
                    if p and p.found and p.steps:
                        path_edges: list[GraphPathEdge] = []
                        for step in p.steps:
                            self._entities_by_id[step.entity.id] = step.entity
                            walked_neighbor_ids.add(step.entity.id)
                            relations_by_key[(step.relation.id, getattr(step.relation, "revision", 1))] = step.relation
                            ge = self._rel_to_edge(step.relation)
                            path_edges.append(ge)
                            for uid in ge.source_uids:
                                if uid in base_score:
                                    traversal_boost[uid] = traversal_boost.get(uid, 0.0) + 0.02
                        connecting_paths.append(path_edges)

            # Map walked neighborhood relations onto their source chunks for provenance & traversal_only scoring
            for rel in relations_by_key.values():
                ge = self._rel_to_edge(rel)
                edge_text = f"{ge.from_name} {ge.relation_type} {ge.to_name}"
                e_ov = len(q_tokens & set(_tokenize(edge_text)))
                for uid in ge.source_uids:
                    if uid in self.chunk_by_uid:
                        chunk_edges.setdefault(uid, []).append(ge)
                        if not use_evidence and e_ov > 0 and uid in base_score:
                            traversal_boost[uid] = traversal_boost.get(uid, 0.0) + 0.02 * min(e_ov, 3)

        # Combine matched base + bounded HydraDB Evidence co-entity bridge boost
        # (In "full" mode, live neighbors/find_path/temporal history supply structured paths, supersession,
        # and provenance without displacing proven 2-hop Evidence bridge chunk rankings; "traversal_only" isolates traversal.)
        combined: dict[str, float] = {}
        for uid, s in base_score.items():
            g_ev = min(graph_boost.get(uid, 0.0), 0.30) if use_evidence else 0.0
            g_tr = min(traversal_boost.get(uid, 0.0), 0.18) if (use_traversal and not use_evidence) else 0.0
            combined[uid] = s + g_ev + g_tr

        # 6. IDENTICAL Balanced Bucket Selection with Hop-1 Protection across ALL topologies!
        selected_uids = []

        def _pick_from(predicate, score_map: dict[str, float]) -> str | None:
            best_uid, best_val = None, -1e9
            for uid, val in score_map.items():
                if uid in selected_uids:
                    continue
                if predicate(self.chunk_by_uid[uid]):
                    if val > best_val:
                        best_val, best_uid = val, uid
            if best_uid is not None:
                selected_uids.append(best_uid)
            return best_uid

        if is_multi_co:
            per_co = max(1, min(3, top_k // len(mentioned_tickers)))
            for r_i in range(per_co):
                s_map = base_score if r_i == 0 else combined
                for tkr in mentioned_tickers:
                    if len(selected_uids) >= top_k:
                        break
                    _pick_from(lambda c, t=tkr: c.ticker == t, s_map)
        elif is_multi_yr:
            per_yr = max(1, min(3, top_k // len(filing_years_mentioned)))
            for r_i in range(per_yr):
                s_map = base_score if r_i == 0 else combined
                for yr in filing_years_mentioned:
                    if len(selected_uids) >= top_k:
                        break
                    if mentioned_ticker_set:
                        _pick_from(lambda c, y=yr: c.fiscal_year == y and c.ticker in mentioned_ticker_set, s_map)
                    else:
                        _pick_from(lambda c, y=yr: c.fiscal_year == y, s_map)
        else:
            # Intra-doc / single-bucket: protect #1 direct hit in slot [1], let HydraDB Evidence bridges lift Hop-2/3 into [2..k]
            if seed_chunks and top_k >= 1:
                selected_uids.append(seed_chunks[0][0])

        for uid, _ in sorted(combined.items(), key=lambda kv: -kv[1]):
            if len(selected_uids) >= top_k:
                break
            if uid not in selected_uids:
                selected_uids.append(uid)

        picked_chunks = [self.chunk_by_uid[u] for u in selected_uids]
        picked_scores = [combined[u] for u in selected_uids]

        # 7. Assemble strictly chunk-grounded Graph Evidence Paths (100% backed by selected_uids & mentioned companies!)
        selected_uid_set = set(selected_uids)

        def _edge_is_grounded(e: GraphPathEdge) -> bool:
            if not e.source_uids:
                return False
            backed = [u for u in e.source_uids if u in selected_uid_set]
            if not backed:
                return False
            if mentioned_ticker_set:
                if _is_co_hub(e.from_id) and e.from_id.split(":", 1)[1].upper() not in mentioned_ticker_set:
                    return False
                if _is_co_hub(e.to_id) and e.to_id.split(":", 1)[1].upper() not in mentioned_ticker_set:
                    return False
                if not any(self.chunk_by_uid[u].ticker in mentioned_ticker_set for u in backed if u in self.chunk_by_uid):
                    return False
            return True

        selected_edges: list[GraphPathEdge] = []
        seen_edge_sig: set[tuple[str, str, str, str | None, bool]] = set()
        for p in connecting_paths:
            for e in p:
                if not _edge_is_grounded(e):
                    continue
                sig = (e.from_id, e.relation_type, e.to_id, e.event_time, e.is_current)
                if sig not in seen_edge_sig:
                    seen_edge_sig.add(sig)
                    selected_edges.append(e)
        for uid in selected_uids:
            for e in chunk_edges.get(uid, []):
                if not _edge_is_grounded(e):
                    continue
                sig = (e.from_id, e.relation_type, e.to_id, e.event_time, e.is_current)
                if sig not in seen_edge_sig:
                    seen_edge_sig.add(sig)
                    selected_edges.append(e)

        # Pack numbered SEC 10-K excerpts FIRST so graph annotations NEVER displace or truncate retrieved excerpts,
        # then append compact chunk-grounded HydraDB Graph Evidence Paths within remaining strict max_context_chars budget!
        final_chunks, final_scores, chunk_context = pack_context_strict(
            picked_chunks,
            picked_scores,
            max_context_chars,
        )

        supplied_graph_edges: list[GraphPathEdge] = []
        graph_lines: list[str] = []
        remaining_budget = max_context_chars - len(chunk_context)
        if remaining_budget > 120 and selected_edges:
            footer_prefix = "\n\nHYDRADB GRAPH EVIDENCE PATHS (grounded in excerpts above):"
            used_footer = len(footer_prefix)
            for e in selected_edges[:8]:
                status = "CURRENT" if e.is_current else f"SUPERSEDED {e.invalidated_at or ''}".strip()
                yr_tag = e.event_time[:4] if e.event_time else "n/a"
                prop_s = ""
                if e.properties:
                    trimmed = {k: str(v)[:50] for k, v in list(e.properties.items())[:3]}
                    prop_s = " " + json.dumps(trimmed, ensure_ascii=False)
                line = f"\n[G{len(supplied_graph_edges) + 1}] ({yr_tag}, {status}) {e.from_name} -[{e.relation_type}]-> {e.to_name}{prop_s}"
                if used_footer + len(line) > remaining_budget:
                    break
                used_footer += len(line)
                graph_lines.append(line)
                supplied_graph_edges.append(e)
            context = chunk_context + footer_prefix + "".join(graph_lines) if graph_lines else chunk_context
        else:
            context = chunk_context

        # Annotate edge provenance vs the actually-packed excerpts and whether each edge was supplied to the model
        final_uid_set = {c.chunk_uid for c in final_chunks}
        supplied_obj_ids = {id(e) for e in supplied_graph_edges}
        for e in (
            list(selected_edges)
            + list(superseded_edges)
            + [edge for path in connecting_paths for edge in path]
        ):
            e.in_retrieved_sources = bool(set(e.source_uids) & final_uid_set)
            e.supplied_to_model = id(e) in supplied_obj_ids

        # Rank connecting paths: fully evidence-backed multi-hop paths first
        def _path_rank(path: list[GraphPathEdge]) -> tuple[float, int, int]:
            if not path:
                return (0.0, 0, 0)
            frac = sum(1 for e in path if e.in_retrieved_sources) / len(path)
            fully_backed = 1 if frac == 1.0 and len(path) >= 2 else 0
            return (frac, fully_backed, len(path))

        connecting_paths.sort(key=_path_rank, reverse=True)

        # 8. Zero-LLM HydraDB graph connectivity / answerability verdict from walked subgraph + chunk backing
        ans_info: dict[str, Any]
        if not run_answerability:
            ans_info = {"verdict": "skipped"}
        else:
            backed_anchors = [aid for aid in specific_anchors[:6] if self._evidence_by_target.get(aid)]
            missing_anchors = [aid for aid in specific_anchors[:6] if not self._evidence_by_target.get(aid)]
            connected = bool(connecting_paths) or (len(backed_anchors) >= 1 and len(selected_edges) >= 2)
            has_chunk_evidence = bool(final_chunks)
            if not has_chunk_evidence:
                verdict = "unanswerable"
            elif selected_edges and not missing_anchors and (connected or len(specific_anchors) <= 1):
                verdict = "answerable"
            elif selected_edges or backed_anchors:
                verdict = "partial"
            else:
                verdict = "unanswerable"
            ans_info = {
                "verdict": verdict,
                "missing": missing_anchors,
                "connected": connected,
            }

        seed_dicts = []
        for rank_s, sid in enumerate(seed_ids[:10], start=1):
            ent = self._entities_by_id.get(sid)
            seed_dicts.append(
                {
                    "id": sid,
                    "name": ent.name if ent else sid,
                    "type": ent.type if ent else "Unknown",
                    "score": round(1.0 / (1.0 + 0.12 * (rank_s - 1)), 4),
                }
            )

        return GraphRetrievalOutput(
            chunks=final_chunks,
            chunk_scores=final_scores,
            context=context,
            graph_edges=selected_edges[:24],
            connecting_paths=connecting_paths[:6],
            superseded_edges=superseded_edges[:12],
            seed_entities=seed_dicts,
            answerability=ans_info,
            retrieval_s=time.perf_counter() - t0,
            graph_mode=graph_mode,
            supplied_graph_edges=supplied_graph_edges,
            graph_errors=graph_errors,
            degraded=bool(graph_errors),
        )
