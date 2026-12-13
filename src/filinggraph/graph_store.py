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
from .vector_rag import encode_corpus_cached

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
        if output is EntitiesOut:
            raw = self._sanitize_entities(raw)
        elif output is RelationsOut:
            raw = self._sanitize_relations(raw)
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
        "failed": failed,
        "written_entities_sum": total_entities,
        "written_relations_sum": total_relations,
        "warnings": warnings_count,
        "graph_counts": counts,
        "llm_calls": sg_llm.calls,
        "prompt_tokens": sg_llm.prompt_tokens,
        "completion_tokens": sg_llm.completion_tokens,
        "cost_usd": sg_llm.cost_usd,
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


class FilingGraphRetriever:
    """Graph-first multi-hop & temporal retriever backed live by SelfGraph + HydraDBStore."""

    def __init__(
        self,
        graph: SelfGraph,
        chunks: list[FilingChunk],
        embedder: LocalSentenceEmbedder,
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
        if self._catalog_loaded and not force:
            return
        self._entities_by_id.clear()
        self._alias_index.clear()
        self._evidence_by_target.clear()
        self._entities_by_chunk.clear()
        self._source_by_sv.clear()
        self._entity_chunk_df.clear()

        cur = None
        while True:
            page = await self.graph.entities.list(limit=500, cursor=cur)
            for ent in page.items:
                self._entities_by_id[ent.id] = ent
                names = [ent.name] + list(ent.aliases or [])
                for raw_name in names:
                    norm = raw_name.strip().lower()
                    if len(norm) >= 2:
                        self._alias_index.append((norm, ent.id, len(norm.split())))
            if not page.next_cursor:
                break
            cur = page.next_cursor
        # Prefer longer/more specific names first
        self._alias_index.sort(key=lambda x: (-x[2], -len(x[0])))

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
                    lst = self._evidence_by_target.setdefault(tid, [])
                    if sid not in lst:
                        lst.append(sid)
                sv = ev.get("source_version")
                if isinstance(sv, str) and sv and sv not in self._source_by_sv:
                    self._source_by_sv[sv] = sid
            if len(ev_nodes) < 1000:
                break
            last_id = ev_nodes[-1].get("id")
            if not isinstance(last_id, str) or last_id == ev_id_gt:
                break
            ev_id_gt = last_id

        for tid, uids in self._evidence_by_target.items():
            if not tid.startswith("relation:"):
                self._entity_chunk_df[tid] = len(uids)
                for uid in uids:
                    self._entities_by_chunk.setdefault(uid, []).append(tid)

        # Precompute (or load disk-cached) normalized MiniLM embeddings over short entity names for fast semantic seeding
        self._entity_ids_order = list(self._entities_by_id.keys())
        if self._entity_ids_order:
            ent_texts = [
                f"{self._entities_by_id[eid].name} ({self._entities_by_id[eid].type})"
                for eid in self._entity_ids_order
            ]
            cache_key = hashlib.sha256(
                (self.embedder.model + "\n" + str(len(self._entity_ids_order)) + "\n" + "\n".join(self._entity_ids_order)).encode("utf-8")
            ).hexdigest()[:16]
            ent_cache = DATA_DIR / f"entity_emb_{cache_key}.npy"
            if ent_cache.is_file():
                arr = np.load(ent_cache)
                if arr.shape[0] == len(self._entity_ids_order):
                    self._entity_embeddings = np.asarray(arr, dtype=np.float32)
                else:
                    self._entity_embeddings = None
            else:
                self._entity_embeddings = None
            if self._entity_embeddings is None:
                e_vecs = await asyncio.to_thread(
                    self.embedder.encoder.encode,
                    ent_texts,
                    batch_size=128,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                self._entity_embeddings = np.asarray(e_vecs, dtype=np.float32)
                ent_cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(ent_cache, self._entity_embeddings)
        else:
            self._entity_embeddings = None

        self._catalog_loaded = True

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
        )

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 6,
        max_context_chars: int = 18_000,
        as_of: str | None = None,
        run_answerability: bool = True,
    ) -> GraphRetrievalOutput:
        t0 = time.perf_counter()
        await self.load_catalog()

        q_vec = self.embedder.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]

        # 1. Multi-anchor entity resolution against the HydraDB entity catalog (exact aliases + cached MiniLM entity similarity)
        exact_anchors = self._match_anchor_entities(query, max_anchors=10)
        sem_anchors = self._semantic_anchor_entities(q_vec, top_n=8, min_sim=0.45)
        matched_anchors: list[str] = list(exact_anchors)
        for aid in sem_anchors:
            if aid not in matched_anchors:
                matched_anchors.append(aid)

        mentioned_tickers = self._detect_mentioned_tickers(query)
        mentioned_ticker_set = set(mentioned_tickers)
        for tkr in mentioned_tickers:
            cid = f"company:{tkr.lower()}"
            if cid in self._entities_by_id and cid not in matched_anchors:
                matched_anchors.append(cid)

        def _is_co_hub(eid: str) -> bool:
            return eid.startswith("company:") and eid.split(":", 1)[1].upper() in TICKER_TO_COMPANY

        specific_anchors = [aid for aid in matched_anchors if not _is_co_hub(aid)]
        hub_anchors = [aid for aid in matched_anchors if _is_co_hub(aid)]
        seed_ids: list[str] = list(matched_anchors[:12])

        # 2. Live HydraDB graph neighborhood traversal via SelfGraph (prioritize specific non-hub anchors: <0.1s each!)
        relations_by_key: dict[tuple[str, int], Any] = {}
        walked_neighbor_ids: set[str] = set()

        async def _safe_neighbors(aid: str, lim: int):
            try:
                return aid, await self.graph.neighbors(
                    aid,
                    depth=1,
                    direction="both",
                    limit=lim,
                    as_of=as_of,
                )
            except Exception:
                return aid, None

        nb_targets: list[tuple[str, int]] = [(aid, 50) for aid in specific_anchors[:8]] + [(hid, 25) for hid in hub_anchors[:2]]
        nb_results = await asyncio.gather(*[_safe_neighbors(aid, lim) for aid, lim in nb_targets])
        for aid, nb in nb_results:
            if nb is None:
                continue
            for nitem in nb.neighbors:
                self._entities_by_id[nitem.entity.id] = nitem.entity
                walked_neighbor_ids.add(nitem.entity.id)
            for rel in nb.relations:
                relations_by_key[(rel.id, getattr(rel, "revision", 1))] = rel

        # Parallelized temporal-version lookup for max_count=1 / temporal relations
        superseded_edges: list[GraphPathEdge] = []
        mentioned_years = self._detect_mentioned_years(query)
        if as_of is None:
            temporal_rids: list[str] = []
            seen_rids: set[str] = set()
            for (rid, _), rel in relations_by_key.items():
                if rid in seen_rids:
                    continue
                if rel.type in ("MATURES_ON", "HAS_CAPACITY", "RENAMED_TO", "HAS_REDEMPTION_TERM", "MODIFIES"):
                    seen_rids.add(rid)
                    temporal_rids.append(rid)
                    if len(temporal_rids) >= 12:
                        break

            async def _safe_versions(rid: str):
                try:
                    return await self.graph.relations.versions(rid)
                except Exception:
                    return []

            if temporal_rids:
                ver_lists = await asyncio.gather(*[_safe_versions(rid) for rid in temporal_rids])
                for vers in ver_lists:
                    if len(vers) > 1:
                        for v in vers:
                            relations_by_key[(v.id, getattr(v, "revision", 1))] = v
                            if not getattr(v, "is_current", True):
                                superseded_edges.append(self._rel_to_edge(v))

        # Parallelized shortest-path bridging in HydraDB between top specific anchors + mentioned company hubs (<=6 pairs)
        connecting_paths: list[list[GraphPathEdge]] = []
        path_chunk_bonus: dict[str, float] = {}
        path_endpoints = (specific_anchors[:3] + hub_anchors[:2])[:4]
        anchor_pairs = [
            (path_endpoints[i], path_endpoints[j])
            for i in range(len(path_endpoints))
            for j in range(i + 1, len(path_endpoints))
        ]

        async def _safe_path(a: str, b: str):
            # Cap depth=2 when either endpoint is a high-degree company hub to avoid O(d^3) hub blowup
            d_max = 2 if (_is_co_hub(a) or _is_co_hub(b)) else 3
            if _is_co_hub(a) and _is_co_hub(b):
                return None
            try:
                return await self.graph.find_path(a, b, max_depth=d_max, direction="both", as_of=as_of)
            except Exception:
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
                            path_chunk_bonus[uid] = path_chunk_bonus.get(uid, 0.0) + 0.35
                    connecting_paths.append(path_edges)

        # 3. Graph-inferred company affinity when query omits the company name (e.g. "2021 Multicurrency Credit Facility")
        inferred_ticker_set: set[str] = set()
        if not mentioned_ticker_set and specific_anchors:
            co_votes: dict[str, float] = {}
            for aid in specific_anchors[:5]:
                ev_uids = self._evidence_by_target.get(aid, [])
                if not ev_uids or len(ev_uids) > 25:
                    continue
                w = 1.0 / math.log(2.0 + len(ev_uids))
                for u in ev_uids:
                    tkr = self.chunk_by_uid[u].ticker
                    co_votes[tkr] = co_votes.get(tkr, 0.0) + w
            if co_votes:
                tot_v = sum(co_votes.values())
                top_tkr, top_v = max(co_votes.items(), key=lambda kv: kv[1])
                if tot_v > 0 and top_v / tot_v >= 0.78:
                    inferred_ticker_set.add(top_tkr)

        active_ticker_set = mentioned_ticker_set or inferred_ticker_set

        # Compute Graph-Evidence + Semantic + BM25 score per SEC 10-K chunk
        q_tok_list = _tokenize(query)
        q_tokens = set(q_tok_list)
        bm25_norm = self._bm25_scores(q_tok_list)
        dense_sims = self.chunk_embeddings @ np.asarray(q_vec, dtype=np.float32)

        # For multi-company questions, also compute per-company focused BM25 + clause dense similarity
        co_focused_bm25: dict[str, dict[str, float]] = {}
        co_focused_dense: dict[str, np.ndarray] = {}
        if len(mentioned_tickers) >= 2:
            co_name_tokens: dict[str, set[str]] = {}
            for tkr in mentioned_tickers:
                co_name_tokens[tkr] = set(_tokenize(f"{tkr} {TICKER_TO_COMPANY.get(tkr, '')}"))
            clauses = [cl.strip() for cl in re.split(r"\b(?:and|while|whereas|versus|vs\.?|compared to|compared with)\b|[,;?]", query, flags=re.I) if cl.strip()]
            co_queries: list[tuple[str, str]] = []
            for tkr in mentioned_tickers:
                other_toks: set[str] = set()
                for ot in mentioned_tickers:
                    if ot != tkr:
                        other_toks |= co_name_tokens[ot]
                other_toks -= co_name_tokens[tkr]
                filtered_q = [t for t in q_tok_list if t not in other_toks]
                co_focused_bm25[tkr] = self._bm25_scores(filtered_q)
                # Keep shared clauses (no other company) + clauses mentioning this company
                kept_clauses = [
                    cl for cl in clauses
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

        filing_years_mentioned = [y for y in mentioned_years if y in (2022, 2023, 2024)]

        # Restrict eligible chunks if as_of is explicitly set (e.g. UI fiscal-year slider)
        as_of_year: int | None = None
        if as_of:
            m_yr = _YEAR_RE.search(as_of)
            if m_yr:
                as_of_year = int(m_yr.group(1))

        # Score graph-evidence support per chunk from walked HydraDB relations, entities, paths, and bridges
        graph_chunk_score: dict[str, float] = {}
        chunk_matched_anchors: dict[str, set[str]] = {}
        chunk_edges: dict[str, list[GraphPathEdge]] = {}

        all_edges: list[GraphPathEdge] = []
        for rel in relations_by_key.values():
            ge = self._rel_to_edge(rel)
            all_edges.append(ge)
            edge_text = f"{ge.from_name} {ge.relation_type} {ge.to_name} {json.dumps(ge.properties)}"
            e_tokens = set(_tokenize(edge_text))
            overlap = len(q_tokens & e_tokens) / max(len(q_tokens), 1)
            anchor_hit = (1 if ge.from_id in specific_anchors else 0) + (1 if ge.to_id in specific_anchors else 0)
            rel_weight = 0.12 + 0.55 * overlap + 0.16 * anchor_hit
            for uid in ge.source_uids:
                co_mult = 0.25 if (active_ticker_set and self.chunk_by_uid[uid].ticker not in active_ticker_set) else 1.0
                w = rel_weight * co_mult
                graph_chunk_score[uid] = max(graph_chunk_score.get(uid, 0.0), w) + 0.03 * co_mult
                chunk_edges.setdefault(uid, []).append(ge)
                if ge.from_id in specific_anchors:
                    chunk_matched_anchors.setdefault(uid, set()).add(ge.from_id)
                if ge.to_id in specific_anchors:
                    chunk_matched_anchors.setdefault(uid, set()).add(ge.to_id)

        # Entity-level HydraDB subgraph provenance (anchors + 1-hop HydraDB neighbors) + Shared-Entity Bridges!
        walked_entity_ids: list[str] = []
        seen_w: set[str] = set()
        for aid in specific_anchors:
            if aid not in seen_w:
                seen_w.add(aid)
                walked_entity_ids.append(aid)
        for nid in walked_neighbor_ids:
            if nid not in seen_w and not _is_co_hub(nid):
                seen_w.add(nid)
                walked_entity_ids.append(nid)

        bridge_bonus: dict[str, float] = {}
        for eid in walked_entity_ids:
            ent = self._entities_by_id.get(eid)
            if ent is None or _is_co_hub(eid):
                continue
            ev_uids = self._evidence_by_target.get(eid, [])
            if not ev_uids or len(ev_uids) > 45:
                continue
            ent_text = " ".join([ent.name] + list(ent.aliases or []))
            ent_toks = set(_tokenize(ent_text))
            ent_ov = len(q_tokens & ent_toks) / max(len(ent_toks), 1) if ent_toks else 0.0
            idf_w = 1.0 / math.log(2.0 + len(ev_uids))
            is_direct_anchor = eid in specific_anchors
            ent_w = ((0.22 if is_direct_anchor else 0.08) + 0.55 * ent_ov) * idf_w
            for uid in ev_uids:
                co_mult = 0.25 if (active_ticker_set and self.chunk_by_uid[uid].ticker not in active_ticker_set) else 1.0
                graph_chunk_score[uid] = graph_chunk_score.get(uid, 0.0) + ent_w * co_mult
                if is_direct_anchor:
                    chunk_matched_anchors.setdefault(uid, set()).add(eid)

            # Shared-Entity Cross-Company Bridge
            if len(mentioned_tickers) >= 2 and (ent_ov > 0.0 or is_direct_anchor):
                matching_cos = {self.chunk_by_uid[u].ticker for u in ev_uids if self.chunk_by_uid[u].ticker in mentioned_ticker_set}
                if len(matching_cos) >= 2:
                    b_val = (0.30 + 0.25 * ent_ov) * idf_w
                    for uid in ev_uids:
                        if self.chunk_by_uid[uid].ticker in mentioned_ticker_set:
                            bridge_bonus[uid] = max(bridge_bonus.get(uid, 0.0), b_val)

            # Shared-Entity Cross-Year Bridge
            if len(filing_years_mentioned) >= 2 and (ent_ov > 0.0 or is_direct_anchor):
                yr_set = set(filing_years_mentioned)
                matching_yrs = {
                    self.chunk_by_uid[u].fiscal_year
                    for u in ev_uids
                    if self.chunk_by_uid[u].fiscal_year in yr_set
                    and (not active_ticker_set or self.chunk_by_uid[u].ticker in active_ticker_set)
                }
                if len(matching_yrs) >= 2:
                    b_val = (0.32 + 0.25 * ent_ov) * idf_w
                    for uid in ev_uids:
                        c = self.chunk_by_uid[uid]
                        if c.fiscal_year in yr_set and (not active_ticker_set or c.ticker in active_ticker_set):
                            bridge_bonus[uid] = max(bridge_bonus.get(uid, 0.0), b_val)

        # First-pass base score per chunk
        base_score: dict[str, float] = {}
        for uid, chunk in self.chunk_by_uid.items():
            if as_of_year is not None and chunk.fiscal_year > as_of_year:
                continue
            idx = self.uid_to_idx[uid]
            d_sim = float(dense_sims[idx])
            if chunk.ticker in co_focused_dense:
                d_sim = 0.45 * d_sim + 0.55 * float(co_focused_dense[chunk.ticker][idx])
            bm25_s = float(co_focused_bm25[chunk.ticker].get(uid, 0.0)) if chunk.ticker in co_focused_bm25 else float(bm25_norm.get(uid, 0.0))
            g_score = (
                min(graph_chunk_score.get(uid, 0.0), 1.15)
                + min(path_chunk_bonus.get(uid, 0.0), 0.70)
                + min(bridge_bonus.get(uid, 0.0), 0.55)
            )
            co_bonus = 0.0
            if mentioned_ticker_set:
                co_bonus = 0.16 if chunk.ticker in mentioned_ticker_set else -0.22
            elif inferred_ticker_set:
                co_bonus = 0.12 if chunk.ticker in inferred_ticker_set else -0.06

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
                if chunk.fiscal_year in filing_years_mentioned:
                    fy_bonus = 0.16
                else:
                    fy_bonus = -0.06
            elif mentioned_years:
                if any((y + 1) == chunk.fiscal_year for y in mentioned_years if y < 2022):
                    fy_bonus = 0.08

            base_score[uid] = 0.36 * g_score + 0.30 * d_sim + 0.34 * bm25_s + co_bonus + fy_bonus

        # 3b. 2-Hop HydraDB Entity-Bridge Expansion from top seed chunks (Chunk_A <-[Evidence]- Rare Entity -[Evidence]-> Chunk_B)
        # Connects cross-year twin disclosures (FY23 <-> FY24), cross-company shared concepts, and intra-doc footnotes!
        hop2_bonus: dict[str, float] = {}
        seed_chunks: list[str] = []
        if len(mentioned_tickers) >= 2:
            for tkr in mentioned_tickers:
                co_top = sorted(
                    ((u, s) for u, s in base_score.items() if self.chunk_by_uid[u].ticker == tkr),
                    key=lambda kv: -kv[1],
                )[:2]
                seed_chunks.extend(u for u, _ in co_top)
        elif len(filing_years_mentioned) >= 2:
            for yr in filing_years_mentioned:
                yr_top = sorted(
                    (
                        (u, s)
                        for u, s in base_score.items()
                        if self.chunk_by_uid[u].fiscal_year == yr
                        and (not active_ticker_set or self.chunk_by_uid[u].ticker in active_ticker_set)
                    ),
                    key=lambda kv: -kv[1],
                )[:2]
                seed_chunks.extend(u for u, _ in yr_top)
        else:
            top_u = sorted(base_score.items(), key=lambda kv: -kv[1])[:2]
            seed_chunks.extend(u for u, _ in top_u)

        for s_uid in seed_chunks:
            s_chunk = self.chunk_by_uid[s_uid]
            for eid in self._entities_by_chunk.get(s_uid, []):
                if _is_co_hub(eid):
                    continue
                ev_uids = self._evidence_by_target.get(eid, [])
                if len(ev_uids) < 2 or len(ev_uids) > 18:
                    continue
                idf_w = 1.0 / math.log(2.0 + len(ev_uids))
                for t_uid in ev_uids:
                    if t_uid == s_uid or t_uid not in base_score:
                        continue
                    t_chunk = self.chunk_by_uid[t_uid]
                    # Cross-year twin (same company, different mentioned fiscal year)
                    if (
                        len(filing_years_mentioned) >= 2
                        and t_chunk.ticker == s_chunk.ticker
                        and t_chunk.fiscal_year != s_chunk.fiscal_year
                        and t_chunk.fiscal_year in filing_years_mentioned
                    ):
                        hop2_bonus[t_uid] = hop2_bonus.get(t_uid, 0.0) + 0.14 * idf_w
                    # Cross-company peer bridge (different mentioned company sharing rare concept)
                    elif (
                        len(mentioned_tickers) >= 2
                        and t_chunk.ticker != s_chunk.ticker
                        and t_chunk.ticker in mentioned_ticker_set
                    ):
                        hop2_bonus[t_uid] = hop2_bonus.get(t_uid, 0.0) + 0.12 * idf_w
                    # Intra-doc footnote bridge (same filing, different page sharing rare entity df<=10)
                    elif (
                        len(ev_uids) <= 10
                        and t_chunk.ticker == s_chunk.ticker
                        and t_chunk.fiscal_year == s_chunk.fiscal_year
                        and t_chunk.page_id != s_chunk.page_id
                    ):
                        hop2_bonus[t_uid] = hop2_bonus.get(t_uid, 0.0) + 0.11 * idf_w

        combined: dict[str, float] = {
            uid: s + min(hop2_bonus.get(uid, 0.0), 0.28)
            for uid, s in base_score.items()
        }

        # 4. Multi-Anchor & Multi-Company & Multi-Year Balanced Selection (STRICTLY capped at top_k!)
        selected_uids: list[str] = []

        def _pick_best(predicate) -> str | None:
            best_uid = None
            best_val = -1e9
            for uid, val in combined.items():
                if uid in selected_uids:
                    continue
                if predicate(self.chunk_by_uid[uid], uid):
                    if val > best_val:
                        best_val = val
                        best_uid = uid
            if best_uid is not None:
                selected_uids.append(best_uid)
            return best_uid

        # 4a. Cross-company: guarantee balanced evidence for EACH mentioned company (graph score already baked into combined)
        if len(mentioned_tickers) >= 2:
            per_co = max(1, min(3, top_k // len(mentioned_tickers)))
            for _ in range(per_co):
                for tkr in mentioned_tickers:
                    if len(selected_uids) >= top_k:
                        break
                    _pick_best(lambda c, u, t=tkr: c.ticker == t)

        # 4b. Cross-year: guarantee balanced evidence across EACH mentioned filing year
        if len(filing_years_mentioned) >= 2 and len(selected_uids) < top_k:
            per_yr = max(1, min(3, (top_k - len(selected_uids)) // len(filing_years_mentioned)))
            for _ in range(per_yr):
                for yr in filing_years_mentioned:
                    if len(selected_uids) >= top_k:
                        break
                    if active_ticker_set:
                        _pick_best(lambda c, u, y=yr: c.fiscal_year == y and c.ticker in active_ticker_set)
                    else:
                        _pick_best(lambda c, u, y=yr: c.fiscal_year == y)

        # 4c. Ensure top specific non-company anchors reached in HydraDB get at least one evidence chunk
        for aid in specific_anchors[:4]:
            if len(selected_uids) >= top_k:
                break
            _pick_best(lambda c, u, a=aid: a in chunk_matched_anchors.get(u, set()))

        # 4d. Fill remaining slots up to top_k by highest combined graph+semantic score
        for uid, _ in sorted(combined.items(), key=lambda kv: -kv[1]):
            if len(selected_uids) >= top_k:
                break
            if uid not in selected_uids:
                selected_uids.append(uid)

        picked_chunks = [self.chunk_by_uid[u] for u in selected_uids]
        picked_scores = [combined[u] for u in selected_uids]

        # 5. Build compact HydraDB Graph Evidence Path header + numbered source passages within EXACT same max_context_chars!
        selected_edges: list[GraphPathEdge] = []
        seen_edge_sig: set[tuple[str, str, str, str | None]] = set()
        # Connecting path edges first, then edges backing our selected chunks
        for p in connecting_paths:
            for e in p:
                sig = (e.from_id, e.relation_type, e.to_id, e.event_time)
                if sig not in seen_edge_sig:
                    seen_edge_sig.add(sig)
                    selected_edges.append(e)
        for uid in selected_uids:
            for e in chunk_edges.get(uid, []):
                sig = (e.from_id, e.relation_type, e.to_id, e.event_time)
                if sig not in seen_edge_sig:
                    seen_edge_sig.add(sig)
                    selected_edges.append(e)

        graph_lines: list[str] = []
        for idx_g, e in enumerate(selected_edges[:12], start=1):
            status = "CURRENT" if e.is_current else f"SUPERSEDED {e.invalidated_at or ''}".strip()
            yr_tag = e.event_time[:4] if e.event_time else "n/a"
            prop_s = ""
            if e.properties:
                trimmed = {k: str(v)[:60] for k, v in list(e.properties.items())[:4]}
                prop_s = " " + json.dumps(trimmed, ensure_ascii=False)
            graph_lines.append(f"[G{idx_g}] ({yr_tag}, {status}) {e.from_name} -[{e.relation_type}]-> {e.to_name}{prop_s}")

        parts: list[str] = []
        used = 0
        if graph_lines:
            header_block = "HYDRADB GRAPH EVIDENCE PATHS:\n" + "\n".join(graph_lines)
            parts.append(header_block)
            used += len(header_block) + 2

        final_chunks: list[FilingChunk] = []
        final_scores: list[float] = []
        for rank, (chunk, score) in enumerate(zip(picked_chunks, picked_scores), start=1):
            block = f"[{rank}] {chunk.formatted_text()}"
            if used + len(block) > max_context_chars and final_chunks:
                remaining = max_context_chars - used
                if remaining > 400:
                    parts.append(block[:remaining] + "\n...[truncated]")
                    final_chunks.append(chunk)
                    final_scores.append(score)
                break
            parts.append(block)
            final_chunks.append(chunk)
            final_scores.append(score)
            used += len(block) + 2

        # 6. Zero-LLM HydraDB graph connectivity / answerability verdict from walked subgraph
        ans_info: dict[str, Any]
        if not run_answerability:
            ans_info = {"verdict": "skipped"}
        else:
            backed_anchors = [aid for aid in specific_anchors[:6] if self._evidence_by_target.get(aid)]
            missing_anchors = [aid for aid in specific_anchors[:6] if not self._evidence_by_target.get(aid)]
            connected = bool(connecting_paths) or (len(backed_anchors) >= 1 and len(selected_edges) >= 2)
            if selected_edges and not missing_anchors and (connected or len(specific_anchors) <= 1):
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
            context="\n\n".join(parts),
            graph_edges=selected_edges[:24],
            connecting_paths=connecting_paths[:6],
            superseded_edges=superseded_edges[:12],
            seed_entities=seed_dicts,
            answerability=ans_info,
            retrieval_s=time.perf_counter() - t0,
        )
