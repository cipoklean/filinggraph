from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import DATA_DIR
from .corpus import TICKER_TO_COMPANY, FilingChunk

_TOKEN_RE = re.compile(r"[A-Za-z0-9$%.]+")
_YEAR_RE = re.compile(r"\b(201\d|202\d)\b")


def _toks(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) >= 2]


@dataclass
class VectorRetrievalResult:
    chunks: list[FilingChunk]
    scores: list[float]
    context: str
    retrieval_s: float


_TRUNC_MARKER = "\n...[truncated]"


def pack_context_strict(
    chunks: list[FilingChunk],
    scores: list[float],
    max_context_chars: int,
    *,
    header: str = "",
) -> tuple[list[FilingChunk], list[float], str]:
    """Shared budget-aware context packer guaranteed never to exceed max_context_chars."""
    picked_chunks: list[FilingChunk] = []
    picked_scores: list[float] = []
    parts: list[str] = []
    used = 0
    if header:
        if len(header) > max_context_chars:
            keep_h = max(0, max_context_chars - len(_TRUNC_MARKER))
            header = header[:keep_h] + (_TRUNC_MARKER if max_context_chars >= len(_TRUNC_MARKER) else "")
        parts.append(header)
        used = len(header)

    for rank, (chunk, score) in enumerate(zip(chunks, scores), start=1):
        block = f"[{rank}] {chunk.formatted_text()}"
        sep_len = 2 if parts else 0
        if used + sep_len + len(block) > max_context_chars:
            if not picked_chunks and not parts:
                avail = max(0, max_context_chars - len(_TRUNC_MARKER))
                parts.append(block[:avail] + (_TRUNC_MARKER if max_context_chars >= len(_TRUNC_MARKER) else ""))
                picked_chunks.append(chunk)
                picked_scores.append(score)
                break
            remaining = max_context_chars - used - sep_len - len(_TRUNC_MARKER)
            if remaining >= 400:
                parts.append(block[:remaining] + _TRUNC_MARKER)
                picked_chunks.append(chunk)
                picked_scores.append(score)
            break
        parts.append(block)
        picked_chunks.append(chunk)
        picked_scores.append(score)
        used += sep_len + len(block)
    return picked_chunks, picked_scores, "\n\n".join(parts)


def complete_chunk_uids(
    chunks: list[FilingChunk],
    max_context_chars: int,
    *,
    header: str = "",
) -> set[str]:
    """UIDs of retrieved chunks whose full block fits inside the strict context budget.

    Mirrors pack_context_strict: only blocks packed without the _TRUNC_MARKER suffix count.
    """
    picked: set[str] = set()
    used = 0
    have_parts = False
    if header:
        if len(header) > max_context_chars:
            return picked
        used = len(header)
        have_parts = True
    for rank, chunk in enumerate(chunks, start=1):
        block = f"[{rank}] {chunk.formatted_text()}"
        sep_len = 2 if have_parts else 0
        if used + sep_len + len(block) > max_context_chars:
            break
        used += sep_len + len(block)
        have_parts = True
        picked.add(chunk.chunk_uid)
    return picked


def _format_packed_context(
    chunks: list[FilingChunk],
    scores: list[float],
    max_context_chars: int,
) -> tuple[list[FilingChunk], list[float], str]:
    return pack_context_strict(chunks, scores, max_context_chars)


def encode_corpus_cached(
    chunks: list[FilingChunk],
    encoder: SentenceTransformer,
    model_name: str,
) -> np.ndarray:
    """Compute (or load cached) normalized dense embeddings keyed by model name + chunk UID + text content."""
    use_cache = isinstance(encoder, SentenceTransformer) and len(chunks) >= 20
    cache_path = None
    if use_cache:
        hasher = hashlib.sha256()
        hasher.update((model_name + "\n").encode("utf-8"))
        for c in chunks:
            hasher.update(c.chunk_uid.encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update(c.formatted_text()[:2000].encode("utf-8"))
            hasher.update(b"\n")
        h = hasher.hexdigest()[:16]
        cache_path = DATA_DIR / f"embeddings_{h}.npy"
        if cache_path.is_file():
            arr = np.load(cache_path)
            if arr.shape[0] == len(chunks):
                return np.asarray(arr, dtype=np.float32)

    # MiniLM max_seq_length is 256 tokens (~1400 chars); capping input speeds CPU tokenization without altering vectors
    texts = [c.formatted_text()[:2000] for c in chunks]
    vecs = encoder.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    arr = np.asarray(vecs, dtype=np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, arr)
    return arr


class FairVectorRAGIndex:
    """Fair dense Vector RAG baseline over the exact same raw SEC 10-K chunks."""

    def __init__(
        self,
        chunks: list[FilingChunk],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        encoder: SentenceTransformer | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.model_name = model_name
        self.encoder = encoder or SentenceTransformer(model_name)
        self.embeddings = encode_corpus_cached(self.chunks, self.encoder, self.model_name)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 6,
        max_context_chars: int = 18_000,
    ) -> VectorRetrievalResult:
        t0 = time.perf_counter()
        q_vec = self.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = self.embeddings @ np.asarray(q_vec, dtype=np.float32)
        order = np.argsort(-sims)[:top_k]

        raw_chunks = [self.chunks[int(i)] for i in order]
        raw_scores = [float(sims[int(i)]) for i in order]
        picked_chunks, picked_scores, ctx = _format_packed_context(raw_chunks, raw_scores, max_context_chars)
        return VectorRetrievalResult(
            chunks=picked_chunks,
            scores=picked_scores,
            context=ctx,
            retrieval_s=time.perf_counter() - t0,
        )


class HybridBM25RAGIndex:
    """Stronger non-graph RAG ablation: Dense MiniLM + BM25 RRF + company/year metadata boost (no graph)."""

    def __init__(
        self,
        chunks: list[FilingChunk],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        encoder: SentenceTransformer | None = None,
    ) -> None:
        self.dense = FairVectorRAGIndex(chunks, model_name=model_name, encoder=encoder)
        self.chunks = self.dense.chunks
        self._doc_tfs = [Counter(_toks(c.formatted_text())) for c in self.chunks]
        self._doc_lens = [sum(tf.values()) for tf in self._doc_tfs]
        self._avgdl = sum(self._doc_lens) / max(len(self._doc_lens), 1)
        df: Counter[str] = Counter()
        for tf in self._doc_tfs:
            for term in tf:
                df[term] += 1
        n_docs = len(self.chunks)
        self._idf = {t: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0) for t, freq in df.items()}

    def _bm25_scores(self, query: str) -> np.ndarray:
        q_terms = _toks(query)
        k1, b = 1.5, 0.75
        out = np.zeros(len(self.chunks), dtype=np.float32)
        for i, tf in enumerate(self._doc_tfs):
            dl = self._doc_lens[i]
            s = 0.0
            for t in q_terms:
                f = tf.get(t, 0)
                if f:
                    idf = self._idf.get(t, 0.0)
                    s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(self._avgdl, 1.0)))
            out[i] = s
        return out

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 6,
        max_context_chars: int = 18_000,
    ) -> VectorRetrievalResult:
        t0 = time.perf_counter()
        q_vec = self.dense.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        dense_sims = self.dense.embeddings @ np.asarray(q_vec, dtype=np.float32)
        bm25 = self._bm25_scores(query)

        d_ranks = np.empty(len(self.chunks), dtype=np.int32)
        d_ranks[np.argsort(-dense_sims)] = np.arange(len(self.chunks))
        b_ranks = np.empty(len(self.chunks), dtype=np.int32)
        b_ranks[np.argsort(-bm25)] = np.arange(len(self.chunks))

        rrf = 1.0 / (60.0 + d_ranks) + 1.0 / (60.0 + b_ranks)

        # Mild metadata alignment bonus (ticker & fiscal year mentioned in query)
        q_low = query.lower()
        mentioned_tickers = [
            tkr
            for tkr, full in TICKER_TO_COMPANY.items()
            if re.search(rf"\b{re.escape(tkr.lower())}\b", q_low)
            or full.split(",")[0].replace(" Corporation", "").replace(" Inc.", "").strip().lower() in q_low
        ]
        mentioned_years = {int(y) for y in _YEAR_RE.findall(query)}
        for i, c in enumerate(self.chunks):
            if mentioned_tickers and c.ticker in mentioned_tickers:
                rrf[i] += 0.004
            if mentioned_years and c.fiscal_year in mentioned_years:
                rrf[i] += 0.003

        order = np.argsort(-rrf)[:top_k]
        raw_chunks = [self.chunks[int(i)] for i in order]
        raw_scores = [float(rrf[int(i)]) for i in order]
        picked_chunks, picked_scores, ctx = _format_packed_context(raw_chunks, raw_scores, max_context_chars)
        return VectorRetrievalResult(
            chunks=picked_chunks,
            scores=picked_scores,
            context=ctx,
            retrieval_s=time.perf_counter() - t0,
        )
