from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import DATA_DIR

DEFAULT_SECTOR = "Real Estate"
PARQUET_PATH = DATA_DIR / "finmultihopqa_test.parquet"
CORPUS_PATH = DATA_DIR / "corpus.jsonl"
QUESTIONS_PATH = DATA_DIR / "questions.jsonl"

# Canonical SEC company names for tickers appearing in GICS Real Estate filings (public SEC EDGAR metadata)
TICKER_TO_COMPANY: dict[str, str] = {
    "AMT": "American Tower Corporation",
    "SPG": "Simon Property Group, Inc.",
    "CAT": "Caterpillar Inc.",
    "EXC": "Exelon Corporation",
    "GILD": "Gilead Sciences, Inc.",
    "HON": "Honeywell International Inc.",
    "MET": "MetLife, Inc.",
    "NFLX": "Netflix, Inc.",
    "TXN": "Texas Instruments Incorporated",
}

_FILENAME_RE = re.compile(r"^([A-Z0-9._-]+)_10k_(\d{4})\.pdf$", re.IGNORECASE)
_MULTI_TAB_SPACE = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class FilingChunk:
    chunk_uid: str
    source_file: str
    ticker: str
    company_name: str
    fiscal_year: int
    page_id: str
    chunk_id: str
    text: str

    def formatted_text(self) -> str:
        """Identical header + text fed to BOTH Vector RAG and SelfGraph."""
        return (
            f"[Filing: {self.source_file} | Company: {self.company_name} ({self.ticker}) "
            f"| Fiscal Year: {self.fiscal_year} | {self.page_id} | {self.chunk_id}]\n"
            f"{self.text}"
        )


@dataclass(frozen=True)
class BenchmarkQuestion:
    id: str
    question: str
    answer: str
    question_type: str
    hop_count: int
    topology: str
    sector: str
    difficulty: str
    gold_chunk_uids: list[str]


def parse_filing_filename(source_file: str) -> tuple[str, int]:
    m = _FILENAME_RE.match(source_file.strip())
    if not m:
        raise ValueError(f"Unrecognized 10-K filename: {source_file!r}")
    return m.group(1).upper(), int(m.group(2))


def make_chunk_uid(source_file: str, page_id: str, chunk_id: str) -> str:
    return f"{source_file}::{page_id}::{chunk_id}"


def normalize_chunk_text(raw: str) -> str:
    """Identical deterministic whitespace cleanup applied to BOTH arms (no semantic editing)."""
    lines = [_MULTI_TAB_SPACE.sub(" ", ln).strip() for ln in raw.replace("\r\n", "\n").splitlines()]
    return "\n".join(lines).strip()


def build_sector_dataset(
    sector: str = DEFAULT_SECTOR,
    parquet_path: Path = PARQUET_PATH,
    corpus_out: Path = CORPUS_PATH,
    questions_out: Path = QUESTIONS_PATH,
) -> tuple[list[FilingChunk], list[BenchmarkQuestion]]:
    """Extract raw SEC 10-K chunks and official test questions with ZERO gold graph leakage.

    Note: FinMultiHopQA's `nodes`, `hops.relationship`, `pattern`, and `reasoning_steps`
    are deliberately discarded here. Only raw chunk text + filename metadata enter the corpus.
    `gold_chunk_uids` is stored only in questions.jsonl for post-hoc retrieval recall scoring.
    """
    df = pd.read_parquet(parquet_path)
    sub = df[df["sector"] == sector].copy()
    if sub.empty:
        raise ValueError(f"No rows for sector {sector!r}")

    chunks_by_uid: dict[str, FilingChunk] = {}
    questions: list[BenchmarkQuestion] = []

    for _, row in sub.iterrows():
        gold_uids: list[str] = []
        seen_uids: set[str] = set()
        for hop in row["hops"]:
            source_file = str(hop["source_file"])
            page_id = str(hop["page_id"])
            chunk_id = str(hop["chunk_id"])
            uid = make_chunk_uid(source_file, page_id, chunk_id)
            if uid not in seen_uids:
                gold_uids.append(uid)
                seen_uids.add(uid)
            if uid not in chunks_by_uid:
                ticker, fy = parse_filing_filename(source_file)
                chunks_by_uid[uid] = FilingChunk(
                    chunk_uid=uid,
                    source_file=source_file,
                    ticker=ticker,
                    company_name=TICKER_TO_COMPANY.get(ticker, ticker),
                    fiscal_year=fy,
                    page_id=page_id,
                    chunk_id=chunk_id,
                    text=normalize_chunk_text(str(hop["chunk_text"])),
                )

        questions.append(
            BenchmarkQuestion(
                id=str(row["id"]),
                question=str(row["question"]).strip(),
                answer=str(row["answer"]).strip(),
                question_type=str(row["question_type"]),
                hop_count=int(row["hop_count"]),
                topology=str(row["topology"]),
                sector=str(row["sector"]),
                difficulty=str(row["difficulty"]),
                gold_chunk_uids=gold_uids,
            )
        )

    # Sort chunks chronologically by fiscal_year, then ticker, then page/chunk for deterministic supersede order
    def _chunk_sort_key(c: FilingChunk) -> tuple[int, str, int, str]:
        page_num = int(re.sub(r"\D+", "", c.page_id) or "0")
        return (c.fiscal_year, c.ticker, page_num, c.chunk_id)

    chunks = sorted(chunks_by_uid.values(), key=_chunk_sort_key)
    questions.sort(key=lambda q: q.id)

    corpus_out.parent.mkdir(parents=True, exist_ok=True)
    with corpus_out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

    with questions_out.open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")

    return chunks, questions


def load_corpus(path: Path = CORPUS_PATH) -> list[FilingChunk]:
    if not path.is_file():
        chunks, _ = build_sector_dataset()
        return chunks
    out: list[FilingChunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(FilingChunk(**json.loads(line)))
    return out


def load_questions(path: Path = QUESTIONS_PATH) -> list[BenchmarkQuestion]:
    if not path.is_file():
        _, qs = build_sector_dataset()
        return qs
    out: list[BenchmarkQuestion] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(BenchmarkQuestion(**json.loads(line)))
    return out


def select_stratified_questions(
    questions: Iterable[BenchmarkQuestion],
    n_per_topology: int = 20,
    seed: int = 42,
) -> list[BenchmarkQuestion]:
    """Deterministic stratified sample across topology x hop_count x question_type."""
    import random

    rng = random.Random(seed)
    by_topo: dict[str, list[BenchmarkQuestion]] = {}
    for q in questions:
        by_topo.setdefault(q.topology, []).append(q)

    selected: list[BenchmarkQuestion] = []
    for topo in sorted(by_topo):
        # Sub-stratify across (hop_count, question_type) cells
        cells: dict[tuple[int, str], list[BenchmarkQuestion]] = {}
        for q in by_topo[topo]:
            cells.setdefault((q.hop_count, q.question_type), []).append(q)
        for key in sorted(cells):
            rng.shuffle(cells[key])

        picked: list[BenchmarkQuestion] = []
        cell_keys = sorted(cells.keys())
        idx = 0
        while len(picked) < n_per_topology and any(cells[k] for k in cell_keys):
            k = cell_keys[idx % len(cell_keys)]
            if cells[k]:
                picked.append(cells[k].pop())
            idx += 1
        selected.extend(picked)

    selected.sort(key=lambda q: (q.topology, q.hop_count, q.id))
    return selected


def validate_dataset_files(
    corpus_path: Path = CORPUS_PATH,
    questions_path: Path = QUESTIONS_PATH,
) -> tuple[list[FilingChunk], list[BenchmarkQuestion]]:
    """Validate committed JSONL dataset files without requiring the untracked raw parquet."""
    if not corpus_path.is_file() or not questions_path.is_file():
        raise FileNotFoundError(
            f"Missing dataset files ({corpus_path}, {questions_path}). "
            "Run `make dataset-download` to fetch domyn/FinMultiHopQA and rebuild them."
        )
    chunks = load_corpus(corpus_path)
    questions = load_questions(questions_path)
    if not chunks or not questions:
        raise ValueError(f"Empty dataset files: corpus={len(chunks)}, questions={len(questions)}")
    uid_set = {c.chunk_uid for c in chunks}
    if len(uid_set) != len(chunks):
        raise ValueError("Duplicate chunk_uid entries found in corpus.jsonl")
    missing_refs = [
        uid
        for q in questions
        for uid in q.gold_chunk_uids
        if uid not in uid_set
    ]
    if missing_refs:
        raise ValueError(f"questions.jsonl references {len(missing_refs)} unknown chunk_uids (e.g. {missing_refs[0]!r})")
    return chunks, questions


def download_finmultihopqa_parquet(out_path: Path = PARQUET_PATH) -> Path:
    """Download the official domyn/FinMultiHopQA test split parquet from HuggingFace."""
    from datasets import load_dataset

    ds = load_dataset("domyn/FinMultiHopQA", split="test")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(str(out_path))
    return out_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate or rebuild FilingGraph SEC 10-K dataset")
    parser.add_argument("--download", action="store_true", help="Download official domyn/FinMultiHopQA test parquet from HuggingFace")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild corpus.jsonl and questions.jsonl from local parquet")
    args = parser.parse_args()

    if args.download:
        path = download_finmultihopqa_parquet()
        print(f"Downloaded official FinMultiHopQA test split to {path}")
    if args.rebuild or args.download:
        chunks, qs = build_sector_dataset()
        print(f"Rebuilt zero-leakage dataset: {len(chunks)} unique SEC 10-K chunks, {len(qs)} official test questions.")
    else:
        chunks, qs = validate_dataset_files()
        print(f"Validated dataset JSONL: {len(chunks)} unique SEC 10-K chunks, {len(qs)} official test questions.")
