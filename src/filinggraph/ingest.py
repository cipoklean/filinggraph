"""CLI: ingest SEC 10-K chunks from data/corpus.jsonl into HydraDB via SelfGraph."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .config import ROOT_DIR, load_settings
from .corpus import load_corpus
from .graph_store import LocalSentenceEmbedder, ingest_corpus_into_hydradb
from .llm import build_qa_client

RESULTS_DIR = ROOT_DIR / "results"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ingest corpus chunks into HydraDB via SelfGraph")
    p.add_argument("--limit", type=int, default=0, help="max chunks to ingest (0 = all)")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--namespace", type=str, default=None, help="override HydraDB namespace")
    p.add_argument("--no-skip-existing", action="store_true", help="re-ingest chunks already present")
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="exit 0 even when some chunks failed (default: fail closed with exit 1)",
    )
    return p.parse_args()


def _exit_code(summary: dict, allow_partial: bool) -> int:
    return 1 if summary.get("failed", 0) > 0 and not allow_partial else 0


def cli() -> int:
    """Fail closed: nonzero exit when chunks failed unless --allow-partial is passed."""
    args = parse_args()

    async def _run() -> int:
        settings = load_settings()
        chunks = load_corpus()
        if args.limit > 0:
            chunks = chunks[: args.limit]

        embedder = LocalSentenceEmbedder(settings.embed_model)
        async with build_qa_client(settings) as qa_client:
            summary = await ingest_corpus_into_hydradb(
                chunks,
                settings,
                llm_client=qa_client,
                embedder=embedder,
                concurrency=args.concurrency,
                namespace=args.namespace,
                skip_existing=not args.no_skip_existing,
            )

        print(json.dumps(summary, indent=2, default=str))
        if args.limit == 0:
            RESULTS_DIR.mkdir(exist_ok=True)
            out = RESULTS_DIR / "ingest_summary.json"
            out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
            print(f"saved {out}")
        code = _exit_code(summary, args.allow_partial)
        if code:
            print(f"ERROR: {summary['failed']} chunk(s) failed; refusing partial ingest (use --allow-partial to override)")
        return code

    return asyncio.run(_run())


def main() -> None:
    raise SystemExit(cli())


if __name__ == "__main__":
    main()
