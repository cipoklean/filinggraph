"""Deterministically repair SEC 10-K credit-facility temporal provenance chains in live HydraDB.

Repairs the verified 10-K temporal chains for AMT's 2021 Multicurrency Credit Facility,
splits the collided issuer-generic `financialinstrument:2021-credit-facility` node into
issuer-qualified AMT/SPG nodes, and removes stale/bogus versions on the old unqualified
nodes while keeping non-temporal co-entity Evidence bridges intact.

Usage: .venv/bin/python scripts/repair_temporal_provenance.py
Idempotent: relation ids, evidence ids, and entity ids are deterministic upserts.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from filinggraph.config import ROOT_DIR, load_settings
from filinggraph.corpus import load_corpus
from filinggraph.graph_store import TEMPORAL_REL_TYPES, open_selfgraph
from selfgraph._serde import encode_entity_props, encode_evidence_props, encode_relation_props
from selfgraph.ids import evidence_id, relation_id
from selfgraph.models import Evidence

SUMMARY_PATH = ROOT_DIR / "results" / "ingest_summary.json"
L_ENTITY = "Entity"
L_EVIDENCE = "Evidence"

_COMPANY_EDGES = ("ISSUES_INSTRUMENT", "DEPENDS_ON", "SUBJECT_TO", "REPAYS", "HAS_CAPACITY")
_TEMPORAL_TYPES = ("MATURES_ON", "HAS_CAPACITY")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _term_id(name: str) -> str:
    return f"termvalue:{_slug(name)}"


def _ts(day: str) -> datetime:
    return datetime.fromisoformat(day).replace(tzinfo=timezone.utc)


# --- Exact verified chains: (rel_type, to_name, event_time, invalidated_at, [chunk_uids]) ---

AMT_MCF = "financialinstrument:amt-2021-multicurrency-credit-facility"
AMT_CF = "financialinstrument:amt-2021-credit-facility"
SPG_CF = "financialinstrument:spg-2021-credit-facility"
OLD_MCF = "financialinstrument:2021-multicurrency-credit-facility"
OLD_CF = "financialinstrument:2021-credit-facility"

P49 = "AMT_10k_2022.pdf::page_49::chunk_1"
P61 = "AMT_10k_2022.pdf::page_61::chunk_3"
P52 = "AMT_10k_2023.pdf::page_52::chunk_1"
P60 = "AMT_10k_2023.pdf::page_60::chunk_3"
P146 = "AMT_10k_2024.pdf::page_146::chunk_1"
P54 = "AMT_10k_2024.pdf::page_54::chunk_1"
S22_6 = "SPG_10k_2022.pdf::page_6::chunk_1"
S22_124 = "SPG_10k_2022.pdf::page_124::chunk_1"
S23_6 = "SPG_10k_2023.pdf::page_6::chunk_1"
S24_6 = "SPG_10k_2024.pdf::page_6::chunk_1"

REPAIRED_CHAINS: dict[str, list[tuple[str, str, str, str | None, list[str]]]] = {
    AMT_MCF: [
        ("MATURES_ON", "June 28, 2024", "2021-02-10", "2022-12-31", [P49]),
        ("MATURES_ON", "June 30, 2025", "2022-12-31", "2023-06-29", [P61]),
        ("MATURES_ON", "July 1, 2026", "2023-06-29", "2025-01-28", [P52, P60]),
        ("MATURES_ON", "January 28, 2028", "2025-01-28", None, [P146]),
        ("HAS_CAPACITY", "$4.1 billion", "2021-02-10", "2022-12-31", [P49]),
        ("HAS_CAPACITY", "$6.0 billion commitments", "2022-12-31", "2023-06-29", [P49]),
        ("HAS_CAPACITY", "$6.0 billion", "2023-06-29", None, [P52]),
    ],
    AMT_CF: [
        ("MATURES_ON", "January 31, 2026", "2021-02-10", "2022-12-31", [P49]),
        ("MATURES_ON", "January 31, 2027", "2022-12-31", "2023-06-29", [P61]),
        ("MATURES_ON", "July 1, 2028", "2023-06-29", "2025-01-28", [P52, P60]),
        ("MATURES_ON", "January 28, 2030", "2025-01-28", None, [P146]),
        ("HAS_CAPACITY", "$2.9 billion", "2021-02-10", "2022-12-31", [P49]),
        ("HAS_CAPACITY", "$4.0 billion commitments", "2022-12-31", "2023-06-29", [P49]),
        ("HAS_CAPACITY", "$4.0 billion", "2023-06-29", None, [P52, P54]),
    ],
    SPG_CF: [
        ("MATURES_ON", "June 30, 2025", "2022-12-31", "2023-12-31", [S22_6]),
        ("MATURES_ON", "January 31, 2027", "2023-12-31", None, [S23_6, S24_6]),
        ("HAS_CAPACITY", "$5.0 billion", "2022-12-31", "2024-12-31", [S22_6, S22_124]),
        ("HAS_CAPACITY", "$5.0 billion", "2024-12-31", None, [S24_6]),
    ],
}

NEW_ENTITIES: dict[str, tuple[str, str, list[str], list[str]]] = {
    AMT_MCF: (
        "FinancialInstrument",
        "AMT 2021 Multicurrency Credit Facility",
        ["2021 Multicurrency Credit Facility", "Multicurrency Credit Facility", "AMT 2021 Multicurrency Facility"],
        [P49, P61, P52, P60, P146],
    ),
    AMT_CF: (
        "FinancialInstrument",
        "AMT 2021 Credit Facility",
        ["2021 Credit Facility", "AMT 2021 Revolving Credit Facility"],
        [P49, P61, P52, P60, P146],
    ),
    SPG_CF: (
        "FinancialInstrument",
        "SPG 2021 Credit Facility",
        ["2021 Credit Facility", "SPG Credit Facility"],
        [S22_6, S22_124, S23_6, S24_6],
    ),
}

ISSUE_EDGES: list[tuple[str, str, str, list[str]]] = [
    ("company:amt", AMT_MCF, "2021-02-10", [P49]),
    ("company:amt", AMT_CF, "2021-02-10", [P49]),
    ("company:spg", SPG_CF, "2022-12-31", [S22_6]),
]

OLD_NODES = (OLD_MCF, OLD_CF)
COMPANIES = ("company:amt", "company:spg")


async def _edge_ids_touching(store, ns: str, node_id: str, types: tuple[str, ...]) -> set[str]:
    ids: set[str] = set()
    for rtype in types:
        for direction in ("from", "to"):
            kw = {"from_id": node_id} if direction == "from" else {"to_id": node_id}
            rows = await store.match_edges(
                ns, from_label=L_ENTITY, to_label=L_ENTITY, type=rtype, current_only=False, limit=500, **kw
            )
            for r in rows:
                props = r.get("props") or {}
                rid = props.get("id")
                if isinstance(rid, str) and rid:
                    ids.add(rid)
    return ids


async def main() -> None:
    cfg = load_settings()
    corpus_uids = {c.chunk_uid for c in load_corpus()}
    missing = [
        uid
        for chain in REPAIRED_CHAINS.values()
        for *_, uids in chain
        for uid in uids
        if uid not in corpus_uids
    ]
    if missing:
        raise SystemExit(f"cited chunk uids missing from corpus: {sorted(set(missing))}")

    now = datetime.now(timezone.utc)
    stats: dict[str, int] = {
        "edges_deleted": 0,
        "edges_written": 0,
        "evidence_written": 0,
        "entities_upserted": 0,
    }

    async with open_selfgraph(cfg) as graph:
        store = graph.store
        ns = graph.namespace

        # 1. Delete stale temporal edges on the old unqualified nodes (keeps entity + Evidence bridges).
        deleted_rel_ids: set[str] = set()

        async def _delete_ids(ids: set[str], sources: list[str]) -> None:
            ids = {i for i in ids if i not in deleted_rel_ids}
            if not ids:
                return
            stats["edges_deleted"] += await store.delete_edges_from(ns, sorted(ids), sources)
            deleted_rel_ids.update(ids)

        for node in OLD_NODES:
            await _delete_ids(await _edge_ids_touching(store, ns, node, _TEMPORAL_TYPES), [node])

        # 2. Disconnect company -> old-node temporal pollution (ISSUES_INSTRUMENT / DEPENDS_ON / ...).
        for company in COMPANIES:
            for node in OLD_NODES:
                by_type: set[str] = set()
                for rtype in _COMPANY_EDGES:
                    rows = await store.match_edges(
                        ns,
                        from_label=L_ENTITY,
                        to_label=L_ENTITY,
                        from_id=company,
                        to_id=node,
                        type=rtype,
                        current_only=False,
                        limit=50,
                    )
                    for r in rows:
                        rid = (r.get("props") or {}).get("id")
                        if isinstance(rid, str) and rid:
                            by_type.add(rid)
                await _delete_ids(by_type, [company])

        # 3. Drop Evidence rows that targeted deleted relation ids.
        for rid in deleted_rel_ids:
            await store.delete_nodes_by(ns, L_EVIDENCE, equals={"target_id": rid})

        # 4. Upsert issuer-qualified instrument entities + needed TermValue targets.
        ent_rows: list[tuple[str, dict]] = []
        for eid, (etype, name, aliases, _uids) in NEW_ENTITIES.items():
            old = await store.get_node(ns, L_ENTITY, eid)
            if old:
                ent_rows.append((eid, old))
                continue
            ent_rows.append(
                (
                    eid,
                    encode_entity_props(
                        ns=ns,
                        id=eid,
                        type=etype,
                        name=name,
                        aliases=aliases,
                        external_ids={},
                        properties={},
                        source_count=len(set(_uids)),
                        created_at=now,
                        updated_at=now,
                    ),
                )
            )
        term_names = sorted({to for chain in REPAIRED_CHAINS.values() for _, to, *_ in chain})
        for to_name in term_names:
            tid = _term_id(to_name)
            if await store.get_node(ns, L_ENTITY, tid):
                continue
            ent_rows.append(
                (
                    tid,
                    encode_entity_props(
                        ns=ns,
                        id=tid,
                        type="TermValue",
                        name=to_name,
                        aliases=[],
                        external_ids={},
                        properties={},
                        source_count=0,
                        created_at=now,
                        updated_at=now,
                    ),
                )
            )
        await store.upsert_nodes(ns, L_ENTITY, ent_rows)
        stats["entities_upserted"] = len(ent_rows)

        # 5. Write the exact verified temporal chains + ISSUES_INSTRUMENT links + Evidence rows.
        ev_records: list[tuple[str, dict]] = []

        def _evidence_for(target: str, uids: list[str]) -> None:
            for uid in dict.fromkeys(uids):
                ev = Evidence(source_id=uid, source_version=f"{uid}:manual", chunk_id=None)
                evid = evidence_id(target, ev.source_id, ev.source_version, ev.chunk_id, None, None, None)
                ev_records.append(
                    (
                        evid,
                        {
                            "created_at": now.isoformat(),
                            **encode_evidence_props(ns=ns, id=evid, target_id=target, evidence=ev),
                        },
                    )
                )
                stats["evidence_written"] += 1

        # Remove any entity-level Evidence rows on the issuer-qualified nodes so chunks are not
        # double-counted in _entities_by_chunk alongside the old unqualified nodes.
        for eid in NEW_ENTITIES:
            await store.delete_nodes_by(ns, L_EVIDENCE, equals={"target_id": eid})

        for from_id, chain in REPAIRED_CHAINS.items():
            rev_counters: dict[str, int] = {}
            rows: list[tuple[str, str, str, dict]] = []
            pending: list[tuple[str, str, str, str | None, list[str], str]] = []
            for rtype, to_name, et, inv, uids in chain:
                to_id = _term_id(to_name)
                rid = relation_id(from_id, rtype, to_id)
                rev_counters[rid] = rev_counters.get(rid, 0) + 1
                revision = rev_counters[rid]
                pending.append((rtype, to_id, et, inv, uids, rid))
                rows.append(
                    (
                        rtype,
                        from_id,
                        to_id,
                        encode_relation_props(
                            ns=ns,
                            id=rid,
                            revision=revision,
                            properties={},
                            event_time=_ts(et),
                            created_at=now,
                            is_current=inv is None,
                            source_count=len(set(uids)),
                            invalidated_at=_ts(inv) if inv else None,
                            invalidated_by="repair_temporal_provenance",
                            invalidated_known_at=_ts(inv) if inv else None,
                        ),
                    )
                )
                prev_rid = rid
            await store.create_edges(ns, L_ENTITY, L_ENTITY, rows)
            stats["edges_written"] += len(rows)
            for _rt, _to, _et, _inv, uids, rid in pending:
                _evidence_for(rid, uids)

        issue_rows: list[tuple[str, str, str, dict]] = []
        for company, inst, et, uids in ISSUE_EDGES:
            rid = relation_id(company, "ISSUES_INSTRUMENT", inst)
            issue_rows.append(
                (
                    "ISSUES_INSTRUMENT",
                    company,
                    inst,
                    encode_relation_props(
                        ns=ns,
                        id=rid,
                        revision=1,
                        properties={},
                        event_time=_ts(et),
                        created_at=now,
                        is_current=True,
                        source_count=len(set(uids)),
                    ),
                )
            )
            _evidence_for(rid, uids)
        await store.create_edges(ns, L_ENTITY, L_ENTITY, issue_rows)
        stats["edges_written"] += len(issue_rows)

        if ev_records:
            await store.upsert_nodes(ns, L_EVIDENCE, ev_records)

        readiness = await graph.readiness()
        counts = dict(readiness.counts)

        # 6. Re-measure Evidence index + changed-target chains on repaired instruments.
        ev_targets: set[str] = set()
        ev_rows = 0
        ev_gt: str | None = None
        while True:
            batch = await store.match_nodes(ns, L_EVIDENCE, limit=1000, id_gt=ev_gt)
            if not batch:
                break
            for ev in batch:
                ev_rows += 1
                tid = ev.get("target_id")
                if isinstance(tid, str):
                    ev_targets.add(tid)
            if len(batch) < 1000:
                break
            last = batch[-1].get("id")
            if not isinstance(last, str) or last == ev_gt:
                break
            ev_gt = last

    # Chains repaired deterministically by this script
    repaired_chains_count = 0
    for from_id, chain in REPAIRED_CHAINS.items():
        by_type: dict[str, set[str]] = {}
        for rtype, to_name, *_ in chain:
            by_type.setdefault(rtype, set()).add(to_name)
        repaired_chains_count += sum(1 for targets in by_type.values() if len(targets) > 1)

    # changed_target_chains across the ENTIRE filinggraph_re_v1 graph: every (from_id, relation_type)
    # group across TEMPORAL_REL_TYPES whose distinct to_id set has more than one member.
    async with open_selfgraph(cfg) as graph:
        store = graph.store
        ns = graph.namespace
        grouped_targets: dict[tuple[str, str], set[str]] = {}
        for rtype in TEMPORAL_REL_TYPES:
            e_gt: str | None = None
            while True:
                batch = await store.match_edges(
                    ns,
                    from_label=L_ENTITY,
                    to_label=L_ENTITY,
                    type=rtype,
                    current_only=False,
                    limit=1000,
                    id_gt=e_gt,
                )
                if not batch:
                    break
                for row in batch:
                    fid = row.get("from_id")
                    tid = row.get("to_id")
                    if isinstance(fid, str) and isinstance(tid, str):
                        grouped_targets.setdefault((fid, rtype), set()).add(tid)
                if len(batch) < 1000:
                    break
                last = (batch[-1].get("props") or {}).get("id")
                if not isinstance(last, str) or last == e_gt:
                    break
                e_gt = last
        global_changed_target_chains = sum(1 for t in grouped_targets.values() if len(t) > 1)

    summary_update = {
        "graph_entities": counts.get("entities"),
        "graph_relations": counts.get("relations"),
        "evidence_targets": len(ev_targets),
        "evidence_mappings": ev_rows,
        "changed_target_chains": global_changed_target_chains,
        "repaired_facility_chains": repaired_chains_count,
        "temporal_repair_applied": True,
    }
    if SUMMARY_PATH.is_file():
        existing = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    else:
        existing = {}
    existing.setdefault("graph_counts", {})
    existing.update(summary_update)
    SUMMARY_PATH.write_text(json.dumps(existing, indent=2, default=str), encoding="utf-8")

    print(json.dumps({"repaired": stats, **summary_update}, indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())
