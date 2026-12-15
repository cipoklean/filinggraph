# Upstream SelfGraph + HydraDB OSS Contributions

During FilingGraph's build and profiling against live HydraDB v0.5.0, we discovered, reproduced, and shipped upstream fixes to **`hydra-db/selfgraph`** (Python + TypeScript parity) and filed root-cause engine bug reports in **`hydra-db/hydradb`**.

---

## 1. Primary Merged Contribution — Issue `#1407` -> Merged PR `#1453`

- **Issue:** https://github.com/hydra-db/selfgraph/issues/1407 (`CLOSED`)
- **Pull Request:** https://github.com/hydra-db/selfgraph/pull/1453 (**`MERGED`** at commit `620f4498a6c0697c8df49011bf2334a275ef9157`, approved by `@adityamishra-hydradb`, Mira review `5/5`)
- **5-file Python + TypeScript diff:** `src/selfgraph/retrieval.py`, `tests/test_retrieve.py`, `typescript/src/retrieval.ts`, `typescript/src/ops.ts`, `typescript/test/integration.test.ts`

### Problem discovered while building FilingGraph

On our 3,685-entity SEC 10-K graph in HydraDB v0.5.0, `SelfGraph._traverse()` (`src/selfgraph/retrieval.py:1034-1039` and `typescript/src/retrieval.ts:1282-1288`) ended every depth-1 traversal by calling unbounded `_neighbors(graph, ns, missing, as_of)` on the unexpanded boundary frontier (`missing`), then discarding every edge whose far endpoint was outside `dist` in `_within()`.

When `missing` contained a high-degree company hub (`company:amt` or `company:spg`), HydraDB paginated **every** outgoing edge of the hub across multiple Bolt queries, only to discard >97% of the returned rows.

### Prototype benchmark on `filinggraph_re_v1` (HydraDB v0.5.0)

*Note: The 113x row-reduction and 4.0x speedup numbers below are from the prototype induced-edge measurement on `filinggraph_re_v1` before adding the bounded `HUB_DEGREE` probe required to preserve `RetrievalResult.hubs` across `bfs`, `dfs`, and `ppr`.*

| Measurement (`strategy="ppr", depth=1, skip_hubs=True`, 2 seeds touching `company:amt` & `company:spg`) | Before (`_neighbors(missing)`) | Prototype induced-edge query (`from_in=missing, to_in=missing`) | Prototype delta |
|---|---:|---:|---:|
| `store.match_edges` Bolt calls | 7 | 1 | **7x fewer queries** |
| Edge rows streamed from HydraDB | 2,832 | 25 | **113x fewer rows** |
| Rows kept after `_within()` | 74 (97.4% discarded) | 25 | Zero wasted hub scan |
| Wall-clock time | `0.819s` | `0.207s` | **4.0x faster** |

### Merged design (`PR #1453`, commit `620f4498`)

1. Replaced the unbounded boundary `_neighbors(missing)` call with:
   - A pairwise induced-edge lookup (`from_in=missing, to_in=missing`), plus
   - A bounded degree probe (`limit <= HUB_DEGREE`) preserving exact `RetrievalResult.hubs` and `(via hub)` context annotations across `bfs`, `dfs`, and `ppr` (with batch-first lookup, saturated-chunk fallback, exact self-loop adjustment, and bounded paged streaming for `as_of`).
2. Added `detect_hubs` / `detectHubs` (`False` in `check_answerable` / `checkAnswerable`, `True` in `retrieve`).
3. Added 3 mirrored regression tests in `tests/test_retrieve.py` and `typescript/test/integration.test.ts` verifying bounded row reads, induced boundary edges, `result.hubs`, `(via hub)` annotations, `as_of`, and self-loop thresholds. *(Follow-up noted by Round-2 audit: mirrored TypeScript split-revision test coverage.)*

### Minimal standalone reproducer (pre-fix behavior)

```python
import asyncio, time
from selfgraph import HydraDBStore, SelfGraph, entity_id

async def main():
    store = HydraDBStore("bolt://127.0.0.1:17687", auth=TOKEN)
    async with SelfGraph(store=store, namespace="hub_repro") as g:
        hub = await g.entities.create("Acme Corp", "Company")
        s1 = await g.entities.create("Credit Facility", "FinancialInstrument")
        s2 = await g.entities.create("REIT Rule", "Regulation")
        await g.relations.create(hub.id, "ISSUES", s1.id)
        await g.relations.create(hub.id, "SUBJECT_TO", s2.id)
        await g.insert.facts({
            "entities": [{"name": f"Disclosure {i}", "type": "Thing"} for i in range(250)],
            "relations": [
                {"from_entity": hub.id, "type": "DISCLOSES", "to_entity": entity_id("Thing", f"Disclosure {i}")}
                for i in range(250)
            ],
        })

        calls, rows = 0, 0
        orig = g.store.match_edges
        async def traced(*a, **kw):
            nonlocal calls, rows
            res = await orig(*a, **kw)
            calls += 1
            rows += len(res)
            return res
        g.store.match_edges = traced

        t0 = time.perf_counter()
        res = await g.retrieve(entity_ids=[s1.id, s2.id], strategy="ppr", depth=1, skip_hubs=True)
        print(f"elapsed={time.perf_counter()-t0:.3f}s calls={calls} rows={rows} kept={len(res.subgraph.relations)}")
        # Observed pre-fix on HydraDB 0.5.0: elapsed=0.330s calls=5 rows=254 kept=2 (99.2% discarded)

asyncio.run(main())
```

---

## 2. Full `hydra-db/selfgraph` PR Tracker (Python + TypeScript Parity)

Continuing from live profiling and stress-testing on HydraDB v0.5.0, we shipped seven HydraDB-focused PRs to `hydra-db/selfgraph`:

| PR | Issue | Scope (Python + TypeScript) | Status |
|---|---|---|---|
| [PR #1453](https://github.com/hydra-db/selfgraph/pull/1453) | [#1407](https://github.com/hydra-db/selfgraph/issues/1407) | Bounded boundary-hub degree probe & induced-edge lookup in `_traverse` | **MERGED** (`620f4498`) |
| [PR #1500](https://github.com/hydra-db/selfgraph/pull/1500) | [#1478](https://github.com/hydra-db/selfgraph/issues/1478) | Early-return empty-list filters (`any_of={"id": []}`, `from_in=[]`, `to_in=[]`) avoiding HydraDB `query_failed` crashes | **MERGED** (`33e692b8`) |
| [PR #1485](https://github.com/hydra-db/selfgraph/pull/1485) | [#1405](https://github.com/hydra-db/selfgraph/issues/1405) | Wait for local HydraDB node to accept writes before `initialize` returns | **MERGED** (`c0f88fdc`) |
| [PR #1555](https://github.com/hydra-db/selfgraph/pull/1555) | [#1476](https://github.com/hydra-db/selfgraph/issues/1476) | Exact-identity batched `create_edges` unset probes/removes (fixing >1,024-row OOM & false `REMOVE`) | **MERGED** (`283afde7`) |
| [PR #1563](https://github.com/hydra-db/selfgraph/pull/1563) | [#1477](https://github.com/hydra-db/selfgraph/issues/1477) | Unanchored `HydraDBStore.match_edges` seek on `etype` and non-`Entity` `fl` (44x-230x speedup) | **OPEN** (all gates & `review-precheck` passing) |
| [PR #1650](https://github.com/hydra-db/selfgraph/pull/1650) | [#1643](https://github.com/hydra-db/selfgraph/issues/1643) | **P1** OOM fix: rewrite `count_edges_by_ns` and `count_edge_versions_in_ns` to use labelled endpoints and `_same`/`same` predicates (survives >1,000 parallel edge versions) | **OPEN** (all gates & `review-precheck` passing) |
| [PR #1651](https://github.com/hydra-db/selfgraph/pull/1651) | [#1633](https://github.com/hydra-db/selfgraph/issues/1633) | Batch & deduplicate HydraDB property `IN` lists inside HydraDB 0.5.0's 512 encoded-key probe cap (`entities_matching`, `_drop_keys`, `delete_nodes`, `match_nodes`) | **OPEN** (all gates & `review-precheck` passing) |

---

## 3. Upstream `hydra-db/hydradb` Engine Bug Reports

Two of the SelfGraph store mitigations above traced directly to root-cause engine bugs in HydraDB v0.5.0 (`src/shard/query.rs` / `src/shard/experimental_cypher.rs`), which we documented with standalone reproducers in `hydra-db/hydradb`:

| Issue | Labels | Root Cause Reported | Status |
|---|---|---|---|
| [hydradb#450](https://github.com/hydra-db/hydradb/issues/450) | `bug`, `hot-path` | Property equality probe silently truncates `IN` lists past `512` encoded index keys (integers expand to 2-3 keys, `0` to 4), silently dropping rows and skipping deletes | **OPEN** |
| [hydradb#451](https://github.com/hydra-db/hydradb/issues/451) | `bug`, `hot-path` | `O(M^2)` time and unbounded memory (OOM) in `WHERE` / inline property equality filters on parallel relationships between one `(src, dst)` pair | **OPEN** |
