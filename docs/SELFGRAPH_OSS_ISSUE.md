# Perf: `retrieve(..., depth=1, skip_hubs=True)` scans every outgoing edge of reached hubs on HydraDB

### What happens

During `retrieve()`, `_traverse()` walks outward to `depth` and then loads the full unbounded adjacency of every reached frontier node (`missing`) only to immediately discard every edge whose opposite endpoint is outside `dist`:

- Python: `src/selfgraph/retrieval.py:1034-1039`
- TypeScript: `typescript/src/retrieval.ts:1282-1288`

```python
missing = [n for n in dist if n not in adjacency]
adjacency.update(await _neighbors(graph, ns, missing, as_of))
for node in dist:
    relations.update((rel.id, rel) for rel in adjacency[node])
hubs = {n for n in dist if len(adjacency[n]) >= HUB_DEGREE}
return dist, _within(relations.values(), dist), hubs
```

When a seed entity connects to one or more high-degree hub nodes at `d == depth` (for example `company:amt` or `company:spg` in a 410-document SEC 10-K graph), `missing` includes those hubs. Calling `_neighbors(graph, ns, missing, as_of)` issues `match_edges(..., from_in=missing, to_in=None)` with `skip`-based pagination across **all** outgoing edges of those hubs, even when `depth=1` and `skip_hubs=True`, and then `_within(relations.values(), dist)` throws away >97% of the fetched rows.

Because `dist - missing` already had its full incident adjacency loaded during the BFS/DFS loop, the only induced edges among `dist` not already present in `relations` are edges with **both** endpoints inside `missing` (`from_in=missing, to_in=missing`).

### Measured on HydraDB 0.5.0 (Docker)

Namespace with 410 SEC 10-K sources, 3,685 entities, and 4,463 relations (same query frontier: 8 seeds + 13 `missing` nodes including 2 company hubs):

| Method | Time | `match_edges` calls | Rows fetched | Induced edges kept | Identical? |
|---|---:|---:|---:|---:|---|
| Current (`_neighbors(missing)`, unbounded `to_in=None`) | 3.688 s | 7 | 2,832 | 49 | baseline |
| Induced (`from_in=missing, to_in=dist` + reverse) | 1.906 s | 2 | 74 | 49 | `True` (49/49) |
| **1-call induced (`from_in=missing, to_in=missing` + existing seed edges)** | **0.914 s** | **1** | **25** | **49** | **`True` (49/49)** |

- **113x fewer edge rows fetched** (`2,832 -> 25`)
- **7x fewer store calls** (`7 -> 1`)
- **4.0x faster** on this 3,685-entity namespace (and avoids quadratic `SKIP` paging growth as hub degree grows)

### How to reproduce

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
        # Observed on HydraDB 0.5.0: elapsed=0.330s calls=5 rows=254 kept=2 (99.2% discarded)

asyncio.run(main())
```

### Which SDK

Both (`src/selfgraph/retrieval.py:1034-1039` and `typescript/src/retrieval.ts:1282-1288`).

### Version or commit

Verified against `main` at commit `4345e904` (2026-12-13) and installed `selfgraph` running against `ghcr.io/hydra-db/hydradb:latest` (v0.5.0).

### Proposed fix

1. Fetch only induced edges among `missing` via `match_edges(..., from_in=missing, to_in=missing)` instead of calling unbounded `_neighbors(graph, ns, missing, as_of)`. Every edge between `dist - missing` and `missing` is already in `relations` from the traversal loop (since `_neighbors` loads both outgoing and incoming edges for every expanded node in `dist - missing`).
2. Preserve `hubs` across `bfs`, `dfs`, and `ppr` (`retrieve()` at `retrieval.py:1913-1926` uses `hubs` for context hub annotations in `_assemble` and `RetrievalResult.hubs`, while `check_answerable()` at `retrieval.py:2701` discards `hubs`), using a bounded degree probe (`limit=HUB_DEGREE`) on `missing` rather than paginating all outgoing edges of every frontier hub.
3. Add regression guard tests in both Python and TypeScript suites asserting `match_edges` row count stays `O(|induced edges| + |missing| * HUB_DEGREE)` rather than `O(hub_degree)` while preserving exact `RetrievalResult.hubs` and hub context annotations across `bfs`, `dfs`, and `ppr`.

### Upstream status

- **Issue:** https://github.com/hydra-db/selfgraph/issues/1407 (`/approved` by maintainers)
- **Pull Request:** https://github.com/hydra-db/selfgraph/pull/1453 (`Closes #1407`, Python + TypeScript parity, 75/75 CI checks green)
