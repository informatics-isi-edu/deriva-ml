# ADR-0014: Local workspace and the denormalization engine

Date: 2026-12-01
Status: Accepted

## Context

Until April 2026 deriva-ml had two denormalization engines. The catalog
side built joins through the ERMrest datapath API
(`Dataset._denormalize_datapath`), and the bag side ran SQL over the bag's
SQLite (`DatasetBag._denormalize`). They disagreed on multi-hop FK chains,
ambiguous paths and column naming. The catalog side also sent one large
server-side join per call, which timed out on big catalogs. Client-side
state was scattered too: a `WorkingDataCache`, plus JSON asset manifests.

The 2026-04-15 unified-local-db specs proposed one client-side SQLite
layer for all of this. What shipped differs from those specs in places;
the slice tier, for example, never got a caller. This ADR records the
decisions that hold in code. The denormalization rules are defined in
[reference/denormalization.md](../reference/denormalization.md). The
engine's implementation contract (state ownership, fetcher and INSERT
contracts, row-completeness invariant, test matrix) is in
[reference/denormalization-internals.md](../reference/denormalization-internals.md).
Neither is restated here.

## Decision

1. **One workspace per catalog.** `local_db/workspace.py::Workspace` is
   bound to `(working_dir, hostname, catalog_id)` and lives in
   `{working_dir}/catalogs/{host}__{catalog}/working/`
   (`local_db/paths.py::working_db_path`). `main.db` is opened as a
   WAL-mode engine. `Workspace.build_local_schema` creates one SQLite file
   per catalog schema in the same directory and ATTACHes them all to that
   engine, so cross-schema joins run on one connection. This is the same
   layout a downloaded bag uses. `DerivaML.workspace` is the entry point.
   `ml.working_data` and `WorkingDataCache` were deleted with no shim.
2. **The row mirror and the result cache are disposable.** There is no
   migration code. `schema_meta` only fails fast when the on-disk version
   is newer than the running code
   (`deriva.bag.sqlite_helpers.ensure_schema_meta`). Deleting fetched rows
   or cached results costs a refetch, nothing more. The same `main.db` also
   holds execution state (`local_db/manifest_store.py::ManifestStore`,
   `execution/state_store.py::ExecutionStateStore`; see ADR-0010 and
   ADR-0011). That state is not disposable while executions have pending
   output.
3. **Cached reads use a keyed registry.** `local_db/result_cache.py::ResultCache`
   stores each cached read as its own table. The table is named
   `rc_<16 hex chars of sha256(tool name + normalized params)>`. Each
   entry has a row in `cached_results_registry` holding its source tag,
   params, columns, row count, creation time and optional TTL. Expired
   entries are not served. `Workspace.invalidate_cache(cache_key=None,
   source=None)` drops one entry, every entry with one source tag, or
   everything. The callers are `Workspace.cached_table_read`,
   `Workspace.cache_denormalized`, `DerivaML.cache_table` and
   `Dataset.cache_denormalized`.
4. **One denormalization engine serves the catalog and bags.**
   `local_db/denormalize.py::_denormalize_impl` does the work, wrapped by
   the public `local_db/denormalizer.py::Denormalizer`. It plans the join
   from the schema alone
   (`model/denormalize_planner.py::DenormalizePlanner._prepare_wide_table`),
   makes sure the rows are in local SQLite, and runs the join there as SQL.
   - A live `Dataset` uses `source="catalog"`: rows are paged from ERMrest
     into the workspace's per-schema files first.
   - A `DatasetBag` uses `source="local"` against the bag's own SQLite
     mirror, `model/database.py::DatabaseModel`, a
     `deriva.bag.database.BagDatabase`. That mirror lives outside the
     workspace, in the bag cache (ADR-0012).

   No call sends a large join to the server.
5. **The fetcher is a single-use transport.** `_populate_from_catalog`
   builds a fresh `local_db/paged_fetcher.py::PagedFetcher` for every call.
   Nothing in memory carries over between calls; only the SQLite rows
   persist. The fetcher never reads engine contents to decide whether to
   skip a fetch. Within one call, identical `(table, rid_column, RID set)`
   fetches are deduplicated, and nothing else is.
6. **INSERT OR IGNORE on RID.** `PagedFetcher._insert_rows` inserts with
   `ON CONFLICT (RID) DO NOTHING`. The table's unique key is the only
   deduplication authority, so re-running a denormalize against a
   populated workspace neither fails nor drops rows.
7. **FK enforcement is off while fetching.**
   `local_db/denormalize.py::_foreign_keys_off` disables
   `PRAGMA foreign_keys` for the duration of the load. The FK walk inserts
   a referencing row (for example `Dataset_Image`) before the row it
   references. The local database is a mirror; the catalog is the
   integrity authority.

## Consequences

- Bag and catalog reads go through the same SQL, so bag/catalog parity
  is testable (internals §9, layer D). Large datasets no longer depend
  on one server-side join finishing.
- The mirror is write-through. Server-side inserts are seen on the next
  call, but deletes and updates are not (internals §6.5). Callers who
  need a stable view pin `version=` or use a bag.
  `DenormalizeResult.cache_age_seconds` measures the age of the oldest
  fetch, but the public `Denormalizer` and `Dataset` methods do not
  expose it.
- Composite (multi-column) FKs work on the bag path but raise on the
  catalog path (reference, "Known limitations").
- Known deviations (follow-ups, not fixed here):
  - The slice tier is dead code. `Workspace.attach_slice`,
    `local_db/paths.py::slice_dir` / `slice_db_path` /
    `slice_main_db_path`, and the `"slice"` source of `_denormalize_impl`
    have no callers.
  - Stale docs in code:
    - `local_db/README.md` and the `local_db/denormalize.py` module
      docstring still describe `DatasetBag` as using `source="slice"`
      and a `slices/` layout.
    - `local_db/README.md` lists a `local_db/sqlite_helpers.py` that no
      longer exists; it now comes from `deriva.bag.sqlite_helpers`.
    - The `DerivaML.workspace` docstring in `core/base.py` still says
      `working.db`.

## History

- Design records:
  [Unified local SQLite layer, Phase 1](../specs/archive/2026-04-15-unified-local-db-design.md),
  [Phase 2](../specs/archive/2026-04-15-unified-local-db-phase2-design.md).
- PRs: informatics-isi-edu/deriva-ml#99 (FKs off during fetch), #189
  (stateless fetcher, INSERT OR IGNORE), #230 (row-completeness
  invariant), #240 (`cache_age_seconds`), #242 and #324 (documentation
  split into tutorial, reference and internals).
- Related: ADR-0012 (bag cache), ADR-0015 (feature reads use this
  engine), ADR-0016 (FK-reachable element scope).
