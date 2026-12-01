# ADR-0013: Catalog access: schema reuse, model-built path builders, bounded URLs

Date: 2026-12-01
Status: Accepted

## Context

Profiling `estimate_bag_size` on a large nested eye-ai dataset (June
2026) showed that most of its wall-clock went to repeated `/schema`
introspection, not to the size queries: hundreds of full-schema GETs per
call. There were two sources:

- Every `catalog_snapshot()` built a new `DerivaML` that fetched
  `/schema`.
- Every `pathBuilder()` call re-fetched `/schema`. deriva-py's
  schema cache only engages when a conditional GET returns 304, and both
  servers measured on 2026-06-13 (the localhost Deriva Docker stack and
  www.eye-ai.org) returned 200. deriva-py's cache therefore cannot be
  relied on to avoid the fetch.

Separately, a lineage query put 500 member RIDs into an ERMrest URL path
as an `.in_()` disjunction (~6.5 KB). That exceeded the server's
URL-length limit and failed with a bare 404 (tk-023). ERMrest reads are
GETs, so any client-side ID list travels in the URL.

## Decision

1. **Snapshot instances reuse the parsed schema, validated.**
   `core/base.py::DerivaML.catalog_snapshot` hands the live instance's
   parsed `/schema` (`_schema_json`) to the new instance.
   `DerivaML._init_online` fetches the snapshot catalog's own `/schema`
   once. It uses the live dict when the two are equal, and the snapshot's
   own schema otherwise (#304). A snapshot taken before a schema
   migration therefore gets the model its catalog can actually serve.
2. **Snapshot instances are memoized per snapshot id** in
   `DerivaML._snapshot_cache`, for the life of the parent instance. All
   `Dataset` calls at one version share one instance and one model.
3. **Unvalidated reuse is reserved for same-catalog workers.**
   `trust_schema_json=True` skips the validating fetch. Only
   `DerivaML._provenance_worker_handle` uses it, because every worker
   must share the caller's model identity for the whole walk.
4. **`pathBuilder()` is built from the held model.**
   `core/mixins/path_builder.py::PathBuilderMixin.pathBuilder` calls
   deriva-py `deriva.core.datapath.from_model(self.catalog,
   self.model.model)`, so it issues no `/schema` GET. Reads and writes
   still go through `self.catalog`. The wrapper is cached on the identity
   of the inner `Model`, so `refresh_model()` and `refresh_schema()`,
   which rebind it, invalidate the cache.
5. **deriva-ml owns invalidation for in-place model mutations.**
   Creating a table mutates the held `Model` in place, keeping the same
   identity, so a warmed cache would miss the new table. Every in-place
   mutation site therefore clears `_path_builder_cache`:
   `DerivaML.create_vocabulary`, `create_asset_table` and `create_table`
   (`core/base.py`); `create_feature` (`core/mixins/feature.py`);
   `create_asset` (`core/mixins/asset.py`); and
   `add_dataset_element_type` (`core/mixins/dataset.py`). A new in-place
   mutation site must do the same.
6. **The walk model and the fetch model must be the same model.** Code
   that walks a freshly fetched deriva-py model builds its path builder
   from that same model with `datapath.from_model`, not from the
   instance's held model, which can lag. See
   `dataset/bag_builder.py::DatasetBagBuilder._compute_rid_sets`.
7. **Never put an unbounded client-side RID list in an ERMrest URL.**
   Prefer a server-side join that carries only a fixed key in the URL.
   For example, `core/mixins/execution.py::ExecutionMixin._distinct_member_output_producers`
   links `Dataset_<member>` → member → `<member>_Execution` with only the
   dataset RID in the URL. When a list is unavoidable, send it in
   bounded chunks sized for the encoding. `.in_()` emits one equality
   term per value. deriva-py's `RID=any(...)` form (`get_as_file` with
   `rid_set`, `RID_SET_CHUNK_SIZE` = 500) is more compact.

## Consequences

- `/schema` traffic no longer grows with the number of datasets an
  operation touches: one fetch per live instance plus one validating
  fetch per distinct snapshot.
- The held model is the source of truth for path building. A table
  another process creates stays invisible until `refresh_schema()`, as
  under the existing "model is a per-instance snapshot until refresh"
  contract.
- Forgetting the invalidation in decision 5 surfaces as a `KeyError` on
  the new table. That was the original bug of the first, identity-cached
  design.

Known deviations (follow-ups):

- The `catalog_snapshot` docstring still states a "no schema migration
  since the snaptime" precondition. The #304 validation removed it.
- `_init_online`'s comment calls the validating fetch "a cheap 304".
  The 2026-06-13 measurement saw 200, so it is a full fetch, though only
  once per snapshot id.
- Unbounded `.in_()` lists remain:
  - `DatasetBagBuilder._exclude_empty_associations` sends the root plus
    every descendant RID in one URL.
  - `catalog/clone_via_bag.py::_collect_nested_dataset_rids` sends one
    BFS frontier per URL.
  - `catalog/localize.py::_fetch_asset_records` sends every requested
    RID, falling back to per-RID fetches on failure.
- Chunks of 500 in `.in_()` form, the size that failed in tk-023, remain
  in `execution/_helpers.py::_VERSION_RID_CHUNK` and in
  `execution/rid_lease.py::PENDING_ROWS_LEASE_CHUNK` as used by
  `_fetch_landed_leases` and `_validate_pending_asset_leases`. They are
  bounded but need re-sizing against the URL budget.

## History

- Design records:
  [estimate perf](../specs/archive/2026-06-13-estimate-bag-size-perf-design.md)
  (§3.1b as shipped),
  [model-built path builder](../specs/archive/2026-06-14-model-built-pathbuilder.md),
  [membership join](../specs/archive/2026-06-27-lineage-member-producer-membership-join-design.md)
- PRs: informatics-isi-edu/deriva-ml#300, #304, #393; the tk-023 fix
  landed as merge commit 791978e6 (no PR).
