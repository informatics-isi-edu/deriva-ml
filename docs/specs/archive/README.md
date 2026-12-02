# Archived specs

Design specs, plus the few plans that were their work's only design record,
for work that has **shipped**. They are kept for the reasoning and the
alternatives considered at the time. They are **not** the current
contract, and parts of them were changed after they were written.

To learn how something works now, read the ADR or the reference doc in the
"Now see" column. See [ADR-0021](../../adr/0021-design-documentation-lifecycle.md)
for how specs get here.

| Archived file | What it designed | Now see |
|---|---|---|
| `2026-03-19-denormalize-columns-design.md` | Column preview and `Table.Column` labels for denormalized output | [reference/denormalization.md](../../reference/denormalization.md) |
| `2026-03-19-manifest-first-asset-management-design.md` | Flat `assets/{Table}/` staging with a manifest (JSON then; SQLite `ManifestStore` now) | [ADR-0011](../../adr/0011-execution-output-staging-and-commit-bag.md) |
| `2026-04-15-unified-local-db-design.md` | Phase 1 local workspace, `PagedFetcher`, SQLite manifest (its slice tier never shipped) | [ADR-0014](../../adr/0014-local-workspace-and-denormalization-engine.md) |
| `2026-04-15-unified-local-db-phase2-design.md` | Phase 2 workspace: `working/main.db` + ATTACH'd schema files, cached reads | [ADR-0014](../../adr/0014-local-workspace-and-denormalization-engine.md) |
| `2026-04-18-sqlite-execution-state-design.md` | Local execution registry and state machine; its upload half was later replaced | [ADR-0010](../../adr/0010-local-execution-registry-and-state-machine.md), [ADR-0009](../../adr/0009-unified-commit-output-assets.md) |
| `2026-04-21-s4-hygiene-design.md` | `SchemaCache`, `CatalogStub`, offline init (its online drift policy was reversed) | [ADR-0010](../../adr/0010-local-execution-registry-and-state-machine.md) |
| `2026-04-21-schema-doc-source-of-truth-design.md` | `reference/schema.md` as the authoritative schema description, plus its validator | [reference/schema.md](../../reference/schema.md) |
| `2026-04-21-status-enum-reconciliation-design.md` | Title-case `ExecutionStatus` equal to catalog terms; no progress messages | [ADR-0010](../../adr/0010-local-execution-registry-and-state-machine.md) |
| `2026-04-22-bug-c-asset-metadata-design.md` | NOT-NULL asset metadata validation; NULL sentinel | [ADR-0011](../../adr/0011-execution-output-staging-and-commit-bag.md) |
| `2026-04-22-bug-e2-preallocated-rid-design.md` | Uploads honour pre-leased RIDs | [ADR-0011](../../adr/0011-execution-output-staging-and-commit-bag.md) |
| `2026-04-22-feature-api-consistency-design.md` | Symmetric feature read surface; writes only through executions | [ADR-0015](../../adr/0015-feature-api-read-surface-and-writes.md) |
| `2026-04-22-h3-executionrecord-rename-design.md` | Live `ExecutionRecord` vs frozen `ExecutionSnapshot` | [ADR-0010](../../adr/0010-local-execution-registry-and-state-machine.md) |
| `2026-04-22-schema-pin-design.md` | `pin_schema` / `diff_schema` | [ADR-0010](../../adr/0010-local-execution-registry-and-state-machine.md) |
| `2026-04-24-torch-dataset-adapter-design.md` | Bag-only torch/TF adapters | [ADR-0016](../../adr/0016-fk-reachable-element-scope-and-adapters.md) |
| `2026-04-27-sort-and-feature-batch.md` *(plan; no spec)* | `sort=` and `materialize_limit` semantics | [ADR-0015](../../adr/0015-feature-api-read-surface-and-writes.md) |
| `2026-05-03-get-lineage-design.md` | Original `lookup_lineage` design | [ADR-0001](../../adr/0001-lineage-walks-data-flow-not-orchestration.md), [ADR-0019](../../adr/0019-lineage-walk-and-provenance-closure.md) |
| `2026-05-03-validate-specs-design.md` | `validate_dataset_specs` / `validate_execution_configuration` | [ADR-0002](../../adr/0002-validate-not-dryrun-pre-flight.md) |
| `2026-05-12-bag-based-commit-execution.md` | Commit pipeline: BagBuilder + BagCatalogLoader | [ADR-0011](../../adr/0011-execution-output-staging-and-commit-bag.md) |
| `2026-05-12-bag-based-upload-engine.md` | Moving `deriva-ml-upload` onto the per-execution commit (shipped in #111) | [ADR-0009](../../adr/0009-unified-commit-output-assets.md), [ADR-0011](../../adr/0011-execution-output-staging-and-commit-bag.md) |
| `2026-05-13-bag-client-cutover.md` | `build_bag` and the `BagCacheIndex` cache layout | [ADR-0012](../../adr/0012-dataset-bag-reachability-format-and-cache.md) |
| `2026-05-13-dataset-bag-cutover.md` | `CatalogGraph` → `CatalogBagBuilder` for download and drift | [ADR-0006](../../adr/0006-bag-oriented-data-movement.md), [reference/bag-export.md](../../reference/bag-export.md) |
| `2026-05-27-dirty-check-scoping.md` *(plan; no spec)* | Workflow dirty-check scope and exclusions | [ADR-0020](../../adr/0020-workflow-dirty-check-scope.md) |
| `2026-05-31-cli-hydra-passthrough.md` | `deriva-ml-run` forwards unknown flags to Hydra | [user-guide/hydra-zen.md](../../user-guide/hydra-zen.md) |
| `2026-06-01-split-partition-tag-and-subsample-design.md` | `Split_Partition` tag; `subsample()` | [ADR-0017](../../adr/0017-splits-and-subsamples.md) |
| `2026-06-02-find-executions-by-dataset-design.md` | Authorship vs consumption edges; `find_executions(dataset=)` | [ADR-0018](../../adr/0018-dataset-provenance-edges.md) |
| `2026-06-11-cache-introspection-design.md` | Listing and deleting cached bags and assets | [ADR-0012](../../adr/0012-dataset-bag-reachability-format-and-cache.md) |
| `2026-06-13-dataset-export-terminal-tables-design.md` | `{Execution, Workflow}` terminal in exports | [reference/fk-traversal.md](../../reference/fk-traversal.md) T3, [reference/bag-export.md](../../reference/bag-export.md) |
| `2026-06-13-datasetbag-materialize-design.md` | Offline `DatasetBag.materialize()` | [ADR-0012](../../adr/0012-dataset-bag-reachability-format-and-cache.md) |
| `2026-06-13-estimate-bag-size-perf-design.md` | Snapshot schema reuse; model-built path builder | [ADR-0013](../../adr/0013-catalog-schema-reuse-and-bounded-urls.md) |
| `2026-06-14-descendant-walk-perf-design.md` | RID-only descendant walk; empty-association presence checks | [reference/bag-export.md](../../reference/bag-export.md) |
| `2026-06-14-model-built-pathbuilder.md` *(plan; no spec)* | `pathBuilder()` built from the held model | [ADR-0013](../../adr/0013-catalog-schema-reuse-and-bounded-urls.md) |
| `2026-06-14-portable-bag-csv-contract.md` | Consumer CSV contract; Format A vs Format B | [ADR-0012](../../adr/0012-dataset-bag-reachability-format-and-cache.md) |
| `2026-06-14-reachability-engine-fast-estimate.md` *(plan; no spec)* | Client-side reachability engine | [ADR-0012](../../adr/0012-dataset-bag-reachability-format-and-cache.md) |
| `2026-06-14-stage-b-fast-portable-bag-design.md` | Reachability RID sets drive the bag build (Format B) | [ADR-0012](../../adr/0012-dataset-bag-reachability-format-and-cache.md) |
| `2026-06-15-client-bag-staging-tmpdir-design.md` | Download staging under the cache directory | [ADR-0012](../../adr/0012-dataset-bag-reachability-format-and-cache.md) |
| `2026-06-16-adapter-fk-reachable-elements-design.md` | Adapters enumerate FK-reachable elements | [ADR-0016](../../adr/0016-fk-reachable-element-scope-and-adapters.md) |
| `2026-06-16-denormalize-fk-reachable-paths-design.md` | Planner uses FK-reachable routes (narrowed by #323) | [ADR-0016](../../adr/0016-fk-reachable-element-scope-and-adapters.md), [reference/denormalization.md](../../reference/denormalization.md) |
| `2026-06-16-parallel-edge-table-fetch-design.md` | Parallel edge-table fetch; concurrency defaults | [ADR-0012](../../adr/0012-dataset-bag-reachability-format-and-cache.md) |
| `2026-06-24-directory-dataset-path.md` *(plan; no spec)* | `Directory_Dataset` satellite (accessor shipped as `source_directory`) | [ADR-0018](../../adr/0018-dataset-provenance-edges.md) |
| `2026-06-26-lineage-consumed-version-fix-design.md` | Expand a consumed dataset at its consumed version | [ADR-0019](../../adr/0019-lineage-walk-and-provenance-closure.md) |
| `2026-06-26-lineage-member-asset-traversal-design.md` | Member-asset producers are lineage parents | [ADR-0019](../../adr/0019-lineage-walk-and-provenance-closure.md) |
| `2026-06-27-add-files-dataset-input-edge-design.md` | `add_files` records one `Dataset_Execution` input edge | [ADR-0018](../../adr/0018-dataset-provenance-edges.md) |
| `2026-06-27-directory-dataset-root-path-name-design.md` | Root `Path` is the basename; `is_source_root` | [ADR-0018](../../adr/0018-dataset-provenance-edges.md) |
| `2026-06-27-lineage-member-producer-membership-join-design.md` | Server-side membership join, no RID lists in URLs | [ADR-0019](../../adr/0019-lineage-walk-and-provenance-closure.md), [ADR-0013](../../adr/0013-catalog-schema-reuse-and-bounded-urls.md) |
| `2026-06-27-lineage-perf-and-version-producer-guard-design.md` | Bounded version fetch; self-parent guard | [ADR-0019](../../adr/0019-lineage-walk-and-provenance-closure.md) |
| `2026-08-30-dataset-origin-lineage-design.md` | A dataset's producer is its origin (first-recorded author) | [ADR-0019](../../adr/0019-lineage-walk-and-provenance-closure.md) |
| `2026-08-31-lookup-provenance-design.md` | `lookup_provenance` closure; rulings 1–8 | [ADR-0019](../../adr/0019-lineage-walk-and-provenance-closure.md), [reference/provenance-contract.md](../../reference/provenance-contract.md) |
| `2026-12-01-test-suite-restructure-design.md` | Unit/integration tiers, local-only test server, Postgres-template catalog fixtures | [ADR-0022](../../adr/0022-test-suite-tiers-and-template-catalogs.md) |
