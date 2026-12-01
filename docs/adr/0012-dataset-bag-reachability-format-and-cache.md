# ADR-0012: Dataset bags: client-side reachability, Format-B CSVs and the bag cache

Date: 2026-12-01
Status: Accepted

## Context

ADR-0006 made `CatalogBagBuilder` the dataset-bag producer, and
ADR-0008 let `estimate_bag_size` bypass it with async per-FK-path
aggregate queries. Both asked the server for one deep FK join per path
to every reached table. On a large nested eye-ai dataset (80 tables,
~360k rows) the estimate took minutes, and a table's rows were spread
over path-encoded CSVs that only deriva-ml's loader knew to union.

June 2026 work moved scope computation to the client, shared it between
the estimate and bag generation, switched dataset bags to one CSV per
table, and settled the local bag cache. This ADR supersedes ADR-0008.
The walk itself is specified in [FK Traversal](../reference/fk-traversal.md)
and [Bag Export](../reference/bag-export.md).

## Decision

**Reachability and the estimate**

1. **deriva-ml computes reachability; deriva-py only fetches.**
   `dataset/bag_builder.py::DatasetBagBuilder._compute_rid_sets` fetches
   each reached table's join columns once (a projected whole-table scan)
   and resolves the walk's FK paths in memory
   (`dataset/_reachability.py::compute_reachability`). The resulting
   `{(schema, table): [RID, ...]}` map goes to
   `CatalogBagBuilder(rid_sets=...)`; deriva-py never learns reachability.
2. **The estimate is that pass without the export.**
   `Dataset.estimate_bag_size` runs `_compute_rid_sets` and
   `dataset/_estimate.py::assemble_estimate`; no spec, no bag. Its counts
   equal the bag's per-table CSV row counts, except FULL-export
   vocabularies. This replaces ADR-0008's rationale that the estimate
   needs a different query shape from the builder.
3. **Client memory instead of server joins.** The engine holds every
   reached table's projected rows (O(N rows) client memory by design)
   for exact RID-union counts. Joins use the FK's referenced columns
   (`_reachability._needed_columns`), so a vocabulary FK joins on `Name`.

**Bag format**

4. **Dataset bags are Format B.** Both download arms pass `rid_sets`:
   `DatasetBagBuilder.build_bag` (client arm) and
   `DatasetBagBuilder.generate_dataset_download_spec` (MINID arm, since
   #306). Each reached non-vocabulary table becomes one `csv` processor
   carrying `rid_table` and `rid_set`, written to one flat
   `data/{schema}/{table}.csv`. FULL-export vocabularies keep one
   unfiltered query each. Asset `fetch` processors are limited to the
   reachable RIDs, in chunks of deriva-py's `RID_SET_CHUNK_SIZE` (500).
5. **Consumer CSV contract.** Each CSV is one header-plus-rows table
   whose basename is the catalog table name. `RID` is the primary key
   declared in `data/schema.json`. FK columns hold the referenced value,
   so a vocabulary FK holds the term's `Name`. Asset bytes are out of
   line via `fetch.txt`, and `sum(Length)` over an asset CSV gives the
   download size. In a Format-B bag, `T.csv` is the complete, RID-distinct
   reachable set of T: read it directly, with no union.
6. **Bags built without RID sets stay Format A.**
   `catalog/clone_via_bag.py::clone_via_bag` and
   `DatasetBagBuilder.aggregate_queries` (drift) pass no `rid_sets` and
   get one CSV per FK path. A Format-A consumer must glob
   `data/**/T.csv`, union and dedup by RID, and must not parse directory
   names. deriva-py's loader still dedups for this case.

**Concurrency and offline bags**

7. **Library primitives default to sequential; the deriva-ml surface
   defaults to 8.** `compute_reachability(max_workers=1)` and
   `bag_download.py::materialize_bag_dir(fetch_concurrency=1)` are
   sequential. `estimate_bag_size`, `bag_info`, `cache`,
   `download_dataset_bag`, `DatasetSpec` and `DatasetBag.materialize`
   default to 8. `reachability_concurrency` (edge-table fetches that
   compute the bag's contents) and `fetch_concurrency` (asset-file
   downloads) are separate knobs.
8. **A `DatasetBag` is deliberately offline.**
   `dataset/dataset_bag.py::DatasetBag` holds only the bag's
   `DerivaMLBagView`: no `DerivaML` handle and no catalog connection.
   `DatasetBag.materialize` fetches the bag's own `fetch.txt` URLs in
   place through the path-only `materialize_bag_dir`.

**The bag cache**

9. **Identity.** Client-built bags are keyed `{spec_hash[:16]}_{snapshot}`:
   the traversal spec and the data snapshot must both match, so a spec
   or schema change misses rather than returning a stale bag. Bags
   downloaded from S3 are keyed by the archive SHA-256 their MINID
   carries. Entries live in `deriva.bag.cache_index.BagCacheIndex`
   (`{cache_dir}/index.sqlite`, `bags/{checksum}/`). Older cache layouts
   are not migrated; a miss rebuilds.
10. **Three-tier lookup** (`dataset/bag_download.py::get_dataset_minid`):
    the local index, then MINID/S3 when `use_minid=True`, then a
    client-side build.
11. **Atomic population.** The client arm builds inside
    `TemporaryDirectory(dir=cache_dir)`, never under `working_dir`. Both
    arms fill the cache through `bag_download.py::_extract_archive_to_cache`:
    extract to staging, validate, rename into `bags/{checksum}/`, then
    `BagCacheIndex.record`.
12. **Deletion goes through the index.** Indexed bags are removed only by
    `BagCacheIndex.purge`, which drops the row and the directory together
    (`dataset/bag_cache.py::BagCache.purge_dataset`,
    `core/storage.py::clear_cache`). Orphan `bags/*` directories with no
    index row are swept by age. `DerivaML.delete_cached_bag` and
    `delete_cached_asset` take RIDs, are idempotent and return zero
    counts for absent entries.
13. **Local storage management is never exposed over MCP**: it runs
    where the deriva-ml library runs (deriva-ml-mcp-plugin repository,
    `docs/adr/0001-local-storage-management-out-of-mcp-scope.md`).

## Consequences

- The estimate and the bag cannot disagree: one pass computes both, so
  a change to the walk or the engine changes both. Peak memory grows
  with the reached row count (fine up to hundreds of thousands of rows
  per table, per the `estimate_bag_size` docstring).
- Format B makes dataset bags usable with plain `bdbag`, pandas or
  DuckDB, but missed its speed goal: the RID-set fetch is slow on very
  large tables (~1120 s over WAN for the dataset above, against ~280 s
  with per-path joins). Faster generation is deferred.

Known deviations (follow-ups):

- Two asset layouts: `BagBuilder` writes `data/asset/{table}/{rid}/`
  (deriva-py `deriva/bag/profile.py::ASSET_FILE_TEMPLATE`), the
  `CatalogBagBuilder` fetch processor writes `data/asset/{rid}/{table}/`.
- The MINID arm sends rid-set processors to the server-side export
  service, which per `generate_dataset_download_spec`'s docstring may
  not support them yet, so live MINID downloads can fail. Not verified.
- `clone_via_bag` passes no `rid_sets`, so its asset `fetch` processors
  query whole asset tables and a slice clone can fetch assets outside
  the slice.
- The `dataset/bag_cache.py` module docstring still says it reads the
  legacy cache layout; that reader is gone.
- The S3 arm downloads its archive to a system temp directory; only its
  extraction staging is under `cache_dir`.

## History

- Design records: [reachability engine](../specs/archive/2026-06-14-reachability-engine-fast-estimate.md),
  [CSV contract](../specs/archive/2026-06-14-portable-bag-csv-contract.md),
  [Stage B](../specs/archive/2026-06-14-stage-b-fast-portable-bag-design.md),
  [parallel fetch](../specs/archive/2026-06-16-parallel-edge-table-fetch-design.md),
  [staging](../specs/archive/2026-06-15-client-bag-staging-tmpdir-design.md),
  [cache API](../specs/archive/2026-06-11-cache-introspection-design.md),
  [materialize](../specs/archive/2026-06-13-datasetbag-materialize-design.md),
  [cache cutover](../specs/archive/2026-05-13-bag-client-cutover.md)
- PRs: informatics-isi-edu/deriva-ml#111, #286, #290, #299, #300, #301,
  #306, #307, #308, #309, #311, #312
- Supersedes ADR-0008; amends ADR-0006 (cache identity, asset layout).
