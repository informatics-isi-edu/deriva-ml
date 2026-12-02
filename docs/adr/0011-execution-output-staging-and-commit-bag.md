# ADR-0011: Execution outputs: staging, RID leases and the commit bag

Date: 2026-12-01
Status: Accepted

## Context

ADR-0009 fixed *which* method commits an execution's outputs. This ADR
records *how* outputs are staged on disk and shipped. The path got here
in three steps. Assets were first staged in a deep directory tree that
encoded metadata values in path segments for deriva-py's
`GenericUploader` regex, which was crash-fragile and stringified
missing values as `"None"`. A JSON manifest (`asset-manifest.json`)
with flat per-table storage replaced the tree, and was in turn moved
into SQLite. A separate SQLite `pending_rows` upload engine was built
for offline/batch upload, then retired when the end-of-execution path
moved onto the bag pipeline of ADR-0006.

Feature rows can reference output assets, so both must land in one
FK-safe load; that requires knowing the asset RIDs before upload.

## Decision

1. **Flat staging, SQLite manifest.** `Execution.asset_file_path`
   writes or links each file into a flat `assets/{AssetTable}/`
   directory (`core/upload_layout.py::flat_asset_dir`); metadata never
   lives in the path. The per-execution manifest
   (`asset/manifest.py::AssetManifest` over
   `local_db/manifest_store.py::ManifestStore`, tables
   `execution_state__assets` and `execution_state__feature_records` in
   the workspace `main.db`) is the single record of what to commit,
   with a per-entry status (`pending` → `uploaded`, or `failed`) so a
   crashed or failed commit resumes with only the pending entries.
   `asset-manifest.json` is gone.
2. **One metadata column order.** Asset-metadata columns are always
   taken from `model/catalog.py::DerivaModel.asset_metadata_sorted`
   (sorted by name), both for the commit-bag rows and for the
   `bulk_upload` regex (decision 9), so the two cannot drift.
3. **RIDs are pre-leased at bag build.**
   `execution/manifest_lease.py::lease_manifest_pending_assets` leases
   RIDs from `public:ERMrest_RID_Lease` for every pending asset that
   lacks one; association and feature rows get theirs through one
   `execution/rid_lease.py::LeaseAggregator` POST per commit. A lost
   lease response is retried by reconciling: the client-generated
   lease token plus ERMrest's `(RCB, ID)` unique key let
   `post_lease_batch` re-POST only the tokens that did not land
   (pinned by `tests/integration/execution/test_rid_lease_idempotency_contract.py`).
4. **Metadata is validated before any upload work.**
   `asset/manifest.py::_validate_pending_asset_metadata` checks every
   pending asset for missing NOT-NULL metadata and raises one
   aggregated `DerivaMLValidationError` listing them all. A missing
   nullable column is simply left out of the row and lands as NULL.
5. **The commit bag carries outputs only.**
   `execution/bag_commit.py::build_execution_bag` builds the bag with
   deriva-py's `BagBuilder` from the manifest: asset rows (leased RID,
   URL, MD5, length, metadata), assets hardlinked in with
   `add_asset(link=True)` (no byte copy), `{Asset}_Execution` rows with
   `Asset_Role=Output`, `{Asset}_Asset_Type` rows including the
   automatic `Output_File` tag, and staged feature rows whose asset
   columns are rewritten from local filenames to the leased RIDs. The
   `Execution` row and `Dataset_Execution` rows are never in the bag;
   they are written to the catalog directly (the input edges at
   `create_execution`), outside the commit. The role contract itself
   is in the user guide's
   [execution-asset roles](../user-guide/executions.md#how-execution-asset-roles-work)
   section.
6. **Commit-mode load policy.** `bag_commit.py::load_execution_bag`
   runs `BagCatalogLoader` with `dangling_fk_strategy=PRESERVE` (out-of-
   bag parents such as subjects and workflows already exist, so ERMrest's
   FK check is authoritative), `preserve_provenance=False` (rows are
   new; only RID carries over), `asset_mode=UPLOAD_IF_MISSING` (Hatrac
   HEAD-then-PUT), and `match_by_columns` on asset `URL` and on
   `(asset, Asset_Type)`, so re-committing identical content reuses the
   existing row instead of failing on a unique key.
7. **Restart unit is the whole execution.** The bag is built at
   `working_dir/upload/{execution_rid}/`
   (`execution/asset_upload.py::bag_commit_upload`), wiped and rebuilt
   on every attempt, and left on disk afterwards for inspection. The
   load is all-or-nothing per execution; the old engine's per-row
   resume is given up, and UPLOAD_IF_MISSING keeps a retry from
   re-sending bytes that already reached Hatrac. On a load failure,
   pending feature records are marked failed.
8. **Batch and CLI ride the same path.** `deriva-ml-upload`
   (`cli/upload.py`) and `DerivaML.commit_pending_executions` loop over
   executions and call `commit_output_assets` on each (ADR-0009); there
   is no second upload engine.
9. **The regex upload spec survives only as a catalog annotation.**
   `core/upload_layout.py::bulk_upload_configuration` still produces the
   catalog's `bulk_upload` annotation for external `GenericUploader`
   clients. Only that path uses the `"__NULL__"` sentinel
   (`asset/null_sentinel_processor.py::NullSentinelProcessor`) and
   `use_pre_allocated_rid` with a RID path segment.

## Consequences

- Commit reuses the clone/load machinery; FK ordering, Hatrac dedupe and
  cycle handling live in deriva-py, not here.
- A large execution that fails late re-builds and re-loads its whole
  bag. Bytes already in Hatrac are not re-sent, but rows are re-checked.
- Hardlinking needs the (symlink-resolved) source file and the commit
  bag on one filesystem; `BagBuilder` falls back to copying otherwise.
- The commit bag is a debugging aid, not a durable or cited artifact.
- Known deviations (follow-ups):
  - **Retry from `Failed`.** `asset_upload.py::commit_output_assets`
    has no `Failed` branch: a successful retry leaves the status
    `Failed`, and an error raises `InvalidTransitionError`
    (`Failed → Failed`), hiding the real error. ADR-0009 and the user
    guide promise `Failed → Pending_Upload → Uploaded`.
  - **Batch scope.** `commit_pending_executions` takes every registry
    row, not only those with pending work (ADR-0009), so it auto-stops
    and commits an execution still `Running` in another process.
  - **Re-run re-counts uploads.** On an `Uploaded` execution with
    nothing pending, the report counts every earlier upload instead of
    being empty (ADR-0009).
  - **Asset types side file.** The bag reads `Asset_Type` tags from the
    per-execution asset-type JSONL that `asset_file_path` appends to
    (`bag_commit.py::_read_asset_type_map`), not from the manifest, so
    later `AssetFilePath.set_asset_types` edits are not committed.
  - `rid_lease.py::_validate_pending_asset_leases` has no production
    caller.
  - The `bag_commit.py` module docstring says the bag is discarded
    after a successful load; it is kept (decision 7).

## History

- Design records:
  [manifest-first assets](../specs/archive/2026-03-19-manifest-first-asset-management-design.md),
  [Bug C: NULL metadata](../specs/archive/2026-04-22-bug-c-asset-metadata-design.md),
  [Bug E.2: pre-allocated RIDs](../specs/archive/2026-04-22-bug-e2-preallocated-rid-design.md),
  [bag-based commit](../specs/archive/2026-05-12-bag-based-commit-execution.md),
  [bag-based upload engine](../specs/archive/2026-05-12-bag-based-upload-engine.md),
  [SQLite execution state](../specs/archive/2026-04-18-sqlite-execution-state-design.md)
  (its `pending_rows` / upload-engine half is superseded here).
- PRs: informatics-isi-edu/deriva-ml#38, #51, #61, #62, #103, #104,
  #111, #182, #208, #220, #224, #361.
- Complements ADR-0009. Amends ADR-0006: the end-of-execution bag is
  built with `BagBuilder` from the manifest (not a `LocalDBDataSource`),
  is not minted a MINID, and is rebuilt rather than kept as a durable
  execution artifact.
