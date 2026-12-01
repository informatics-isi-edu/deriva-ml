# ADR-0018: Dataset provenance edges: authorship, consumption, add_files and directory datasets

Date: 2026-12-01
Status: Accepted

## Context

Until mid-2026 `create_dataset` also wrote a `Dataset_Execution` row for
the dataset it authored. That table therefore mixed input and output
edges, and it could not say which version an execution consumed. There
was no API for "which executions used dataset X?". `add_files` linked
every registered file to the execution with its own `File_Execution` row,
which at CIFAR scale meant thousands of rows per call and a lineage node
with thousands of consumed assets. The directory datasets it created
recorded their source folder only as prose in `Description`.

The [provenance contract](../reference/provenance-contract.md) states the
edge model normatively. This ADR records why the edges have this shape,
and the `add_files` and directory-dataset rules the contract does not
cover.

## Decision

1. **Output is authorship.** An execution produced version V of a dataset
   iff V's `Dataset_Version.Execution` names it. This is written by
   `dataset/dataset.py::Dataset._insert_dataset_versions` (via
   `Dataset.create_dataset`, which requires an `execution_rid`) and by the
   dev-row / release path (ADR-0003). Outputs are never mirrored into
   `Dataset_Execution`, and there is no Role column: each direction has
   exactly one source of truth.
2. **Input is `Dataset_Execution`.** Every row is a consume edge. Its
   nullable `Dataset_Version` FK pins the consumed version
   (`schema/create_schema.py::create_dataset_table`). The writers are:
   - `execution/execution.py::Execution._materialize_input_datasets`
     (config `datasets=`, always pinned);
   - `Execution.add_input_dataset(dataset_rid, version=None)`;
   - `add_files` (decision 5).

   `execution/_helpers.py::list_input_datasets` reads the table with no
   producer subtraction.
3. **Querying by dataset.**
   `core/mixins/execution.py::ExecutionMixin.find_executions` takes
   `dataset` (a RID or a `DatasetSpec`; only `rid` and `version` are read
   from a spec) and `dataset_role`:
   - `"input"`: matching `Dataset_Execution` rows, restricted to the pinned
     version RID when a version is given;
   - `"output"`: authors of any version, or of the pinned version;
   - `"any"`: the union.

   A version that does not exist matches nothing. A role other than
   `"any"` without a dataset raises `ValueError`. For "who consumed this
   artifact" in one hop, use `ExecutionMixin.find_executions_consuming`.
4. **Provenance is catalog data.** The read path never parses an
   execution's `configuration.json`. It was read once, by
   `scripts/migrate_dataset_execution_version.py`, to backfill consumed
   versions on existing catalogs.
5. **`add_files` records consumption at dataset granularity.**
   `core/mixins/file.py::FileMixin.add_files` registers `File` rows (these
   are references; nothing is uploaded to Hatrac) and builds the
   directory-dataset tree. It then writes **one** `Dataset_Execution` row
   linking the root source dataset to the execution, pinned to the root's
   version row. No per-file `File_Execution` rows are written. The cost is
   O(1) edges whatever the file count. To find the consumed files, walk the
   dataset; `find_executions_consuming(<File RID>)` returns nothing for
   these files.
6. **The self-loop is intentional.** The registering execution both
   authors the source dataset (decision 1) and declares it as its input
   (decision 5): it defines and consumes the source set. This satisfies
   the no-input commit check without the unknown-provenance `File`
   sentinel. `create_dataset` runs with `_skip_input_check=True`, and the
   edge is written immediately after the root is created. Lineage handles
   the loop through its self-parent guard (ADR-0019).
7. **`LocalFile` reuses `add_files`.** `Execution._download_input_assets`
   registers each `LocalFile` in `ExecutionConfiguration.assets` by calling
   `add_files`. A local-file input therefore becomes a one-file `File`
   dataset with the same single input edge. Neither `AssetSpec` nor
   `LocalFile` has a role field; the role comes from context.
8. **Directory datasets.** Every dataset `add_files` creates gets one row
   in the `Directory_Dataset` satellite table
   (`schema/create_schema.py::directory_dataset_table_def`, keyed on
   `Dataset`).
   - Its `Path` is relative to the ingest root and never absolute, so
     local filesystem paths do not leak into the catalog.
   - The tree has a single root, built by path containment
     (`core/mixins/file.py::_directory_tree`).
   - `add_files` always adds the `File` and `Directory` dataset types.
9. **Accessors.** `Dataset.source_directory` and
   `DatasetBag.source_directory` return the stored `Path`, or None.
   `is_directory` (the dataset has a `Directory_Dataset` row) is the
   authoritative predicate. The `Directory` type tag is not, because it can
   diverge on older or hand-tagged datasets.
10. **The root names itself and is found structurally.**
    - The ingest root's `Path` is its directory basename, chosen with the
      same precedence as its Description
      (`core/mixins/file.py::_root_path_name`: `root_name`, then the
      basename, then `"root"`).
    - `Dataset.is_source_root` / `DatasetBag.is_source_root` identify the
      root: a directory dataset none of whose parents is a directory
      dataset.
    - The rule does not depend on the `Path` string, so it also works on
      catalogs whose root still stores the legacy `"."`, and no backfill
      was done.
    - Split outputs are excluded because they have no `Directory_Dataset`
      row.

## Consequences

- Input and output edges cannot contradict each other in storage. The
  cost is that `dataset_role="any"` needs two reads.
- Unpinned input edges exist: `add_input_dataset` without a version, and
  legacy rows the migration could not backfill. ADR-0019 defines how the
  lineage walk and the closure treat them.
- Per-file consumption is not queryable directly; answering it needs a
  dataset walk.
- On catalogs loaded before the basename change, the root's Chaise
  "Folder" still shows `"."`. This is cosmetic and gets no migration.
- Known deviations (follow-ups):
  - `docs/reference/provenance-contract.md` and its test plan still say
    `add_files` writes Output edges and a `LocalFile` writes a
    `File_Execution` Input edge; test-plan row E3 expects an
    `add_files(asset_role="Input")` parameter. Fix after PR #399.
  - `scripts/migrate_dataset_execution_version.py::step2_delete_output_rows`
    deletes every `Dataset_Execution` row whose (Dataset, Execution) pair
    is also an authorship pair. That is exactly the self-loop of decision
    6, and the script's "already complete" check counts such a row as
    unfinished work. Re-running the migration on a catalog that has used
    `add_files` since 1.53 would delete those input edges.
  - `add_files` pins the input edge to the root's initial `0.1.0` row,
    created before any members exist. Adding the members then moves the
    dataset to a dev version (ADR-0003), so the pinned snapshot has no
    members.
  - `dataset/split.py` records the source of a split or subsample with
    `add_input_dataset(source_dataset_rid)` and no version, although the
    design had `split_dataset` pin the version it resolved.
  - A comment in `Execution._download_input_assets` still says `add_files`
    writes `File_Execution` Input rows.
  - `docs/reference/schema.md` describes `Directory_Dataset.Path` only as
    "relative to the ingest root"; it does not say the root stores its
    basename.

## History

- Design records:
  [find executions by dataset](../specs/archive/2026-06-02-find-executions-by-dataset-design.md),
  [add_files dataset input edge](../specs/archive/2026-06-27-add-files-dataset-input-edge-design.md),
  [Directory_Dataset path](../specs/archive/2026-06-24-directory-dataset-path.md),
  [root path name](../specs/archive/2026-06-27-directory-dataset-root-path-name-design.md)
- PRs: informatics-isi-edu/deriva-ml#278, #280, #335, #337, #345, #348,
  #349; merge commits 3667bebf (dataset input edge) and f523eece (root
  basename, `is_source_root`).
- Related: ADR-0003 (versions), ADR-0019 (lineage walk).
