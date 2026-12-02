# ADR-0017: Splits and subsamples

Date: 2026-12-01
Status: Accepted

## Context

`split_dataset` partitions a dataset into Training, Testing and
(optionally) Validation children under a parent `Split` dataset. By June
2026 three problems had surfaced:

- **Ambiguous `Training` tag.** It marked both a training *corpus* and
  the training *partition* of a split. `find_datasets(dataset_type=
  "Training")` could not separate the two.
- **No subsample primitive.** There was no way to take a stratified
  subsample of one dataset, so the CIFAR template built its
  `Small_Training` / `Small_Testing` datasets by hand.
- **Duplicated random path.** `split_dataset` reimplemented random
  shuffle-and-slice inline instead of calling its own exported
  `random_split` selector.

There was also a question of how a split's *source* relates to its
outputs: a nested-dataset parent, or something else.

The vocabulary used below (role axis, content axis, origin axis; `Split`,
`Split_Partition`, `Subsample`) is defined in the project glossary,
`CONTEXT.md` (repository root). This ADR does not restate it.

## Decision

1. **Every split child carries `Split_Partition`.**
   `dataset/split.py::split_dataset` tags each child with its role
   (`Training`, `Testing` or `Validation`), plus `Split_Partition`, plus
   any caller-supplied types (`training_types=` and so on). The parent
   stays `["Split"]` only, because it is the container, not a partition.
   `dataset/split.py::_ensure_dataset_types` seeds `Split_Partition` and
   `Subsample` idempotently, so older catalogs pick them up on first use.
2. **Origin tags are set by the operation, never inherited.** Role tags
   on split children come from the partition's position, not from the
   source's `dataset_types`. A source tagged `Testing` still yields a
   child tagged `Training`. The source's own types are never changed.
3. **The source is an execution input, not a parent.** Both
   `split_dataset` and `subsample` record the source with
   `Execution.add_input_dataset`. Neither creates a `Dataset_Dataset`
   edge between the source and its outputs. The derivation
   `source → (input of) execution → (output) split` is walked through
   execution provenance (ADR-0001, ADR-0018). The split's children are
   `Dataset_Dataset` members of the `Split` parent only.
4. **`subsample` is a separate, single-output primitive.**
   `dataset/split.py::subsample` draws a stratified or uniform sample
   without replacement from one dataset. It returns
   `dataset/split.py::SubsampleResult` and creates exactly one dataset,
   tagged `Subsample` plus the caller's `dataset_types` (deduplicated).
   It has no parent and no children. It shares `split_dataset`'s
   denormalize, `partition_by` and stratification controls, and writes
   its parameters to a config artifact for replay. There is
   deliberately no `subsample_split`; applying `subsample` to each child
   of a split is a few lines of caller code.
5. **One selector pipeline.** Partitioning uses `stratified_split` when
   `stratify_by_column` is set. Failing that, it uses the caller's
   `selection_fn` if one is given, and otherwise
   `dataset/split.py::random_split`. `shuffle=False` uses an
   in-order chunker (`_ordered_split`). The random path builds its
   DataFrame from the member RID list without a denormalize call, so it
   adds no catalog reads.
6. **Element partitions are disjoint by default.** With
   `partition_by="element"`, the denormalized frame is collapsed to one
   row per element before selection, and element-RID disjointness
   across partitions is asserted. `partition_by="row"` is the explicit
   opt-in for row-level partitions, where an element may appear in
   more than one partition. The argument is required when `row_per`
   differs from the element table (#254).

## Consequences

- `find_datasets(dataset_type="Split_Partition")` separates split
  partitions from corpora with a single filter. Hand-built split
  hierarchies should also tag their children `Split_Partition`
  (CONTEXT.md).
- Split children created before #275 do not carry `Split_Partition`. No
  backfill script ships; one would walk each `Split` parent's
  `Dataset_Dataset` children and add the tag.
- Lineage tools, not nested-dataset listings, answer "where did this
  split or subsample come from?" `source.list_dataset_children()` does
  not include the split.
- Not implemented, still open as follow-ups:
  - `characterize_dataset`
  - `compare_datasets`
  - `validate_split`
  - `validate_subsample`

  The `deriva-ml-skills` dataset-lifecycle references describe them as
  specified, but no design beyond a task reference exists.
- External repos link the design record by path: `deriva-ml-skills`
  (dataset-lifecycle references) and `deriva-ml-cifar-example`. Those
  links need updating to `docs/specs/archive/`.

## History

- Design record:
  [Split_Partition tag + subsample primitive](../specs/archive/2026-06-01-split-partition-tag-and-subsample-design.md).
- PRs: informatics-isi-edu/deriva-ml#254 (`partition_by`, element-RID
  disjointness), #269 (source recorded as an execution input), #275
  (`Split_Partition`, `subsample`, `random_split` default).
- Tests: `tests/integration/dataset/test_split.py` (no split under the source,
  `Split_Partition` tagging, role non-inheritance, default selector,
  source types unchanged), `tests/integration/dataset/test_subsample.py` and
  `tests/unit/dataset/test_split_partition_by.py`.
