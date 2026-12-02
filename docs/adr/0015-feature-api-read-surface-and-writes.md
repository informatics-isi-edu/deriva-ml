# ADR-0015: Feature API: one read surface, writes only through executions

Date: 2026-12-01
Status: Accepted

## Context

By April 2026 the feature API had drifted across its three containers.
`fetch_table_features` and `list_feature_values` existed on both
`DerivaML` and `DatasetBag`, with slightly different return semantics.
`Dataset` had `find_features` but no way to read feature values. Workflow
filtering was a one-off method, `ml.select_by_workflow(records,
workflow)`. `ml.add_features` wrote feature values straight to the
catalog with no execution, so values could exist without provenance.

The 2026-04-22 feature-API spec settled the shape. Two parts of it were
later replaced:

- The proposed bag-side feature cache never shipped.
- The spec said the denormalizer would stay feature-agnostic. Instead,
  the dataset-scoped reads were consolidated onto it.

This ADR records the decisions as they hold in code.

## Decision

1. **One read surface on all three containers.** `DerivaML`, `Dataset`
   and `DatasetBag` each expose `find_features`, `lookup_feature`,
   `feature_values` and `list_workflow_executions` with the same
   parameters. The parameters are `table`, `feature_name`, `selector`,
   `materialize_limit` and `execution_rids`. The implementations are:
   - `core/mixins/feature.py::FeatureMixin`
   - `dataset/dataset.py::Dataset`
   - `dataset/dataset_bag.py::DatasetBag`

   The `interfaces.py::DatasetLike` protocol declares the surface, and
   `tests/unit/dataset/test_dataset_like_signature_parity.py` pins `Dataset` and
   `DatasetBag` to it.
2. **`feature_values` reads one feature and returns typed records.** It
   returns `Iterable[FeatureRecord]`, not a DataFrame, which keeps pandas
   out of the contract. It reads exactly one feature. A multi-table or
   multi-feature wide table is a denormalize call
   ([reference/denormalization.md](../reference/denormalization.md)).
3. **Dataset-scoped reads go through the denormalizer.**
   `Dataset.feature_values` and `DatasetBag.feature_values` delegate to
   `local_db/denormalizer.py::Denormalizer.feature_records` (#258, #260).
   As a result, their scope is the dataset's FK-reachable elements
   (ADR-0016), the same scope `get_denormalized_*` uses.
   `DerivaML.feature_values` has no dataset to anchor a join, so it reads
   catalog-wide through the path builder.
4. **Selectors reduce per observation, and `None` drops it.** A selector
   is `Callable[[list[FeatureRecord]], FeatureRecord | None]`. It is
   applied once per feature identity through
   `feature.py::reduce_with_selector`. A feature identity is the target
   RID, plus the qualifier columns for key-qualified features (#261).
   Returning `None` omits that group from the result. Denormalize's
   `selector=` uses the same signature.
5. **Workflow selection is a factory with an explicit scope.**
   `feature.py::FeatureRecord.select_by_workflow(workflow, *, container)`
   requires the keyword `container=` (a DerivaML, Dataset or DatasetBag),
   so there is no ambient state. It resolves
   `container.list_workflow_executions(workflow)` once, at construction,
   so an unknown workflow fails immediately. `ml.select_by_workflow` was
   removed.
6. **Writes go only through an execution.**
   `execution/execution.py::Execution.add_features` is the only write
   path.
   - It fills in `Execution` on any record that lacks it.
   - It rejects records that mix feature definitions.
   - It stages the rows in the workspace SQLite table
     `execution_state__feature_records`
     (`local_db/manifest_store.py::ManifestStore`).

   When the execution commits, the staged rows go into the same commit
   bag as the output assets
   (`execution/bag_commit.py::_add_staged_feature_rows_to_bag`), and
   asset references are rewritten to the leased asset RIDs (ADR-0011).
   The staged rows are durable, so a crash before commit loses nothing.
   One-off fixes use a short-lived execution so they still get a
   provenance record.
7. **Bulk reads have safety and batching knobs.**
   - `materialize_limit=` makes `feature_values` raise
     `DerivaMLMaterializeLimitExceeded` instead of truncating.
   - `execution_rids=` restricts the read to rows written by the named
     executions.
   - The activity-log finders `find_datasets`, `find_workflows` and
     `find_executions` take a three-state `sort=`
     (`core/sort.py::resolve_sort`):
     - `None` keeps backend order;
     - `True` applies the method's default (`RCT` descending);
     - a callable is a library-only path-builder override. The MCP
       plugin forwards only `True` or `None`.

## Consequences

- Code written against one container runs unchanged on the others,
  offline bags included. A record class obtained from
  `bag.lookup_feature(...).feature_record_class()` can be filled in
  offline and handed to `exe.add_features` later.
- Every feature value in the catalog written through the library has
  an `Execution`. The cost is a few extra lines for ad hoc writes.
- Without a selector, `feature_values` returns every raw record, so a
  target can appear several times.
- `fetch_table_features`, `list_feature_values` and
  `ml.select_by_workflow` were deleted outright, so calling them raises
  `AttributeError`. The spec's raising shims for them were added and
  later removed (#118, #196, #199).
  `tests/integration/feature/test_retired_apis.py` pins that they no longer exist.
- Known deviation (follow-up): `core/mixins/feature.py::FeatureMixin.add_features`
  survives as a stub that raises `DerivaMLException` and points callers
  to `exe.add_features`. That conflicts with the project's no-shim rule;
  either delete it or record it as a deliberate exception.

## History

- Design records:
  [Feature API consistency](../specs/archive/2026-04-22-feature-api-consistency-design.md),
  [Sort, materialize_limit and batch feature_values](../specs/archive/2026-04-27-sort-and-feature-batch.md).
- PRs: informatics-isi-edu/deriva-ml#103 (staged features in the commit
  bag), #118, #196 and #199 (retired-API shims added, then removed),
  #257 (denormalize `selector=`), #261 (key-qualified feature
  identity), #258 and #260 (`Dataset` and
  `DatasetBag` `feature_values` delegate to `Denormalizer`).
- Related: ADR-0011 (commit bag), ADR-0014 (denormalization engine),
  ADR-0016 (element scope).
