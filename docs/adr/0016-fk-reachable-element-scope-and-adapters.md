# ADR-0016: Dataset element scope is FK-reachable; framework adapters are bag-only

Date: 2026-12-01
Status: Accepted

## Context

Datasets are often populated "upstream". Their members are `Subject`s,
and the `Image`s used for training hang off those subjects through an FK
chain such as `Subject → Observation → Image`. None of those images is a
direct member. In June 2026, three readers answered "which images are in
this dataset?" differently:

- `restructure_assets` walked every FK path and found the images.
- The PyTorch and TensorFlow adapters read direct members only and
  returned nothing.
- `feature_values` and `get_denormalized_*` returned zero labels,
  because the planner preferred the (empty) `Dataset_Image` membership
  route and dropped the FK route.

Every eye-ai training dataset is subject-partitioned, so the adapters
were unusable there. (Diagnosed on eye-ai catalogs during the 2026-06-16
fixes.)

The PyTorch/TensorFlow adapters were designed in April 2026. Their design
choices sit next to the scope rule because each adapter calls both
element enumeration and `feature_values`.

## Decision

1. **A dataset's elements are its FK-reachable rows.** A row of table T
   belongs to dataset D if any FK path `Dataset → … → T` reaches it from
   D or a nested dataset of D. Direct membership is one such path.
2. **One enumeration core.** `DatasetBag._dataset_table_view` builds the
   UNION over every path. `dataset/target_resolution.py::resolve_reachable_rows`
   wraps it and is the single source of element reachability.
   - `dataset/restructure.py::_get_reachable_assets` is a thin wrapper
     over it.
   - The adapters call
     `dataset/target_resolution.py::resolve_element_rids`. It projects
     RIDs and deduplicates them in order, because a UNION can return the
     same RID through two paths, which would make an adapter yield the
     same sample twice.
3. **Adapters may opt out; denormalize and `feature_values` may not.**
   `DatasetBag.as_torch_dataset` and `DatasetBag.as_tf_dataset` take
   `reachable=True`, and `reachable=False` restores direct-members-only
   enumeration. The denormalize planner always unions the membership and
   FK-reachable routes, and `feature_values` has no `reachable=` switch.
   A per-call opt-out there would bring back the inconsistency this
   decision removes. The exact rule, including the refinement that only
   the `row_per` table's routes drive rows (#323), is stated in
   [reference/denormalization.md](../reference/denormalization.md#fk-reachable-scoping).
4. **Adapters are bag-only.** `as_torch_dataset` and `as_tf_dataset`
   exist only on `DatasetBag`, with no `Dataset` variant. Reading from a
   live catalog would put network I/O, credential lifetime and retries
   on the `__getitem__` hot path. The supported workflow is: download a
   bag, then train.
5. **Labels come from features, and the user owns encoding.**
   `dataset/target_resolution.py::_resolve_targets` reads labels through
   `bag.feature_values`. The library never builds or stores a
   class-to-index table. The caller's `target_transform` turns the
   `FeatureRecord` (or a dict or list of them) into a model target. This
   keeps train and test encoders from silently diverging.
6. **Frameworks are optional extras, imported lazily.** `torch` and
   `tensorflow` are imported inside
   `dataset/torch_adapter.py::build_torch_dataset` and
   `dataset/tf_adapter.py::build_tf_dataset`. A missing framework raises
   `ImportError` with an install hint. They install as the
   `deriva-ml[torch]` and `deriva-ml[tf]` extras. Neither framework is
   imported when the library is imported.
7. **One target vocabulary.** `as_torch_dataset`, `as_tf_dataset` and
   `DatasetBag.restructure_assets` share the `targets`,
   `target_transform` and `missing` parameters. The defaults differ on
   purpose: `missing="error"` for the adapters, `missing="unknown"` for
   `restructure_assets`, which keeps its `Unknown/` directory behaviour.

## Consequences

- Every bag-side reader (adapters, `restructure_assets`,
  `feature_values`, `get_denormalized_*`) agrees on what is in a
  dataset. On a dataset with no FK indirection, the reachable set equals
  the direct-member set, so nothing changed there.
- On an upstream-partitioned dataset, results can include rows that
  were never added as members. Callers who want only direct members use
  `reachable=False` on the adapters, or scope the dataset differently.
- Live-catalog adapters remain a named follow-up, not a supported path.

## History

- Design records:
  [PyTorch/TensorFlow adapter](../specs/archive/2026-04-24-torch-dataset-adapter-design.md),
  [Adapters enumerate FK-reachable elements](../specs/archive/2026-06-16-adapter-fk-reachable-elements-design.md),
  [Denormalize planner unions FK-reachable paths](../specs/archive/2026-06-16-denormalize-fk-reachable-paths-design.md).
- PRs: informatics-isi-edu/deriva-ml#167 and #169 (adapter asset paths
  and RIDs), #316 (adapter enumeration), #318 (planner route union),
  #323 (only the `row_per` table's routes drive rows), #363
  (`global_shuffle=`).
- Related: ADR-0014 (denormalization engine), ADR-0015 (feature API).
