# Architecture decision records

Each ADR records one decision: the context, what was decided, and what
follows from it. Start here to find out *why* deriva-ml works the way it
does. For *what* the code does, see the contracts in
[`docs/reference/`](../reference/README.md). How ADRs, specs and plans
relate is decided in [ADR-0021](0021-design-documentation-lifecycle.md).

ADRs are never renumbered or deleted: code, tests and other repositories
cite them by number. A later correction is a dated *Amendment* section at
the top of the ADR; a replaced decision is marked *Superseded*.

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-lineage-walks-data-flow-not-orchestration.md) | Lineage walks data-flow parents, not orchestration parents | Accepted; amended 2026-12-01 |
| [0002](0002-validate-not-dryrun-pre-flight.md) | `validate_*` is the metadata-only pre-flight; `dry_run` is the full-path test | Accepted; amended 2026-12-01 |
| [0003](0003-dataset-dev-versioning-model.md) | Dataset dev versioning: every mutation lands on dev; release is the only path to a released version | Accepted; amended 2026-12-01 |
| [0004](0004-dataset-version-uses-pep440.md) | `DatasetVersion` uses PEP 440, not semver | Accepted; amended 2026-12-01 |
| [0005](0005-dev-versioning-delivery-sequence.md) | Dev-versioning delivery in seven sequenced PRs | Historical |
| [0006](0006-bag-oriented-data-movement.md) | Bag-oriented data movement: the bag is the unifying artifact | Accepted; amended 2026-12-01 |
| [0007](0007-annotation-builders-public-api.md) | `deriva_ml.model.annotations` is a public API for `deriva-skills` | Accepted; amended 2026-12-01 |
| [0008](0008-estimate-bag-size-bypasses-bag-pipeline.md) | `Dataset.estimate_bag_size` bypasses `CatalogBagBuilder` | Superseded by ADR-0012 |
| [0009](0009-unified-commit-output-assets.md) | One method to commit execution outputs | Accepted |
| [0010](0010-local-execution-registry-and-state-machine.md) | Local execution registry, state machine and connection modes | Accepted |
| [0011](0011-execution-output-staging-and-commit-bag.md) | Execution outputs: staging, RID leases and the commit bag | Accepted |
| [0012](0012-dataset-bag-reachability-format-and-cache.md) | Dataset bags: client-side reachability, Format-B CSVs and the bag cache | Accepted |
| [0013](0013-catalog-schema-reuse-and-bounded-urls.md) | Catalog access: schema reuse, model-built path builders, bounded URLs | Accepted |
| [0014](0014-local-workspace-and-denormalization-engine.md) | Local workspace and the denormalization engine | Accepted |
| [0015](0015-feature-api-read-surface-and-writes.md) | Feature API: one read surface, writes only through executions | Accepted |
| [0016](0016-fk-reachable-element-scope-and-adapters.md) | Dataset element scope is FK-reachable; framework adapters are bag-only | Accepted |
| [0017](0017-splits-and-subsamples.md) | Splits and subsamples | Accepted |
| [0018](0018-dataset-provenance-edges.md) | Dataset provenance edges: authorship, consumption, `add_files` and directory datasets | Accepted |
| [0019](0019-lineage-walk-and-provenance-closure.md) | Lineage walk and provenance closure | Accepted |
| [0020](0020-workflow-dirty-check-scope.md) | Workflow dirty-check scope | Accepted |
| [0021](0021-design-documentation-lifecycle.md) | Design documentation lifecycle | Accepted |
| [0022](0022-test-suite-tiers-and-template-catalogs.md) | Test suite: two tiers, a local-only server, template-copy catalogs | Accepted |

## By topic

- **Datasets and versions:** 0003, 0004, 0017, 0018
- **Bags and data movement:** 0006, 0012, 0013 (0008 superseded)
- **Executions and outputs:** 0002, 0009, 0010, 0011, 0020
- **Lineage and provenance:** 0001, 0018, 0019, and the contract in
  [`reference/provenance-contract.md`](../reference/provenance-contract.md)
- **Local data, denormalization and features:** 0014, 0015, 0016
- **Public API commitments:** 0007
- **Process:** 0005, 0021
- **Testing:** 0022

Specs for shipped work are archived in
[`docs/specs/archive/`](../specs/archive/README.md); each ADR's History
section links the ones it came from.
