# ADR-0019: Lineage walk and provenance closure

Date: 2026-12-01
Status: Accepted

## Context

ADR-0001 fixed that lineage walks data flow, not orchestration. A chain
of June–September 2026 fixes (consumed versions, member producers, false
cycles, URL overflow, last-writer-as-producer #367) and then
`lookup_provenance` (#383), a transitive closure sharing one engine with
`lookup_lineage`, left the rules only in specs. This ADR states the ones
that hold now.

The feature-value binding definition and the as-of semantics for binding
evidence (ruling 9) are normative in the
[provenance contract](../reference/provenance-contract.md#definitions)
and are not restated here.

## Decision

The walk is `core/mixins/_provenance_engine.py::WalkEngine`. The entry
points are `core/mixins/execution.py::ExecutionMixin.lookup_lineage` and
`ExecutionMixin.lookup_provenance`.

**Lineage walk**

1. **Data flow only** (ADR-0001). An execution's parents are the
   producers of its consumed inputs; `Execution_Execution` is never
   walked.
2. **Consumed datasets are walked at the consumed version.** The parent
   is the author of the `Dataset_Version` row pinned on the
   `Dataset_Execution` edge (`ExecutionMixin._producer_of_dataset` and its
   batched sibling). An unpinned edge resolves to the dataset's origin
   (decision 6) and to its member producers at the live version.
3. **Member-asset producers are parents.** The `Asset_Role="Output"`
   producers of a consumed dataset's member assets, at the consumed
   version, are parents too (`ExecutionMixin._producers_of_dataset_members`).
   They come from a server-side membership join on the version-snapshot
   path builder, with association topology discovered against the same
   snapshot model, so only the dataset RID goes in the URL (ADR-0013).
   Nested-dataset and non-asset members are skipped; tables absent from
   the snapshot contribute nothing.
4. **An execution is never its own parent.** Both the version-producer
   and the member-producers of a consumed dataset are filtered against the
   expanding execution (`WalkEngine.expand_execution`). Without this
   guard, re-versioning a consumed dataset or the `add_files` self-loop
   (ADR-0018) reports a false cycle.
5. **Asset inputs.** The tree shows the first Output producer returned by
   `ExecutionMixin._producers_of_asset`; the closure follows all of them
   (decision 13).
6. **A dataset root's producer is its origin**: the author of the
   first-recorded `Dataset_Version` row, ordered by RCT, then parsed PEP
   440 label (unparseable last), then raw label
   (`core/mixins/execution.py::_version_row_sort_key`). RCT comes first
   because labels need not be monotonic. Later authors appear as
   touchers in the root-only `version_history`
   (`execution/lineage.py::VersionAttribution`); consumed mentions are
   already version-pinned. `origin_recorded` is True for a real,
   non-sentinel origin, False for the sentinel / null / no rows, None for
   non-dataset roots.
7. **The walk seed is not the origin.** Seed candidates are the origin
   (when real and not the sentinel), then the root's member producers at
   the live version in sorted order. The first that expands becomes the
   walk root and the others its extra parents
   (`WalkEngine.run_seed_candidates`). A dataset root's
   `producing_execution` is never overwritten from the walk.
8. **The sentinel never seeds a walk.** The unknown-provenance Execution
   sentinel is matched by RID equality
   (`ExecutionMixin._sentinel_execution_rid_or_none`, non-raising,
   positive result cached). It never seeds a dataset-root walk and is
   removed from that root's member producers; seeding from it would
   claim it consumed what those producers made. Mid-walk, lineage still
   expands it as an ordinary node (byte-compatibility); the closure
   never expands it and records a `sentinel_origin` gap.
9. **Bounds.** `depth=None` walks to the end, `0` returns only the
   producer node, `N` walks N levels and sets `depth_capped` if parents
   remain. `max_executions` (default 500) caps expansions and sets
   `walked_complete=False`. A node reached twice is a diamond
   (`already_shown`, not re-expanded); only an execution on its own
   active path sets `cycle_detected`. A root with no producer returns a
   valid result with `lineage=None`; Workflow RIDs raise.

**Provenance closure (design rulings 1–8)**

10. **Capture, not mining.** Only schema-recorded facts become arcs;
    Hydra `key=RID` inference stays a downstream heuristic.
11. **Legacy is history.** Holes in pre-contract data surface as typed
    gaps (`execution/provenance.py::GapKind`, 12 kinds) and are never
    compensated for.
12. **Arcs are an unordered typology** (`ArcKind`: `root`, `consumption`,
    `version_authorship`, `member_binding`, `member_production`). Each
    closure execution records every arc that put it there, and no arc is
    "strongest". `member_production` (ruling 7) marks a mid-walk producer
    of a consumed dataset's member assets. A closure seeds from every
    root-arc execution, not one candidate.
13. **One engine, two frontends.** `TreeBuilder` (lineage) and
    `ClosureBuilder` (closure) consume `WalkEngine`; neither frontend
    calls the other. `lookup_lineage`'s output is byte-identical to the
    pre-engine walk, pinned by `tests/execution/test_lineage_goldens.py`.
    The closure follows every asset Output producer and reports more than
    one as `multiple_asset_producers`.
14. **No ancestry** (ruling 8). `Dataset_Dataset` containment is
    structure, not causation; the closure never walks dataset parents. A
    parent dataset enters only when some execution consumed it.
    `list_dataset_parents` remains the structural query.
15. **Authorship is bounded at the walked version**: for `D@vN`, authors
    of rows up to vN (RCT-primary order), read at vN's snapshot.
16. **Unpinned inputs are quarantined**: an `unpinned_input` gap and no
    `version_authorship` or `member_binding` arc for that edge.
17. **Two budgets.** `max_executions` (`>= 1`, strictly typed) and an
    internal dataset-version budget of `4 × max_executions`. Hitting
    either sets `cap_hit` and clears `traversal_complete`.
    `traversal_complete` is not a claim of gap-freedom, which is
    `not closure.gaps`.
18. **Arc gating and vocabularies.** `arcs=` lets a caller skip legs,
    most usefully `member_binding`, whose scans dominate the cost. Closed
    vocabularies that deriva-ml defines (`ArcKind`, `GapKind`, `RootType`)
    are `StrEnum`; values sourced from the catalog stay `str`.

## Consequences

- A dataset's origin can honestly read as unrecorded; it is never
  replaced by a later writer.
- `version_history` and the `version_authorship` arc read
  `Dataset_Version.Execution` per row. ADR-0003 lets dev mutations and
  `release()` overwrite it, so both can be lossy (open question C2).
- Known deviations (follow-ups):
  - In lineage mode the first producer of an asset input is added
    without the self guard, so a self-consumed asset reports a false
    cycle.
  - `execution/provenance_audit.py::audit_provenance` picks a dataset's
    "current" version with a nested `_semver_key` that int-splits labels.
    Dev labels sort lowest, so it checks the highest released row's
    producer: neither the origin defined here nor
    `Dataset.current_version` (ADR-0004). Its comment still calls this
    the producer lineage reports.
  - The contract says lineage "terminates" at the sentinel; dataset roots
    fall back to member producers (decisions 7–8). Fix after PR #399.
  - `LineageResult.walked_complete`'s docstring says a depth cap clears
    it; only the execution cap does (depth sets `depth_capped`).

## History

- Design records: [get_lineage](../specs/archive/2026-05-03-get-lineage-design.md),
  [member assets](../specs/archive/2026-06-26-lineage-member-asset-traversal-design.md),
  [consumed version](../specs/archive/2026-06-26-lineage-consumed-version-fix-design.md),
  [membership join](../specs/archive/2026-06-27-lineage-member-producer-membership-join-design.md),
  [version-producer guard](../specs/archive/2026-06-27-lineage-perf-and-version-producer-guard-design.md),
  [dataset origin](../specs/archive/2026-08-30-dataset-origin-lineage-design.md),
  [lookup_provenance](../specs/archive/2026-08-31-lookup-provenance-design.md)
- PRs: informatics-isi-edu/deriva-ml#296, #366, #368, #369, #374, #388,
  #390, #392, #393, #395; merge commits 0a83b22b, b0d5d6cb, 791978e6,
  9b5f0db5.
- Amends: ADR-0001.
