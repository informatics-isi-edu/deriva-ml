# Test-suite restructure: tiers, a dedicated test server, and template-based reset

**Status:** draft for review (2026-12-01). Phase 1 (analysis + plan) only; no
test changes yet.
**Scope:** `tests/` in deriva-ml, the shared fixtures in `tests/conftest.py` and
`tests/catalog_manager.py`, and how integration tests reach a Deriva server.

## 1. Summary

- **The full suite takes 82 minutes against a local server, and about 60 of
  those are catalog setup.** About 260 tests rebuild the same demo catalog from
  scratch, at about 10 s each. Most of them only read it.
- **Nothing runs the tests in CI, so `main` has drifted.** There are 29
  failures or errors against a live catalog. Most are tests written before the
  unknown-provenance sentinels, but one is a real product bug:
  `clone_via_bag`/`localize_assets` break on the sentinel `File` row on every
  new catalog. A docstring indentation error also aborts a bare
  `uv run pytest`.
- **Isolation is unreliable.** `CatalogManager.reset()` misses vocabulary terms,
  asset rows, annotations and Hatrac objects. It swallows errors, and its
  state flag never short-circuits. Schema changes from one test leak into
  others, so results depend on test order.
- **Unit and live tests are not separated.** There are three different gating
  conventions, many modules mix both kinds, and the documented "unit" command
  pulls in live tests. There is also a lot of duplication, about 60 tests
  worth deleting outright (§3.4).
- **A Postgres template copy resets a catalog in 0.7 s** with the full golden
  state, history included. Today's table reset takes 9.5 s and a rebuild 22 s.
  HTTP clone (15 s) and backup/restore (17 s) are slower and break
  dataset-version snapshots (§5).
- **Proposal:**
  - Split into `tests/unit` (the default run, about 2.5 min, in CI on every
    PR) and `tests/integration`.
  - Add a test-server plugin that refuses non-allowlisted hosts, checks the
    login once up front, and can bring deriva-docker up.
  - Freeze two ground states (`empty`, `demo`) as template databases, give
    every writing test a fresh copy, and let read-only modules share one copy
    and one downloaded bag.
  - Estimated result: the integration tier drops to roughly 25–30 minutes in
    sequence, about 10 with xdist (§4, §6).

## 2. Inventory

| | count |
|---|---|
| test modules (`tests/**/test_*.py`) | 248 files, 77.5k lines |
| collected items | 3,537 (2,987 tests + 550 doctests in `src/`) |
| run with no catalog | 2,709 |
| need a live catalog (fixture closure contains `catalog_manager`) | 832 |
| carry `@pytest.mark.integration` | 69 |
| gated by `skipif(not DERIVA_HOST)` | ~40 |

Per-test catalog setup cost, from each test's fixture closure:

| setup paid per test | tests |
|---|---|
| none (pure Python) | 2,709 |
| `reset()` only (`test_ml`, `deriva_catalog`, `notebook_test`) | 494 |
| `reset()` + full demo rebuild (`dataset_test`, `catalog_with_datasets`, `materialized_bag_with_feature`, …) | 208 |
| …plus tests that call `reset()` + `ensure_datasets()` by hand (`test_bag_api_coverage` 26, `test_dataset_caching` 10, `test_deterministic_cache` 10, `test_descendant_walk_perf` 5) | ~50 |
| `reset()` + populate (`populated_catalog`) | 28 |
| own catalog / session fixture | ~100 |

So roughly **260 tests rebuild the whole demo catalog** (schema DDL for
features and vocabularies, three executions, Hatrac uploads, nested datasets
with versions) and then usually export the same bag again because each test has
a fresh `cache_dir` under `tmp_path`.

## 3. Findings

### 3.1 Broken on `main` today (no CI runs pytest)

No GitHub workflow runs pytest (`.github/workflows/` has only docs, release and
schema validation). Against a live catalog the suite has **29 failures or
errors** (2 + 4 + 15 + 1 + 5 + 1 across dataset, execution, feature,
experiment, catalog and the top level, plus the doctest collection error).
The first four items below fail even with no catalog:

- `src/deriva_ml/execution/execution.py` — `Execution.add_files` docstring has
  inconsistent indentation; `--doctest-modules` collection of that module fails,
  which aborts a bare `uv run pytest` (testpaths includes `src`). In since
  71df7517 (2026-06-26).
- `tests/integration/dataset/test_client_bag_staging.py` (2 tests) — fake `build_bag` lacks
  the `reachability_concurrency` kwarg added by the perf PRs (#391–#395).
- `tests/test_restructure_assets.py::test_missing_file_skipped` — MagicMock path
  leaks into a real `symlink`.
- `tests/unit/execution/test_workflow_from_catalog.py::test_fresh_workflow_still_derives`
  fails with `DID NOT RAISE` under the documented `DERIVA_ML_ALLOW_DIRTY=true`.
  Its fixture clears the other environment escape hatches but not that one.
- `tests/integration/core/test_file.py::TestFiles` is a setup helper whose `Test*` name
  draws a pytest collection warning on every run. (Its tests live in `TestFile`
  and do run.) It also wrote its file tree to an uncleaned system temp dir
  instead of `tmp_path`.
- `tests/integration/feature/conftest.py:192` (`feature_symmetry_fixture`) asserts exactly
  one workflow after setup, but the catalog now also carries the "Unknown
  Provenance" sentinel workflow, so all 15 `TestFeatureValuesSymmetry` tests
  error at setup against a live catalog.
- `tests/experiment/test_experiment.py::TestExperimentInputsOutputs::test_input_assets_empty`
  expects no input assets, but provenance enforcement now links the
  unknown-provenance `File` sentinel as an explicit Input. Same root cause as the
  previous item: tests written before the sentinels.
- `tests/integration/execution/test_execution.py::TestWorkflow::test_workflow_creation_script`
  and `::test_workflow_creation_notebook` expect zero workflows before creating
  one; the sentinel workflow makes it one. Same root cause.
- `tests/integration/execution/test_provenance_contract.py::test_F4_producerless_artifact_attributes_to_unknown_execution`
  expects `lookup_lineage(...).lineage.execution` to be the sentinel. Since the
  dataset-origin design (#367/#368), a sentinel origin is reported as
  attribution on the root descriptor (`root.producing_execution` is the
  sentinel, `root.origin_recorded` is False), and the sentinel never seeds the
  walk, so `lineage` is `None` by design. This is a stale test, not a backfill
  regression (`test_F4b`, which checks the backfill writes, passes).

**A product bug the unrun integration tier was hiding:** `clone_via_bag` and
`localize_assets` fail on every catalog that carries the unknown-provenance
`File` sentinel, which is now every new catalog. The sentinel row's URL is
`tag:deriva-ml,unknown-provenance:file`. The bag export treats it as a
fetchable asset and HEADs `https://<host>/tag:deriva-ml,unknown-provenance:file`,
which returns 404. Five tests fail on this:
`test_clone_via_bag_integration.py` `::test_clone_via_bag_end_to_end_default_policy`,
`::test_clone_via_bag_rows_only_skips_asset_uploads` and
`::test_clone_via_bag_rid_anchor_scopes_walk`;
`test_localize_integration.py` `::test_localize_assets_same_host_skips_all_as_already_local`
and `::test_localize_assets_dry_run_makes_no_changes`.
This is a separate fix, not part of the test restructure.

### 3.2 Fixture and reset design

- **Every demo-data test rebuilds the demo schema, not just data.**
  `CatalogManager.reset()` drops every domain table not in a hand-written
  `permanent_tables` set, so each `ensure_datasets()` re-creates the
  `SubjectHealth`/`ImageQuality` vocabularies, the `BoundingBox` asset table,
  three feature tables and their associations, re-uploads files, and runs three
  executions.
- **The state flag never short-circuits.** `test_ml` teardown sets
  `state = POPULATED` unconditionally, so every `test_ml` test pays a full
  `reset()` (including dynamic-table drops and history truncation) even after a
  test that wrote nothing. Conversely `notebook_test` writes after `reset()`
  without marking state, so the next `reset()` is skipped.
- **`reset()` is incomplete and silent.** Not cleared: terms added to
  deriva-ml vocabularies (`Workflow_Type`, `Asset_Type`, `Dataset_Type`,
  `Feature_Name`), rows in deriva-ml asset tables (`Execution_Metadata`,
  `Execution_Asset`, `File`), catalog- and table-level annotations, ACLs,
  columns added to deriva-ml tables, Hatrac objects. `_delete_table_data`
  swallows every exception at DEBUG. The `ensure_features` guard checks that
  `Feature_Name` is non-empty — a table `reset()` never clears, so the guard
  cannot fire. The table lists name tables that no longer exist
  (`Workflow_Execution`, `Image_Subject`).
- **Schema mutations leak across tests and make results order-dependent.**
  `test_migrate_dataset_execution_version.py::test_dry_run_makes_no_changes`
  drops `Dataset_Execution.Dataset_Version` from the shared catalog (its own
  comment admits it); only a later test in file order puts it back.
  `Dataset_Subject`/`Dataset_Image` are "permanent" but are created by tests,
  so after the first dataset test they exist for the rest of the session and
  `test_catalog_snapshot_schema_reuse.py:296` never exercises its path in a full
  run. `test_strict_preallocated_rid.py` toggles strict mode on the built-in
  `Execution_Asset` without `finally`.
- **Read-only consumers share nothing.** 64 of 67 `test_denormalize.py` tests
  and all 33 `test_restructure.py` tests never modify the demo datasets
  (`test_restructure` only adds new ones); 49 of the denormalize tests download
  the identical bag. `test_schema_paths`, `test_bag_builder`,
  `test_find_datasets_sort`, most of `test_bag_api_coverage`/`test_download` are
  also read-only. ~155 full rebuilds could become ~6.
- **Order-dependent fixture.** `tests/integration/dataset/test_impact.py` `impact_ml` calls
  `ensure_datasets()` without a reset and its soft-delete tests leave tombstoned
  datasets for the tests that follow.
- **Session fixture on a function-reset catalog.** `feature_symmetry_fixture`
  is session-scoped but sits on the catalog every `test_ml` test wipes.
- **Duplicated/dead infrastructure.** Two `materialized_bag_with_feature`
  definitions (`tests/dataset/conftest.py`, `tests/integration/feature/conftest.py`);
  `ml_dataset_catalog`, `reset_catalog`, `reset_for_test`, `get_clean_ml`,
  `get_populated_ml`, `get_ml_with_datasets`, `test_utils.MLCatalog` have no
  users; `tests/factories.py` is used only by `tests/test_factories.py` (12 live
  tests of otherwise-unused helpers); `tests/integration/` is empty;
  `dest_catalog` is copy-pasted between two catalog modules.

### 3.3 Tier and marker hygiene

- Three live-test gating conventions coexist: `@pytest.mark.integration` (69),
  `skipif(not DERIVA_HOST)` (~40), and nothing (the remaining ~720, which
  silently default to `localhost`). `-m "not integration"` therefore does not
  give a unit-only run.
- CLAUDE.md's "unit tests" command (`tests/local_db/ tests/asset/ tests/model/`)
  actually pulls in ~76 live tests, while ~330 pure tests in `tests/dataset/`
  and most of `tests/execution/` are left out of it.
- Mixed modules (unit + live in one file): `dataset/test_split` (61/36),
  `test_subsample` (8/17), `test_format_b_bag` (14/3),
  `test_describe_denormalized` (7/7), `test_deterministic_cache` (5/10),
  `test_dataset_caching` (3/10), `test_client_bag_staging`,
  `test_estimate_bag_size`, `core/test_connection_mode`, `test_offline_init`,
  `test_schema_pin`, `test_vocabulary`, `asset/test_null_sentinel_processor`,
  `feature/test_features`, and others in `execution/` (§3.6).
- `tests/schema/` live tests hard-code `hostname="localhost"` and each creates
  its own catalog; three of them are read-only and could share
  `schema/conftest.py`'s session catalog.
- When the server rejects the credential, every one of the 832 live tests
  errors individually at setup with a 401 (observed while preparing this plan)
  instead of one clear "not logged in to <host>" message.

### 3.4 Overlap and duplication

**True duplicates — delete:**
- `dataset/test_catalog_dataset_functions.py::test_dataset_creation`,
  `::test_dataset_add_delete` are line-for-line copies of the same-named tests in
  `test_datasets.py` (`test_dataset_spec` ~80%); fold the two unique tests into
  `test_datasets.py` and delete the module.
- ~13 tests inside `dataset/test_denormalize.py` (L1498≡L1364, L1626≡L1205;
  L1106/L1404/L1426 ⊂ L1514; L1124/L1163/L1452 identical calls; L1276/L1440 ⊂
  L1087; L407 ⊂ L454; L1262 ⊂ L34+L1663) and L294/L318 repeat
  `test_schema_paths.py`.
- `dataset/test_split.py` L941/959/972/988 re-check argument validation already
  unit-tested in `test_split_helpers.py`, each paying a catalog reset.
- `dataset/test_dataset_caching.py::TestCacheStatusTransitions` repeats
  `test_bag_cache.py` status tests.
- `dataset/test_restructure.py` L943/L976 are weaker copies of
  `test_bag_feature_values.py::test_feature_values_yields_typed_records`.
- `dataset/test_realworld_patterns.py` L375/L388 (strict xfail, live) pin what
  `local_db/test_denormalizer.py::TestRB08CompositeFKAssertion` pins offline.
- `model/test_catalog.py::TestFindFeaturesDedupSmoke` repeats
  `feature/test_features.py::test_find_features`.
- `feature/test_retired_apis.py` asserts `AttributeError` against a live
  catalog (two of them via a full rebuild + bag download); under the repo's
  no-shims rule these can go, or become `hasattr` checks on the classes.

**Overlapping, distinct paths — merge into one module per area:**
- Bag caching: `test_dataset_caching`, `test_deterministic_cache`, cache parts
  of `test_bag_api_coverage` and `test_download`.
- Restructure unit tests: `tests/test_restructure_assets.py` +
  `dataset/test_restructure_helpers.py`.
- Online→offline round trip: `core/test_connection_mode`,
  `test_offline_init`, `test_offline_mode_smoke` (four tests of one behaviour).
- Live annotation checks: `core/test_catalog_annotations.py` re-asserts navbar
  content already unit-tested in `schema/test_annotations.py`; keep two live
  tests (apply writes; idempotent overwrite).
- Feature add/commit: `feature/test_features::test_add_feature`,
  `::test_add_asset_feature` (on `dataset_test`) vs
  `execution/test_staged_features.py` (lighter fixture).

**`tests/execution/`, `experiment/`, `cli/`, `config/`:**
- Delete `test_asset_role_auto_tag.py` (10 tests, 668 lines of fakes) after
  moving its three unique cases into `test_asset_upload.py::TestUpdateAssetExecutionTable`,
  which tests the same function (`execution.py:1641` is a one-line wrapper).
- `test_upload_public_api.py:71,107` ⊂ `test_commit_lifecycle.py:157,184`;
  `test_status_migration.py:8` ≡ `test_state_store.py:112`;
  `test_execution.py:933-980` ≡ `test_asset_upload.py::TestGetMetadataDescription`;
  `test_provenance_contract.py` B5 ≡ `test_execution_readthrough.py:105`, A4 ⊂
  `test_execution.py:380`.
- `test_lineage_goldens.py` was the gate for the WalkEngine refactor, which has
  landed; its 8 scenarios repeat `test_lookup_lineage_unit.py:955-1115`.
  `test_lookup_lineage_unit.py:1810-1983` (12 tests) test the `_FakeML` helper
  itself.
- "Name is gone" checks that need a catalog or a subprocess:
  `test_execution_registry.py:440` (full reset to run `hasattr`),
  `test_execution_hierarchy.py:13`, `test_upload_cli.py:98/109/120` (three
  subprocesses for removed flags), the retired pending surface
  (`test_state_store.py:241/254/272`, live `test_pending_summary.py:164/179/194`).
- Belongs upstream in deriva-py per the cross-repo rule:
  `test_bag_loader_path_builder_refresh.py` (`hasattr` on a private deriva-py
  method); `test_bag_commit_poc.py` (BagBuilder/Loader proof of concept, now
  covered by `test_commit_lifecycle`).
- Merge candidates: the "creator uploads, consumer downloads" scenario is built
  six times (`test_execution.py:707,733,798`, `test_asset_role_contract.py:206,278`,
  `test_download_asset_overwrite.py:297`); the two-execution chain is rebuilt per
  test in `test_forward_lineage` (6), `test_find_executions_by_dataset` (7),
  `test_lookup_lineage_live`; `test_rid_lease` + `test_rid_lease_retry` (same
  function, two fakes); `test_upload_workdir_layout` into `test_bag_commit_unit`;
  `test_bug_c_live_smoke` + `test_bug_e2_live_smoke` into the commit-paths module.
- `test_lookup_provenance_unit.py` (5.5k lines) is organised by PR history and
  carries ~9 A/B equivalence tests that should be one parametrised mode matrix
  (workers × batched/per-node × prefetch) over shared scenarios; `_canonical` is
  imported from `test_lineage_goldens` 15 times — move shared fakes to a helper
  module.
- Order/ordering bugs: `test_find_workflows_sort.py:65,78` and
  `test_find_executions_sort.py:72,85` assert newest-first by sorting RID
  strings (violates the RID-ordering rule; assert on `RCT`).
- `test_workflow_from_catalog.py:77` fails under the documented
  `DERIVA_ML_ALLOW_DIRTY=true` (its fixture removes other env escape hatches but
  not that one).
- Always-skipping live tests that still pay a reset: `test_execution.py:1417`
  (no Subjects on an empty catalog), `test_forward_lineage.py:85`,
  `test_lookup_lineage_live.py:225` (calls `Dataset._create_dataset_record`,
  which no longer exists), `test_bug_c_live_smoke.py:177`.
- `test_ml` used only as a placeholder or for SQLite/filesystem work (each pays a
  full reset): `test_execution_registry.py` (~10), `test_storage.py` (6),
  `test_upload_cli.py:23,61`, `test_find_executions_by_dataset.py:131,137`,
  `test_rid_lease_idempotency_contract.py`.
- Read-only scenarios rebuilt per test: `test_lookup_provenance_live.py:81`
  `rescan_scenario` (×5), `test_experiment.py:57` `completed_execution` (~20
  tests), `TestExecutionNesting` (11). `test_lookup_lineage_live.py:259` uploads
  250 assets to pin a URL-length bug `test_producers_of_dataset_members.py:135`
  already pins.
- Leaks: `test_run_notebook_cli.py` runs `cli.main()` in-process and leaves
  `DERIVA_ML_NOTEBOOK_PATH` / `DERIVA_ML_ALLOW_DIRTY` set; ambient
  `DERIVA_ML_PROVENANCE_WORKERS` changes provenance-unit behaviour;
  `test_execution.py:863,904` use raw `os.chdir`; subprocess tests write to
  `~/.deriva-ml`.
- Hard-coded RID literals in unit modules: `test_lookup_lineage_unit` (198),
  `test_state_machine` (47), `tests/config` (~90); newer modules already use a
  `_rid(n)` generator.
- Timing-dependent unit tests: the concurrency probes in
  `test_lookup_lineage_unit.py:133,189,901` sleep (≈6 s of the module's 7 s).

**Fine as is:** the `local_db/` denormalize modules (planner rules,
`Denormalizer`, `_denormalize_impl`, selector, grain, feature records each test
their own layer); `test_split_partition_by`; `test_multi_anchor_bag_cache`;
the dataset-version unit/live pair; `clone_via_bag` unit vs integration;
`schema_cache`/`schema_diff`.

### 3.5 Weak tests

- ~50 runtime `pytest.skip(...)` guards on fixture data ("Need at least one
  dataset", "No images in test data", …). The demo data always has those rows,
  so a skip can only mean a broken fixture — which the guard then hides.
  Examples: `test_bag_builder` ×10, `test_restructure` ×13,
  `test_format_b_bag` ×4, `core/test_rid_resolution.py` L33/78/83/97.
- Tests that always skip or are vacuous:
  `dataset/test_denormalize_freshness.py:43` (the demo top dataset has no direct
  Subject members, so it skips every run);
  `local_db/test_paged_fetcher_live.py` (runs on an empty catalog; asserts
  `>= 0` over zero rows).
- Tests that cannot fail: `test_denormalize.py:584`
  (`except (ValueError, Exception): pass` also swallows the assertion),
  L604 (flag never asserted), L634 (never calls denormalize);
  `if col in df.columns:` guards that never hold on the demo data (L1231, L1189,
  L1246, …); `test_restructure.py:895` asserts only `isinstance(result, dict)`;
  `core/test_catalog_annotations.py:174` tautology.
- Hard-coded RID literals (repo rule) in unit tests:
  `test_tf_adapter_logic` (36), `test_validate_dataset_spec_unit` (31),
  `test_target_resolution` (30), `test_validate_execution_configuration_unit`
  (30), `test_torch_adapter_logic` (28), `test_restructure_assets`; and in a live
  test, `test_validate_specs_live:80`.

### 3.6 Leaks outside the test

- `model/test_database.py` constructs `DerivaML` without `working_dir`, writing
  schema caches and bags under `~/.deriva-ml/localhost/<catalog_id>/`; a
  unit-only run created `~/.deriva-ml/test.example.org/`.
- `notebook_test` sets `JUPYTER_PATH` and never restores it.
- `configure_logging` tests restore only the `deriva_ml` logger; levels on
  `hydra`, `deriva`, `bdbag`, `bagit` leak.
- `dataset/test_tf_adapter_logic.py:631/635` reseeds global `random`.
- `tests/test_restructure_assets.py` assigns module attributes directly instead
  of `monkeypatch.setattr`.

### 3.7 Coverage

Measured with `pytest --cov=deriva_ml` per subset, then combined.

| run | statement coverage of `src/deriva_ml` (16,878 statements) |
|---|---|
| unit only (no catalog reachable) | **65 %** (5,825 missed) |
| full suite against localhost | **84 %** (2,774 missed) |

The integration tier adds about 3,050 statements (18 points) that no unit test
reaches.

**Thin even with the full suite:**
- `core/mixins/annotation.py` 27 %. This is the documented `apply_annotations`
  public API (ADR-0007) that the `use-annotation-builders` skill depends on.
- `catalog/clone.py` 26 % and `catalog/localize.py` 34 % (and the localize
  integration tests fail, §3.1).
- `run_model.py` 30 %, `run_notebook.py` 33 %, `execution/find_caller.py` 49 %.
- `dataset/tf_adapter.py` 21 % and `dataset/torch_adapter.py` 22 %:
  `test_tf_adapter_logic.py`/`test_torch_adapter_logic.py` `importorskip` the
  frameworks, which are not dev dependencies, so they never run. Either add an
  optional `ml` dependency group to CI or accept the gap explicitly.
- `cache_tui.py` 14 % and `bump_version.py` 16 % (tooling; low priority).

The core paths are well covered: `core/mixins/execution` 94 %, the provenance
engine 94 %, `bag_builder` 91 %, `dataset/dataset`, `execution/execution` and
`core/base` 88 %. The restructure should hold the 84 % line, not chase it.
Step 3 deletes only tests whose lines another test covers, and the PR for
each area reports coverage before and after.

Modules that only integration tests reach (unit-only coverage < 35 %):
`cache_tui` 14 %, `catalog/localize` 16 %, `execution/provenance_backfill` 17 %,
`demo_catalog` 20 %, `dataset/tf_adapter` 21 %, `schema/create_schema` 21 %,
`dataset/torch_adapter` 22 %, `core/mixins/annotation` 22 %,
`core/mixins/vocabulary` 23 %, `core/mixins/asset` 24 %,
`dataset/bag_builder` 24 %, `dataset/dataset_bag` 25 %, `core/mixins/workflow`
26 %, `catalog/clone` 26 %, `core/mixins/feature` 28 %,
`experiment/experiment` 29 %, `dataset/dataset` 31 %, `execution/execution`
34 %.

## 4. Where the time goes

Full suite against the local deriva-docker stack, one subset per process, run
in sequence (2026-12-01):

| subset | wall clock | result |
|---|---|---|
| `tests/dataset/` | **54 min** | 656 passed, 2 failed, 7 skipped |
| `tests/execution/` | 8.0 min | 910 passed, 4 failed |
| `tests/feature/` | 4.7 min | 80 passed, 15 errors |
| `tests/model/` | 3.5 min | 121 passed |
| `tests/core/` | 2.7 min | 306 passed |
| `tests/catalog/` | 2.6 min | 63 passed, 5 failed |
| `tests/experiment/` | 1.7 min | 31 passed, 1 failed |
| `tests/schema/` | 1.4 min | 49 passed |
| `tests/asset/`, `cli/`, top-level, `local_db/`, `tools/`, `config/`, `src/` doctests | 3.2 min together | 2 failures + doctest collection error |
| **total** | **82 min** | 29 failures or errors (§3.1) |

Without a catalog, the 2,709 pure tests run in about 2.5 minutes.

Where the 82 minutes go, from `--durations`, split by each test's fixture tier:

| fixture tier | tests | setup | test body |
|---|---|---|---|
| full demo rebuild (`dataset_test`, `catalog_with_datasets`, `materialized_bag_with_feature`, …) | 207 | **40.5 min** (median 11.2 s per test) | 4.5 min |
| tests calling `reset()` + `ensure_datasets()` in the body (`test_bag_api_coverage`, caching modules, walk perf) | 59 | 0.5 min | **10.8 min** |
| `reset()` only (`test_ml`, `deriva_catalog`) | 488 | 9.3 min (median 0.6 s) | 9.9 min |
| `populated_catalog` | 28 | 2.1 min | 0.2 min |

So about **60 of the 82 minutes are catalog setup**, most of it rebuilding the
same demo data. The slowest single tests (13–16 s each) are cache and bag API
tests that rebuild the demo data and then export a bag inside the test body.

**Projected after the restructure** (an estimate, to be measured in step 2 of
§7):
- Full-rebuild tiers (about 51 min today) become about 60 per-test copies plus
  about 25 module copies at 0.7 s, plus about 25 module-scoped bag downloads:
  roughly 3 minutes.
- `reset()`-only tests become per-test copies: about 488 × 0.7 s ≈ 5.7 min,
  against 9.3 min today. Tests that only use `test_ml` as a placeholder move
  to the unit tier.
- Duplicate deletions (§3.4) remove a few more minutes of test bodies.
- **Integration tier: roughly 25–30 minutes in sequence**, down from 82.
  Per-test isolation also makes `pytest-xdist` safe, which should bring it to
  about 10 minutes on a laptop, depending on Postgres contention.
- **Unit tier: about 2.5 minutes**, on every PR in CI.

## 5. Rebuild vs. restore

Measured on the local deriva-docker stack (Apple-silicon laptop, Postgres
16.13), three rounds each. The "golden" catalog is today's
`WITH_DATASETS` state: 7 datasets, 12 subjects, 12 images, 3 features, 37 MB
in Postgres. Every restored catalog was checked for matching counts and for a
**dataset-version snapshot read** (`strict_version_snapshot_catalog` plus
`list_dataset_members(version=…)` on the first version of the top dataset).
The benchmark script is `bench_reset.py`. It will be committed under
`tests/integration/tools/` in step 2 of §7, so the numbers can be re-measured.

| strategy | per reset | correct state? | dataset-version snapshots |
|---|---|---|---|
| Full rebuild: `create_ml_catalog` + domain schema + populate + features + datasets | **21.4 – 23.8 s** (catalog + schemas 12.8 – 13.3 s, populate 1.3 – 3.8 s, features 3.6 – 3.8 s, datasets 3.3 – 3.4 s) | yes | yes |
| Today: `CatalogManager.reset()` + `ensure_datasets()` | **9.3 – 10.1 s** (`reset()` 1.3 – 2.6 s, rebuild 6.9 – 8.6 s) | mostly (see §3.2 for what it misses) | yes |
| deriva-py `clone_catalog()` (HTTP) | **14.8 – 15.5 s** | counts match | **broken**: 409 `SnapshotUnavailable` |
| deriva-py `DerivaBackup` (once, 2.3 s, 43 KB bag) → `DerivaRestore` | **16.6 – 17.5 s** | counts match | **broken**: 409 `SnapshotUnavailable` |
| Postgres `CREATE DATABASE … TEMPLATE golden`, **new catalog id** (ERMrest creates and registers an empty catalog, then its database is replaced) | **0.71 – 0.73 s** (2.4 s on the first, cold copy; HTTP create 0.37 s + copy 0.3 s) | yes | yes |
| Postgres template, **same catalog id** (drop and recreate the database in place) | **0.22 – 0.29 s** swap, plus 0.07 – 0.2 s for the first request | yes; rows added beforehand are gone | yes |
| ERMrest alias create / retarget | 0.011 s / 0.016 s | — | — |

What the numbers say:

- **Only the Postgres copy preserves history.** HTTP clone and backup/restore
  both truncate catalog history. Every `Dataset_Version.Snapshot` then points
  at a snaptime the new catalog doesn't have, so any test that reads a dataset
  at a version (bag download, `list_dataset_members(version=)`, provenance,
  version diffs) would fail or need a different code path. They are also
  slower than today's reset, so both are out.
- **A template copy is 13x (new id) to 35x (same id) faster than today's
  reset**, and ~30x faster than a rebuild, with exactly the golden state:
  history, annotations, ACLs, vocab terms, asset rows and all. It needs no
  hand-written table lists, so nothing can drift from `demo_catalog.py`.
- **Most of a rebuild is catalog creation.** `create_ml_catalog` plus the domain
  schema takes 13 s, more than populating, features and datasets together.
  Every test that makes its own catalog today (`tests/schema/`, migration,
  cascade, ACL) pays that 13 s.
- **Freezing the golden template is cheap** (0.29 s): a one-time copy into a
  database with `ALLOW_CONNECTIONS false`, so no ERMrest process holds a
  connection that would block later `TEMPLATE` copies.
- **Alias swapping adds nothing.** It is cheap, but tests construct a new
  `DerivaML` per test anyway, so a stable name buys no speed.
- **Hatrac is unaffected.** Asset URLs are content-addressed
  (`/hatrac/<table>/<md5>.<file>`) and contain no catalog id, so copies share
  the golden's uploaded objects.
- **Deleted catalogs are not freed.** ERMrest only marks a catalog deleted;
  its database stays on disk until `ermrest-registry-purge` runs, and nothing
  schedules that in deriva-docker. This benchmark alone left 11 databases
  (389 MB). The test plugin must drop its own catalogs' databases.

## 6. Proposed design

### 6.1 Two tiers, enforced by directory

```
tests/
  conftest.py          # process hygiene only (see 6.5); no catalog fixtures
  helpers/             # shared fakes and builders: rid() generator, _FakeML,
                       #   _canonical, canned schemas (regenerated, see 7)
  unit/                # never touches the network
    conftest.py        # fails collection if a test requests a server fixture
    core/ model/ asset/ schema/ catalog/ feature/ tools/ config/ cli/
    dataset/           # split, subsample, restructure, bag cache, adapters, validators
    denormalize/       # planner, Denormalizer, _denormalize_impl, selector, grain
    local_db/          # paged fetcher, result cache, workspace, manifests
    execution/         # state machine/store, registry, workflow identity, storage
    upload/            # asset_upload(+auto_tag cases), bag_commit(+workdir), leases
    provenance/        # lineage, closure semantics, one read-mode matrix, html, models
  integration/         # needs a Deriva server; auto-marked `integration`
    conftest.py        # server + catalog fixtures (6.2, 6.3)
    core/ schema/ catalog/ feature/ experiment/
    dataset/           # crud, versions, bag (download/builder/api), bag cache, denormalize e2e
    execution/         # lifecycle (+contract), registry, nesting
    upload/            # commit paths (lifecycle+public api+role contract+bug repros), asset I/O
    provenance/        # contract, find_executions (one shared chain), rescan
```

- `testpaths = ["tests/unit", "src"]`, so a bare `uv run pytest` is the unit
  tier plus doctests: no network, about 2.5 minutes today. The integration tier
  is `uv run pytest tests/integration`.
- `tests/integration/conftest.py` adds the `integration` marker to everything
  under it, and `slow` stays as an opt-in marker for perf probes and the
  250-asset test. Every `skipif(not DERIVA_HOST)` gate and every hand-placed
  `integration` marker is deleted.
- Mixed modules are split in two. Test history is kept with `git mv` plus one
  extraction commit per module.

### 6.2 A dedicated test server

`tests/integration/server.py` is a pytest plugin plus a small CLI
(`uv run python -m tests.integration.server up|down|status|login`).

- **Host selection and safety: the suite is standalone** (Carl, 2026-12-01: no
  test may connect to eye-ai or any shared server). Before step 1, a
  `DERIVA_HOST` exported for other work would have pointed a suite that creates
  and drops catalogs at that server. Step 1 adds `tests/host_guard.py`, checked
  in `pytest_configure`: the host must be `localhost`, a loopback address, or a
  name under the reserved `.localhost` / `.test` suffixes. Anything else aborts
  the run before collection, with no override. The only other network
  dependency in test code, the unused `MLCatalog` helper that `git clone`d
  deriva-ml from GitHub, is deleted.
- **Preflight.** One session-start check of `GET /authn/session` and of
  catalog-create permission. On failure the run exits once with the exact login
  command, instead of 832 setup errors.
- **Stack lifecycle.** `up` runs `docker compose --env-file
  ~/.deriva-docker/env/<env>.env up -d` in `$DERIVA_DOCKER_DIR/deriva`
  (default `~/GitHub/deriva-docker`) and waits until `/ermrest/` answers;
  `down` stops it. deriva-docker hard-codes container names and binds 443, so
  there is one stack per machine. It can be the developer's own localhost
  stack, because tests only ever touch catalogs they created.
- **Ownership and cleanup.** Every catalog the suite creates carries
  `name = "deriva-ml-test"` and a session id in its description. Session start
  deletes stale test catalogs (crash leftovers older than a few hours); it
  never touches any other catalog.
- **Upstream follow-ups (deriva-docker, not this PR).** A slim compose profile
  (postgres, web, rproxy, keycloak, logging, queue; no monitoring, Jupyter, MCP
  or chatbot) and a credenza service client, so CI can log in non-interactively
  with `deriva-credenza-auth-utils service-login`.

### 6.3 Ground states as frozen templates

Two named ground states replace the four `CatalogState` levels:

- **`empty`**: ML schema plus the `test-schema` domain schema, with sentinels
  and the system vocabulary terms.
- **`demo`**: `empty` plus subjects and images, features, and nested datasets
  with versions. Today's `populated` level (28 tests) folds into `demo`, since
  its extra cost is paid only when the template is built.

Each state is built through the public API by one deterministic builder (on top
of `demo_catalog.py`). The builder returns a `DemoManifest` of the RIDs it
created, so tests look data up by name instead of searching and skipping.

**Ground states are built fresh every session, never stored** (Carl,
2026-12-01). At session start the builders create the `empty` and `demo`
catalogs through the public API (about 35 s together). Each is frozen into a
session-private template database (6.4), copies are made from those, and at
session end the templates and every copy are dropped. Nothing persists between
sessions: no `pg_dump` files, no cached template databases, and no fingerprint
logic to go stale. Every run starts from what the current code builds. 35 s
per session is noise against a 25–30 minute tier.

Fixtures:

| fixture | scope | what you get |
|---|---|---|
| `empty_catalog` | function | a fresh copy of `empty`; mutate freely |
| `demo_catalog` | function | a fresh copy of `demo`; mutate freely |
| `demo_catalog_ro` | module | one copy per module, read-only by contract; teardown fails the module if the catalog's snaptime moved |
| `demo_bag_ro` | module | the demo top dataset downloaded and materialized once per module |
| `make_ml` | function | `DerivaML` factory that always sets `working_dir` and `cache_dir` under `tmp_path` |

There is no `reset()`: a test that needs a clean state gets a new copy, and
copies are deleted at teardown. Schema-mutating tests (migration, cascade, ACL)
use `empty_catalog` like everyone else, so their DDL never outlives the test.

### 6.4 Reset backend: Postgres template, a new catalog per lease

**Recommendation:** each `empty_catalog`/`demo_catalog` (function scope) and
each `demo_catalog_ro` (module scope) is a fresh catalog id whose database is
copied from the frozen template, at about 0.7 s. Per test, not per module or
per session, for every test that writes; per module for read-only modules.

- **Why per test:** at 0.7 s a fresh copy costs less than today's `reset()`
  alone (1.3 – 2.6 s), and it removes every isolation bug in §3.2 by
  construction. Module- or session-level sharing is kept only where it saves
  real work: a shared downloaded bag, or a scenario that is expensive to build
  on top of the template (the lineage chain, `completed_execution`).
- **Why a new id rather than the 0.25 s same-id swap:** a same-id swap rewinds
  the RID sequence and the catalog's snaptime, so the next test re-issues RIDs
  the previous test already saw under the same `(host, catalog_id)`. Any
  client-side cache keyed that way (schema cache, bag cache, workspace SQLite)
  could then serve stale data across tests, the kind of silent failure the
  RID rules in CLAUDE.md warn about. A new id avoids this for 0.45 s more.
  Same-id stays available as an opt-in for a hot loop that needs it.
- **Mechanics:**
  1. `POST /ermrest/catalog` (`name="deriva-ml-test"`) creates and registers
     the catalog.
  2. `DROP DATABASE _ermrest_catalog_<id> WITH (FORCE)`, then
     `CREATE DATABASE … TEMPLATE dmltest_tpl_<state>_<session> OWNER ermrest`,
     both via `docker exec <postgres container> psql`.
  3. On release, `DELETE` the catalog through ERMrest, then drop its database
     and registry row directly, since nothing else purges it.
- **Template build, per session:** the normal API builders build the
  catalogs (13 s for `empty`, about 22 s for `demo`). Each is then copied once
  into `dmltest_tpl_<state>_<session>` with `ALLOW_CONNECTIONS false
  IS_TEMPLATE true` (0.3 s), so no ERMrest connection can block later copies.
  The built source catalogs are deleted, and the templates are dropped at
  session end. A stale `dmltest_tpl_*` from a crashed session is dropped the
  next time the plugin starts. Under xdist, the controller builds the templates
  once and workers only copy.
- **Fallback when the test process can't reach Postgres** (a remote host): the
  same fixtures are served by building through the API. `empty_catalog` costs
  13 s, `demo_catalog` 22 s, and mutating demo tests share one copy per module.
  The fixture API is identical, so tests don't care which backend runs. The
  backend is chosen automatically: Postgres template if
  `docker exec $DERIVA_TEST_PG_CONTAINER` (default `deriva-postgres`) works,
  API build otherwise; `DERIVA_TEST_RESET=template|build` overrides.
- **Safety:** the plugin only ever drops databases named
  `_ermrest_catalog_<id>` for ids it created this session, or stale ones whose
  registry `name` is `deriva-ml-test`, and `dmltest_tpl_*` templates it owns.
  It drops them by explicit name. It never calls `ermrest-registry-purge`:
  that script's `-a` flag purges every catalog except 0, live ones included,
  and the script assumes Postgres runs in the same container.

### 6.5 Process hygiene (autouse, root conftest)

Snapshot and restore `os.environ` (covers `JUPYTER_PATH`,
`DERIVA_ML_NOTEBOOK_PATH`, `DERIVA_ML_ALLOW_DIRTY`,
`DERIVA_ML_PROVENANCE_WORKERS`), the working directory, logger levels, and
the global `random` state. Point `HOME`-derived cache defaults (`~/.deriva-ml`)
at a session tmp dir. Keep the existing multirun-singleton reset.
`log_test_boundaries` (print noise) goes.

### 6.6 CI

A new `tests.yml` workflow runs `uv sync` + `uv run pytest` (unit tier and
doctests) on every PR and push to `main`. This alone would have caught every
§3.1 breakage. Running the integration tier in CI needs the upstream slim
stack and service client (6.2); until then, run it locally and in a nightly
self-hosted job.

## 7. Migration plan

Each step is its own PR, and the suite stays green between steps.

1. **Fix what is broken on `main`, and add unit CI.** The doctest indentation,
   the staging fake, the restructure mock, the `ALLOW_DIRTY` fixture gap,
   the `TestFiles` helper, and the five tests written before the provenance
   sentinels (§3.1), plus the `tests.yml` workflow, a host guard (6.2) so no
   test can reach a non-local server, and removal of the unused
   `MLCatalog` helper (the only test code that cloned from GitHub). Small; can
   land first and independently. The `clone_via_bag`/`localize_assets`
   sentinel-URL failure is a product bug and goes to its own PR.
2. **Server plugin and template fixtures.** Add `tests/integration/server.py`,
   the ground-state builders, the template backend and the fixtures in §6.3,
   alongside the old ones. Port one read-only module (`test_denormalize.py`)
   and one mutating module (`test_dataset_version.py`) as the proof, and
   record before/after wall clock.
3. **Move and dedupe, one area per commit.** Create `tests/unit` and
   `tests/integration`, then move each area: `git mv`, split mixed modules,
   apply the §3.4 deletions and merges, swap `test_ml`/`dataset_test` for
   `empty_catalog`/`demo_catalog`/`demo_catalog_ro`, and turn data-guard skips
   into asserts. Regenerate `tests/helpers/schemas/demo-catalog-schema.json` from the
   `demo` template (it predates Observation, ClinicalRecord and the feature
   tables) so schema-only tests can run offline.
   *Progress:* `dataset` is done (one PR per area from here on): 43.6 →
   11.3 min live, 298 integration + 300 unit tests, no statement coverage lost
   (one line restored by hand), 346 newly reached. Interrupted sessions'
   leftovers are now purged by PID at the next session start.
   `execution` is done: 8.1 → 4.9 min (unit + live), 115 integration + 711
   unit tests, every test runs (four always-skipping tests fixed), lineage
   goldens retired, no statement coverage lost (28 restored by hand after a
   line-mapped diff). Deferred: reorganising `test_lookup_provenance_unit`
   into one parametrised read-mode matrix; moving
   `test_bag_loader_path_builder_refresh` upstream to deriva-py.
   `feature` is done: 4.8 → 1.1 min, 41 integration + 42 unit tests; the
   only statements lost are the retired `DerivaML.add_features` shim's
   (its "retired API" test went with the no-shims rule; removing the shim
   itself is a separate product change). `model` is done: 4.1 → 1.7 min,
   51 integration + 69 unit tests, no statement coverage lost (the default
   working-dir branch is now tested with `Path.home()` redirected instead
   of by writing into `~/.deriva-ml`). Known leak, not yet fixed: the
   execution area's workflow-script and notebook subprocess tests still
   write under `~/.deriva-ml`. `core` is done: 2.7 → 2.0 min, 64
   integration + 222 unit tests, no statement coverage lost; the online →
   offline round trip is kept once, the live annotation checks go from 9
   to 2 (the Deriva-ML sub-menu is now pinned in
   `tests/unit/schema/test_annotations.py`), and the strict-mode leak is gone.
   `schema` is done: 1.6 → 0.6 min, 8 integration + 42 unit tests, no
   statement coverage lost; its tests no longer build catalogs of their
   own (read-only consumers share a copy of `empty`, which
   `create_ml_catalog` built this session). `catalog` is done: 2.7 →
   0.9 min, 6 integration + 62 unit tests, one shared destination fixture
   (an `empty` copy plus a schema-only clone of the demo source); the five
   clone/localize tests still fail on the sentinel-URL product bug, now
   in a fraction of the time. `experiment` is done: 1.7 → 0.8 min, 32
   integration tests on one module-scoped scenario, no statement coverage
   lost. The last areas (`asset`, `cli`, `config`, `local_db`, `tools`,
   top level) went in one PR: 3.3 → 1.8 min, 39 integration tests, no
   statement coverage lost; the vacuous paged-fetcher test runs on data,
   the order-dependent migration tests each get a private catalog, and
   the upload-CLI tests turned out not to need a server. Every test now
   lives in `tests/unit/` or `tests/integration/` except
   `tests/test_factories.py`, which step 4 deletes with
   `CatalogManager`. `tests/helpers/schemas/demo-catalog-schema.json` is
   now the `demo` ground state's schema (18 tables it lacked, among them
   Observation, ClinicalRecord and the feature tables), written by
   `tests/integration/tools/dump_demo_schema.py`. Step 3 is done.
4. **Delete the old infrastructure**: `CatalogManager`, `CatalogState`, the
   legacy wrappers, `factories.py`/`test_factories.py` and the dead helpers.
   Update the testing sections of CLAUDE.md and AGENTS.md to the new commands.
   *Progress:* done. `tests/catalog_manager.py`, `tests/factories.py`,
   `tests/test_factories.py`, the unused `tests/test-files/` and every legacy
   fixture are gone. The catalog fixtures moved from the root conftest to
   `tests/integration/conftest.py`, so a unit test cannot request one, and
   collection fails for a `test_*.py` under `tests/` outside the two tiers.
   The root conftest keeps only the host guard, the tier marking and the
   multirun reset.
5. **Optional: parallel integration runs.** With isolated per-test copies,
   `pytest-xdist -n auto` becomes safe; the controller builds the session
   templates once before workers start copying.

Hard-coded RID literals in unit tests (§3.5) are replaced with the `rid()`
generator as each area moves in step 3.
