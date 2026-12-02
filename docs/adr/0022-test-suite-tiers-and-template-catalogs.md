# ADR-0022: Test suite: two tiers, a local-only server, template-copy catalogs

Date: 2026-12-02
Status: Accepted

## Context

On 2026-12-01 the full suite took 82 minutes against a local deriva-docker
stack, and about 60 of those minutes were catalog setup. About 260 tests
rebuilt the same demo catalog from scratch, at about 10 s each, and most of
them only read it. No CI job ran pytest, so `main` had drifted to 29 failures
or errors against a live catalog, and a docstring indentation error aborted a
bare `uv run pytest`.

Isolation was unreliable. `CatalogManager.reset()` missed vocabulary terms,
asset rows, annotations and Hatrac objects. It swallowed errors, and schema
changes from one test leaked into others, so results depended on test order.
Unit and live tests were not separated: there were three gating conventions,
many modules mixed both kinds, and the documented "unit" command pulled in
live tests. Nothing stopped a `DERIVA_HOST` exported for other work, such as
eye-ai, from pointing a suite that creates and drops catalogs at a shared
server.

Ways to give a test a known catalog, measured on the local stack
(Apple-silicon laptop, Postgres 16; the golden catalog had 7 datasets, 12
subjects, 12 images and 3 features):

| strategy | per catalog | dataset-version snapshots |
|---|---|---|
| Full rebuild through the public API | 21–24 s (13 s of it catalog + schema creation) | work |
| `CatalogManager.reset()` + re-populate | 9–10 s | work, but the state is incomplete |
| deriva-py `clone_catalog()` over HTTP | 15 s | **broken** (409 `SnapshotUnavailable`) |
| `DerivaBackup` → `DerivaRestore` | 17 s | **broken** (409 `SnapshotUnavailable`) |
| Postgres `CREATE DATABASE … TEMPLATE`, new catalog id | **0.7 s** | work |
| Postgres template, same catalog id | 0.25 s | work |

Only the Postgres copy keeps catalog history. HTTP clone and backup/restore
truncate it, so every `Dataset_Version.Snapshot` points at a snaptime the
new catalog lacks, and any test that reads a dataset at a version fails.
Hatrac URLs contain no catalog id, so copies share the source's uploaded
objects. ERMrest only marks a deleted catalog deleted; its database stays on
disk until something drops it. Re-measure the copy cost with
`uv run python -m tests.integration.tools.bench_leases`.

## Decision

1. **Two tiers, by directory.**
   - Every test file lives in `tests/unit/<area>/` (no server) or
     `tests/integration/<area>/`. The root `tests/conftest.py` fails
     collection for a `test_*.py` anywhere else under `tests/`.
   - Every test under `tests/integration/` is marked `integration`
     automatically. No test carries a hand-placed marker or a
     `skipif(not DERIVA_HOST)` gate.
   - The catalog fixtures are defined only in
     `tests/integration/conftest.py`, so a unit test that asks for one fails
     with "fixture not found".
   - The unit tier is `uv run pytest -m "not integration"` (unit tests plus
     the `src/` doctests). `.github/workflows/tests.yml` runs it on every PR
     and every push to `main`. `testpaths` stays `["tests", "src"]`, so a
     bare `uv run pytest` runs both tiers.
   - Mixed modules were split, so each module belongs to exactly one tier.

2. **Tests only reach a local server.** `tests/host_guard.py`, checked in
   `pytest_configure`, accepts `localhost`, a loopback address, or a name
   under the reserved `.localhost` / `.test` suffixes. Anything else aborts
   the run before collection, with no override. The suite is standalone: no
   test connects to eye-ai or to any other shared server. The one test
   helper that cloned deriva-ml from GitHub (`MLCatalog`) was deleted.

3. **Every test gets its own catalog; there is no reset.** Two ground
   states, built through the public API by `tests/integration/ground_states.py`:
   - `empty`: the deriva-ml schema plus the `test-schema` domain schema, with
     the unknown-provenance sentinels and the system vocabulary terms.
   - `demo`: `empty` plus the demo subjects, images, features and nested
     datasets with versions (`deriva_ml.demo_catalog`).

   They are built fresh in every session, the first time a test asks for
   one. Nothing persists between sessions: no dump files, no cached
   templates, no fingerprints that could go stale. A test that needs a clean
   catalog gets a new copy, and copies are deleted at teardown.

4. **The copy is a Postgres template copy with a new catalog id.**
   `tests/integration/server.py` does the following:
   - freezes each built ground state into a session-private template
     database (`dmltest_tpl_<state>_<session>`, with connections disallowed
     so no ERMrest worker blocks later copies);
   - makes each lease a new ERMrest catalog whose database is replaced by a
     `CREATE DATABASE … TEMPLATE` copy, run through `docker exec` into the
     deriva-docker Postgres container (`DERIVA_TEST_PG_CONTAINER`, default
     `deriva-postgres`);
   - rewrites the catalog-level `chaise_config` links (`#<id>/…`) to the
     copy's own id; the rest of the copy is exact.

   It uses a new id rather than the faster same-id swap because a same-id
   swap rewinds the RID sequence and the snaptime under the same
   `(host, catalog_id)`. Client-side caches keyed that way (schema cache,
   bag cache, workspace SQLite) could then serve one test's data to the
   next. If the test process cannot reach Postgres, every lease is built
   through the API instead (13 s for `empty`, 22 s for `demo`) behind the
   same fixtures. `DERIVA_TEST_RESET=auto|template|build` overrides the
   automatic choice.

5. **The suite drops only what it created.**
   - Every test catalog has the registry name `deriva-ml-test` and the
     description `deriva-ml test session <timestamp>_<pid>`.
   - On release, the suite deletes the catalog through ERMrest. With the
     template backend it then drops the catalog's database and registry row
     directly, by explicit name.
   - With the template backend, session start purges leftovers whose
     session is over (the process is gone, or the session is older than 12
     hours): test catalogs and `dmltest_tpl_*` templates. Catalogs of a
     session that is still running are left alone.
   - It never runs `ermrest-registry-purge`. That script's `-a` flag purges
     every catalog but 0, live ones included.
   - Before any of this, the session checks `GET /authn/session` once.
     Without a login, the run exits with the exact login command, instead of
     failing every setup.

6. **The fixture contract.**

   | fixture | scope | what you get |
   |---|---|---|
   | `empty_catalog` / `empty_ml` | function | a fresh copy of `empty` (the lease, or its `DerivaML`); mutate freely |
   | `demo_catalog` | function | a fresh copy of `demo`; `.dataset_description` is the demo hierarchy bound to the copy |
   | `demo_catalog_ro` | module | one `demo` copy shared by a module that only reads it; teardown fails the module if the catalog's snaptime moved |
   | `demo_bag_ro` | module | the demo top dataset downloaded and materialized once per module |

   Every `DerivaML` a fixture builds puts its working and cache directories
   under the test's tmp dir. The ground states always have their data, so
   data-guard skips (`pytest.skip("No images ...")`) are not allowed;
   tests assert the data instead. RIDs come from fixture rows. Unit tests
   that need placeholder RIDs use `tests/helpers/rids.rid(n)`, never a
   hand-written literal.

7. **Offline schema tests use the real schema.**
   `tests/helpers/schemas/demo-catalog-schema.json` is the `demo` ground
   state's schema, written by
   `uv run python -m tests.integration.tools.dump_demo_schema`. Regenerate
   it when the demo schema changes.

## Consequences

- The integration tier takes about 18 minutes in sequence, run in three
  subsets (dataset about 9, execution about 4, the rest about 5). It was
  82 minutes. The unit tier and doctests take about a minute and run in CI
  on every PR. Each area was ported without losing statement coverage,
  except for the retired `DerivaML.add_features` shim's statements (its
  removal is PR #408).
- Of the 29 failures, the 5 `clone_via_bag` / `localize_assets` tests
  remain. They fail on a product bug: the sentinel `File` row's `tag:` URL,
  which exists on every new catalog. That fix is separate product work.
- The template backend needs the tests to run on the machine that hosts the
  deriva-docker Postgres container. Elsewhere the API-build backend works,
  only slower.
- The integration tier runs only on a developer's machine. Running it in CI
  needs upstream deriva-docker work: a slim compose profile and a service
  login (`deriva-credenza-auth-utils service-login`).
- Planned and not done:
  - Parallel runs with `pytest-xdist`. Per-test copies make them safe; the
    controller would build the templates once, before the workers copy.
  - A CLI to bring the deriva-docker stack up and down. The developer
    manages the stack.
  - Per-test snapshots of process state (environment, working directory,
    logger levels, `random`) and a redirected `~/.deriva-ml`. The root
    conftest resets only the multirun singletons. The execution area's
    workflow-script and notebook subprocess tests still write under
    `~/.deriva-ml`.
  - Reorganizing `test_lookup_provenance_unit` into one parametrized
    read-mode matrix, and moving `test_bag_loader_path_builder_refresh`
    upstream to deriva-py.

## History

- Design record:
  [test-suite restructure](../specs/archive/2026-12-01-test-suite-restructure-design.md)
  (findings, timings and the full migration plan).
- Step 1, fixes, host guard and unit CI: PR #399. Step 2, ground states
  and template leases: PR #401.
- Step 3, one area per PR: dataset #402, execution #404, feature #407,
  model #409, core #410, schema #411, catalog #412, experiment #413, the
  remaining areas #414, and the canned schema #415.
- Step 4, deleting `CatalogManager` and the legacy fixtures: PR #416.
- The 5 `clone_via_bag` / `localize_assets` failures (the sentinel
  `File` row): fixed by PR #418, which clones `deriva-ml:File` by reference.
