# ADR-0010: Local execution registry, state machine and connection modes

Date: 2026-12-01
Status: Accepted

## Context

An execution's life spans processes, machines and network conditions:
a script creates it online, a long compute step may run on a laptop with
no connection, and the outputs are committed later, possibly from a
shell (`deriva-ml-upload`) or after a crash. Before 2026-04 local
execution state was found by scanning the working directory, the
status lived in three places (the Python object, a record object and
the catalog row), and two incompatible status vocabularies were in use
(a legacy `Status` enum written to the catalog and a lowercase enum in
the new registry).

The governing principle, adopted with this design: **when ergonomics
conflict with reproducibility, reproducibility wins.** Small amounts of
friction (declaring vocabulary terms, naming a dataset version,
committing outputs at a moment the user chooses) are acceptable when
they produce a catalog record that is unambiguous and reconstructable.

## Decision

1. **The workspace SQLite registry is the authoritative local state.**
   One row per known execution in `execution_state__executions`
   (`execution/state_store.py::ExecutionStateStore`, obtained from
   `local_db/workspace.py::Workspace.execution_state_store`).
   `list_executions`, `find_incomplete_executions` and `gc_executions`
   (`core/mixins/execution.py::ExecutionMixin`) read only SQLite and
   never contact the server; `gc_executions` never touches the catalog.
   Start and stop times live only in SQLite.
2. **Library bookkeeping tables use SQLAlchemy Core.** Hand-written
   `Table` definitions on the shared Workspace engine in `main.db`,
   `execution_state__` name prefix, `with engine.begin()` transactions,
   create-if-absent schema setup, no ORM session and no Alembic. The ORM
   is reserved for catalog mirrors whose columns are discovered at
   runtime.
3. **One state machine owns every status change.**
   `execution/state_machine.py::transition` validates the pair against
   `ALLOWED_TRANSITIONS` (the authoritative graph; the user-facing view
   is in `docs/user-guide/executions.md`), commits SQLite first with
   `sync_pending` set, then in online mode PUTs the catalog row and
   clears `sync_pending` on success. A failed PUT leaves the flag set
   for a later flush; offline mode writes SQLite only.
   `execution/execution.py::Execution.update_status` is the public
   wrapper.
4. **Reconciliation is just-in-time and per execution.**
   `ExecutionMixin.resume_execution` re-hydrates from SQLite and, online,
   runs `flush_pending_sync` (when `sync_pending` is set) then
   `reconcile_with_catalog` for that one execution only.
   `_DISAGREEMENT_RULES` either adopts the catalog state or marks
   SQLite as ahead; an orphaned row, an unrecognized catalog
   `Status`, or a pair outside the table raises
   `DerivaMLStateInconsistency` rather than guessing.
5. **Lifecycle fields are read-through.** `Execution.status`, `error`,
   `start_time` and `stop_time` query SQLite on every access and have no
   setters, so two processes holding the same execution agree.
6. **One status vocabulary, identifier = value = catalog term.**
   `execution/state_store.py::ExecutionStatus` values are the title-case
   terms of the `Execution_Status` vocabulary, so `ExecutionStatus(row
   ["Status"])` parses a catalog row with no translation layer. The
   vocabulary and the FK from `Execution.Status` are specified in
   [schema.md](../reference/schema.md#execution_status). The legacy
   `Status` enum is gone; `tests/unit/execution/test_migration_complete.py` guards it.
7. **No progress-message API.** `update_status(target, *, error=None)`
   records `error` only on `Failed`/`Aborted`; progress chatter goes to
   logging. The catalog `Status_Detail` is projected as the error, else
   the description (`state_machine.py::_catalog_body_for_execution`).
8. **Live record and frozen snapshot are separate types.**
   `execution/execution_record.py::ExecutionRecord` is catalog-backed and
   write-through (returned by `lookup_execution`, `find_executions`);
   `execution/execution_snapshot.py::ExecutionSnapshot` is a frozen
   Pydantic view of a registry row (returned by `list_executions`,
   `find_incomplete_executions`) that works offline. They are not
   merged: one is mutable and live, the other a point-in-time value.
9. **Two connection modes, chosen at construction.**
   `core/connection_mode.py::ConnectionMode` (`DerivaML(mode=...)`).
   `create_execution` is online-only and raises `DerivaMLOfflineError`,
   because the Execution RID is server-assigned; offline work resumes an
   execution created online and commits later, online.
10. **Offline mode runs from a schema cache and a stub catalog.**
    `core/base.py::DerivaML._init_offline` builds the model from
    `core/schema_cache.py::SchemaCache` (`schema-cache.json` in the
    working directory, which must match host and catalog) and sets
    `catalog` to `core/catalog_stub.py::CatalogStub`, whose attribute
    access raises `DerivaMLReadOnlyError`. Hitting the server offline is
    a loud error, not a silent network call.
11. **Online init always uses the live schema.** A fresh online
    construction (`_init_online`) fetches `/schema` through deriva-py,
    which handles freshness with ETags, and rewrites the disk cache;
    online mode never reads the cache back, so the cache is only an
    offline bootstrap. This reverses the original "honour the cache and
    warn on drift" rule, which made users act on drift that deriva-py
    now resolves itself.
12. **Pinning freezes the cache against refresh.**
    `DerivaML.pin_schema` / `unpin_schema` / `pin_status` /
    `diff_schema` (`core/schema_diff.py::SchemaDiff`). While pinned,
    `refresh_schema` raises `DerivaMLSchemaPinned` even with
    `force=True`. `refresh_schema` and `diff_schema` are online-only.
13. **Commit is explicit.** Leaving the `with` block stops the execution
    but never uploads; see ADR-0009 for the single commit method.

## Consequences

- Split-script and crash-recovery workflows need no filesystem scan;
  status writes are rejected by the catalog if they are not vocabulary
  terms.
- SQLite and the catalog can diverge. Only the tabled disagreements
  self-heal; anything else stops with `DerivaMLStateInconsistency` and
  needs a human. Workspace state is not replicated between machines.
- Executions cannot be created offline.
- Known deviations (follow-ups):
  - **Online init drops the pin.** `_init_online` calls
    `SchemaCache.write`, whose payload omits the `"pin"` key, so any
    online `DerivaML(...)` unpins and overwrites the pinned schema.
    Decision 12 holds; the code is the bug.
  - **Pending-rows stubs (resolved, 2026-12).** The read stubs that
    outlived the retired pending-rows tables (ADR-0011) always reported
    zero. They were removed with everything that consumed them: the
    `pending_summary` API on `Execution`, `ExecutionSnapshot` and
    `DerivaML`; `ExecutionSnapshot`'s pending counts; the dead
    `refresh_schema` guard with its `force` parameter and
    `DerivaMLSchemaRefreshBlocked`; and the context-manager exit
    "pending" log.
  - **Status_Detail as progress.** The `Status_Detail` column comment
    in `schema/create_schema.py` calls it a progress indicator, and
    `docs/user-guide/executions.md` ("How to update status during a
    run") passes a positional message with a `Running → Running`
    transition, which raises `TypeError` / `InvalidTransitionError`.
  - **Push not flushed on resume.** A "push" reconciliation marks
    `sync_pending`, but `resume_execution` flushes only before
    reconciling; the push lands with the next transition.
  - **Stale docstrings.** `ConnectionMode` (online "plain-row writes
    reach the catalog", a surface that was never built),
    `execution_snapshot.py` (cites `execution_state__pending_rows`),
    `schema_cache.py` (online drift warning).

## History

- Design records:
  [SQLite execution state](../specs/archive/2026-04-18-sqlite-execution-state-design.md)
  (live parts: §0, §2.1–2.4, §2.5.1, §2.7 registry, §2.12, §2.14),
  [status-enum reconciliation](../specs/archive/2026-04-21-status-enum-reconciliation-design.md),
  [ExecutionRecord/ExecutionSnapshot](../specs/archive/2026-04-22-h3-executionrecord-rename-design.md),
  [offline mode (S4)](../specs/archive/2026-04-21-s4-hygiene-design.md),
  [schema pin](../specs/archive/2026-04-22-schema-pin-design.md).
- PRs: informatics-isi-edu/deriva-ml#52, #54, #57, #58, #60.
- Related: ADR-0009 (commit method), ADR-0011 (output staging; the
  pending-rows/upload-engine half of the SQLite design is superseded).
