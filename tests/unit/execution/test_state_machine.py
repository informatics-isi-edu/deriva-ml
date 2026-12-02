"""Tests for the execution state machine."""

from __future__ import annotations

import pytest

from deriva_ml.execution.state_machine import (
    ALLOWED_TRANSITIONS,
    InvalidTransitionError,
    validate_transition,
)
from deriva_ml.execution.state_store import ExecutionStatus
from tests.helpers.rids import rid as _rid

_EXE_A = _rid(1)
_EXE_CRASH = _rid(2)
_EXE_NEW = _rid(3)
_WFL_1 = _rid(4, prefix="3")


def test_allowed_transitions_cover_all_happy_paths():
    # created → running → stopped → pending_upload → uploaded
    assert (ExecutionStatus.Created, ExecutionStatus.Running) in ALLOWED_TRANSITIONS
    assert (ExecutionStatus.Running, ExecutionStatus.Stopped) in ALLOWED_TRANSITIONS
    assert (ExecutionStatus.Stopped, ExecutionStatus.Pending_Upload) in ALLOWED_TRANSITIONS
    assert (ExecutionStatus.Pending_Upload, ExecutionStatus.Uploaded) in ALLOWED_TRANSITIONS


def test_allowed_transitions_cover_failure_paths():
    assert (ExecutionStatus.Running, ExecutionStatus.Failed) in ALLOWED_TRANSITIONS
    assert (ExecutionStatus.Pending_Upload, ExecutionStatus.Failed) in ALLOWED_TRANSITIONS


def test_allowed_transitions_cover_abort():
    # Abort legal from created, running, stopped, failed
    for start in [ExecutionStatus.Created, ExecutionStatus.Running, ExecutionStatus.Stopped, ExecutionStatus.Failed]:
        assert (start, ExecutionStatus.Aborted) in ALLOWED_TRANSITIONS


def test_retry_from_failed_back_to_pending_upload():
    # retry_failed → pending_upload is legal (upload retry path)
    assert (ExecutionStatus.Failed, ExecutionStatus.Pending_Upload) in ALLOWED_TRANSITIONS


def test_hard_crash_recovery_running_to_pending_upload():
    """Hard-crash recovery: Running → Pending_Upload must be legal.

    Scenario: a process running an execution is SIGKILL'd (or OOM'd, or the
    host loses power) while still in ``Running``. ``__exit__`` never runs,
    so the status stays ``Running`` in both SQLite and the catalog. On a
    fresh process the user calls::

        exe = ml.resume_execution(rid)
        exe.update_status(ExecutionStatus.Pending_Upload)
        exe.commit_output_assets()

    Marking the execution ``Failed`` first — which used to be the only
    legal path forward — would pollute the audit trail with a spurious
    failure marker. The direct ``Running → Pending_Upload`` edge documents
    "my process died before it could mark itself done; please advance the
    state and upload what I staged."
    """
    assert (ExecutionStatus.Running, ExecutionStatus.Pending_Upload) in ALLOWED_TRANSITIONS


def test_validate_transition_accepts_allowed():
    validate_transition(
        current=ExecutionStatus.Running,
        target=ExecutionStatus.Stopped,
    )  # must not raise


def test_validate_transition_rejects_disallowed():
    with pytest.raises(InvalidTransitionError) as exc:
        validate_transition(
            current=ExecutionStatus.Uploaded,
            target=ExecutionStatus.Running,  # can't go back to running
        )
    msg = str(exc.value)
    assert "Uploaded" in msg
    assert "Running" in msg


def test_invalid_transition_error_is_deriva_ml_exception():
    from deriva_ml.core.exceptions import DerivaMLException

    assert issubclass(InvalidTransitionError, DerivaMLException)


def test_transition_writes_sqlite(tmp_path):
    from datetime import datetime, timezone

    from sqlalchemy import create_engine

    from deriva_ml.core.connection_mode import ConnectionMode
    from deriva_ml.execution.state_machine import transition
    from deriva_ml.execution.state_store import (
        ExecutionStateStore,
        ExecutionStatus,
    )

    eng = create_engine(f"sqlite:///{tmp_path}/t.db")
    store = ExecutionStateStore(engine=eng)
    store.ensure_schema()
    now = datetime.now(timezone.utc)
    store.insert_execution(
        rid=_EXE_A,
        workflow_rid=None,
        description=None,
        config_json="{}",
        status=ExecutionStatus.Created,
        mode=ConnectionMode.offline,
        working_dir_rel=f"execution/{_EXE_A}",
        created_at=now,
        last_activity=now,
    )

    # Offline mode: no catalog argument, no sync attempt.
    transition(
        store=store,
        catalog=None,  # offline → skip catalog sync
        execution_rid=_EXE_A,
        current=ExecutionStatus.Created,
        target=ExecutionStatus.Running,
        mode=ConnectionMode.offline,
        extra_fields={"start_time": now},
    )

    row = store.get_execution(_EXE_A)
    assert row["status"] == "Running"
    assert row["start_time"] is not None
    # Offline transitions always set sync_pending=True.
    assert row["sync_pending"] is True


def test_transition_rejects_invalid(tmp_path):
    from datetime import datetime, timezone

    from sqlalchemy import create_engine

    from deriva_ml.core.connection_mode import ConnectionMode
    from deriva_ml.execution.state_machine import (
        InvalidTransitionError,
        transition,
    )
    from deriva_ml.execution.state_store import (
        ExecutionStateStore,
        ExecutionStatus,
    )

    eng = create_engine(f"sqlite:///{tmp_path}/t.db")
    store = ExecutionStateStore(engine=eng)
    store.ensure_schema()
    now = datetime.now(timezone.utc)
    store.insert_execution(
        rid=_EXE_A,
        workflow_rid=None,
        description=None,
        config_json="{}",
        status=ExecutionStatus.Uploaded,
        mode=ConnectionMode.offline,
        working_dir_rel=f"execution/{_EXE_A}",
        created_at=now,
        last_activity=now,
    )

    with pytest.raises(InvalidTransitionError):
        transition(
            store=store,
            catalog=None,
            execution_rid=_EXE_A,
            current=ExecutionStatus.Uploaded,
            target=ExecutionStatus.Running,
            mode=ConnectionMode.offline,
        )


def test_transition_running_to_pending_upload_on_crash_recovery(tmp_path):
    """Hard-crash recovery path writes SQLite and marks sync_pending."""
    from datetime import datetime, timezone

    from sqlalchemy import create_engine

    from deriva_ml.core.connection_mode import ConnectionMode
    from deriva_ml.execution.state_machine import transition
    from deriva_ml.execution.state_store import (
        ExecutionStateStore,
        ExecutionStatus,
    )

    eng = create_engine(f"sqlite:///{tmp_path}/t.db")
    store = ExecutionStateStore(engine=eng)
    store.ensure_schema()
    now = datetime.now(timezone.utc)
    # Simulate what the state store looks like after a hard crash:
    # status = Running, sync_pending = False (last catalog sync was the
    # Created → Running transition that the crashed process completed
    # before dying).
    store.insert_execution(
        rid=_EXE_CRASH,
        workflow_rid=None,
        description=None,
        config_json="{}",
        status=ExecutionStatus.Running,
        mode=ConnectionMode.offline,
        working_dir_rel=f"execution/{_EXE_CRASH}",
        created_at=now,
        last_activity=now,
    )

    transition(
        store=store,
        catalog=None,
        execution_rid=_EXE_CRASH,
        current=ExecutionStatus.Running,
        target=ExecutionStatus.Pending_Upload,
        mode=ConnectionMode.offline,
    )

    row = store.get_execution(_EXE_CRASH)
    assert row["status"] == "Pending_Upload"
    assert row["sync_pending"] is True


class _MockTable:
    """Records update() calls for assertion."""

    def __init__(self, owner: "_MockCatalog"):
        self._owner = owner

    def update(self, body):
        if self._owner.put_should_fail:
            raise RuntimeError("simulated network failure")
        # Record in the same shape the old put-based code used so existing
        # assertions on body[0]["RID"] / body[0]["Status"] keep working.
        self._owner.put_calls.append({"path": "Execution.update", "json": body})


class _MockTablesContainer:
    def __init__(self, owner: "_MockCatalog"):
        self._owner = owner

    def __getitem__(self, name):
        return _MockTable(self._owner)


class _MockSchema:
    def __init__(self, owner: "_MockCatalog"):
        self._owner = owner
        self.tables = _MockTablesContainer(owner)


class _MockSchemas:
    def __init__(self, owner: "_MockCatalog"):
        self._owner = owner

    def __getitem__(self, name):
        return _MockSchema(self._owner)


class _MockPathBuilder:
    def __init__(self, owner: "_MockCatalog"):
        self.schemas = _MockSchemas(owner)


class _MockCatalog:
    """Minimal mock for ErmrestCatalog exposing what transition() uses.

    Records both raw `put` calls and pathBuilder `update` calls in
    `put_calls` for backward-compat with existing assertions.
    """

    def __init__(self, *, put_should_fail: bool = False):
        self.put_should_fail = put_should_fail
        self.put_calls: list[dict] = []

    def put(self, path: str, json: object = None, **_kw):
        if self.put_should_fail:
            raise RuntimeError("simulated network failure")
        self.put_calls.append({"path": path, "json": json})
        return None

    def getPathBuilder(self):
        return _MockPathBuilder(self)


def test_online_transition_syncs_catalog(tmp_path):
    from datetime import datetime, timezone

    from sqlalchemy import create_engine

    from deriva_ml.core.connection_mode import ConnectionMode
    from deriva_ml.execution.state_machine import transition
    from deriva_ml.execution.state_store import (
        ExecutionStateStore,
        ExecutionStatus,
    )

    eng = create_engine(f"sqlite:///{tmp_path}/t.db")
    store = ExecutionStateStore(engine=eng)
    store.ensure_schema()
    now = datetime.now(timezone.utc)
    store.insert_execution(
        rid=_EXE_A,
        workflow_rid=None,
        description=None,
        config_json="{}",
        status=ExecutionStatus.Created,
        mode=ConnectionMode.online,
        working_dir_rel=f"execution/{_EXE_A}",
        created_at=now,
        last_activity=now,
    )

    cat = _MockCatalog()
    transition(
        store=store,
        catalog=cat,
        execution_rid=_EXE_A,
        current=ExecutionStatus.Created,
        target=ExecutionStatus.Running,
        mode=ConnectionMode.online,
        extra_fields={"start_time": now},
    )

    row = store.get_execution(_EXE_A)
    assert row["status"] == "Running"
    # Online: sync succeeded, no pending flag.
    assert row["sync_pending"] is False
    # Catalog was put-updated.
    assert len(cat.put_calls) == 1
    body = cat.put_calls[0]["json"]
    assert isinstance(body, list) and len(body) == 1
    assert body[0]["RID"] == _EXE_A
    assert body[0]["Status"] == "Running"


def test_online_transition_soft_fails_on_catalog_error(tmp_path):
    from datetime import datetime, timezone

    from sqlalchemy import create_engine

    from deriva_ml.core.connection_mode import ConnectionMode
    from deriva_ml.execution.state_machine import transition
    from deriva_ml.execution.state_store import (
        ExecutionStateStore,
        ExecutionStatus,
    )

    eng = create_engine(f"sqlite:///{tmp_path}/t.db")
    store = ExecutionStateStore(engine=eng)
    store.ensure_schema()
    now = datetime.now(timezone.utc)
    store.insert_execution(
        rid=_EXE_A,
        workflow_rid=None,
        description=None,
        config_json="{}",
        status=ExecutionStatus.Created,
        mode=ConnectionMode.online,
        working_dir_rel=f"execution/{_EXE_A}",
        created_at=now,
        last_activity=now,
    )

    cat = _MockCatalog(put_should_fail=True)
    # SQLite transition must still succeed; the catalog failure is
    # soft — user gets sync_pending=True for the next pass to flush.
    transition(
        store=store,
        catalog=cat,
        execution_rid=_EXE_A,
        current=ExecutionStatus.Created,
        target=ExecutionStatus.Running,
        mode=ConnectionMode.online,
    )

    row = store.get_execution(_EXE_A)
    assert row["status"] == "Running"
    assert row["sync_pending"] is True


def test_flush_pending_sync_pushes_catalog(tmp_path):
    from datetime import datetime, timezone

    from sqlalchemy import create_engine

    from deriva_ml.core.connection_mode import ConnectionMode
    from deriva_ml.execution.state_machine import flush_pending_sync, transition
    from deriva_ml.execution.state_store import (
        ExecutionStateStore,
        ExecutionStatus,
    )

    eng = create_engine(f"sqlite:///{tmp_path}/t.db")
    store = ExecutionStateStore(engine=eng)
    store.ensure_schema()
    now = datetime.now(timezone.utc)
    store.insert_execution(
        rid=_EXE_A,
        workflow_rid=None,
        description=None,
        config_json="{}",
        status=ExecutionStatus.Created,
        mode=ConnectionMode.offline,
        working_dir_rel=f"execution/{_EXE_A}",
        created_at=now,
        last_activity=now,
    )
    # Do an offline transition: SQLite has sync_pending=True.
    transition(
        store=store,
        catalog=None,
        execution_rid=_EXE_A,
        current=ExecutionStatus.Created,
        target=ExecutionStatus.Running,
        mode=ConnectionMode.offline,
    )
    assert store.get_execution(_EXE_A)["sync_pending"] is True

    # Now flush it against a live (mock) catalog.
    cat = _MockCatalog()
    flush_pending_sync(store=store, catalog=cat, execution_rid=_EXE_A)

    assert store.get_execution(_EXE_A)["sync_pending"] is False
    assert len(cat.put_calls) == 1


def test_flush_pending_sync_noop_when_not_pending(tmp_path):
    from datetime import datetime, timezone

    from sqlalchemy import create_engine

    from deriva_ml.core.connection_mode import ConnectionMode
    from deriva_ml.execution.state_machine import flush_pending_sync
    from deriva_ml.execution.state_store import (
        ExecutionStateStore,
        ExecutionStatus,
    )

    eng = create_engine(f"sqlite:///{tmp_path}/t.db")
    store = ExecutionStateStore(engine=eng)
    store.ensure_schema()
    now = datetime.now(timezone.utc)
    store.insert_execution(
        rid=_EXE_A,
        workflow_rid=None,
        description=None,
        config_json="{}",
        status=ExecutionStatus.Stopped,
        mode=ConnectionMode.online,
        working_dir_rel=f"execution/{_EXE_A}",
        created_at=now,
        last_activity=now,
        sync_pending=False,
    )

    cat = _MockCatalog()
    flush_pending_sync(store=store, catalog=cat, execution_rid=_EXE_A)
    assert len(cat.put_calls) == 0


class _MockColumn:
    """Stand-in for a datapath column reference (e.g. ``table.RID``).

    The production code writes ``table.filter(table.RID == rid)`` —
    the mock ignores the criterion, so the column just needs to
    support ``==`` (and return any sentinel object that the parent
    filter call can swallow).
    """

    def __eq__(self, _other):
        return self  # criterion is ignored by the mock filter

    def __hash__(self):
        return id(self)


class _MockFetchableFilter:
    """Filter handle that returns a canned row list from `.entities().fetch()`.

    Mirrors the datapath shape used by ``reconcile_with_catalog`` after
    the Phase 3 §2.2 swap (raw URL GET → datapath filter/fetch).
    """

    def __init__(self, owner: "_MockCatalogWithGet"):
        self._owner = owner
        # Expose ``.RID`` so the production-code expression
        # ``table.filter(table.RID == rid)`` doesn't AttributeError.
        self.RID = _MockColumn()

    def filter(self, _criterion):
        return self

    def entities(self):
        return self

    def fetch(self):
        if self._owner._get_row == "raise":
            raise RuntimeError("simulated 500")
        return [self._owner._get_row] if self._owner._get_row is not None else []


class _MockTablesContainerWithFetch(_MockTablesContainer):
    """Tables container whose `Execution` slot supports filter/fetch."""

    def __init__(self, owner: "_MockCatalogWithGet"):
        super().__init__(owner)
        self._owner = owner

    def __getitem__(self, name):
        # Defer to the parent for non-Execution tables (kept for the
        # transition-side update() shape).
        if name == "Execution":
            return _MockFetchableFilter(self._owner)
        return super().__getitem__(name)


class _MockSchemaWithFetch(_MockSchema):
    def __init__(self, owner: "_MockCatalogWithGet"):
        super().__init__(owner)
        self.tables = _MockTablesContainerWithFetch(owner)


class _MockSchemasWithFetch(_MockSchemas):
    def __getitem__(self, name):
        return _MockSchemaWithFetch(self._owner)


class _MockPathBuilderWithFetch(_MockPathBuilder):
    def __init__(self, owner: "_MockCatalogWithGet"):
        self.schemas = _MockSchemasWithFetch(owner)


class _MockCatalogWithGet(_MockCatalog):
    """Extends the mock with a configurable GET response.

    After the Phase 3 §2.2 cleanup, ``reconcile_with_catalog`` reads
    rows via the datapath API instead of a raw URL GET; this mock
    routes the canned row through ``pb.schemas[...].tables["Execution"]
    .filter(...).entities().fetch()``.
    """

    def __init__(self, *, get_row: dict | None | str = None, **kw):
        super().__init__(**kw)
        # get_row: dict = returned row, None = 404/no row, "raise" = raise
        self._get_row = get_row

    def getPathBuilder(self):
        return _MockPathBuilderWithFetch(self)


def test_reconcile_no_disagreement(tmp_path):
    from datetime import datetime, timezone

    from sqlalchemy import create_engine

    from deriva_ml.core.connection_mode import ConnectionMode
    from deriva_ml.execution.state_machine import reconcile_with_catalog
    from deriva_ml.execution.state_store import (
        ExecutionStateStore,
        ExecutionStatus,
    )

    eng = create_engine(f"sqlite:///{tmp_path}/t.db")
    store = ExecutionStateStore(engine=eng)
    store.ensure_schema()
    now = datetime.now(timezone.utc)
    store.insert_execution(
        rid=_EXE_A,
        workflow_rid=None,
        description=None,
        config_json="{}",
        status=ExecutionStatus.Stopped,
        mode=ConnectionMode.online,
        working_dir_rel=f"execution/{_EXE_A}",
        created_at=now,
        last_activity=now,
        sync_pending=False,
    )

    cat = _MockCatalogWithGet(get_row={"RID": _EXE_A, "Status": "Stopped"})
    reconcile_with_catalog(store=store, catalog=cat, execution_rid=_EXE_A)
    # Unchanged.
    assert store.get_execution(_EXE_A)["status"] == "Stopped"


def test_reconcile_catalog_says_aborted(tmp_path):
    """SQLite=running, catalog=aborted → SQLite flips to aborted."""
    from datetime import datetime, timezone

    from sqlalchemy import create_engine

    from deriva_ml.core.connection_mode import ConnectionMode
    from deriva_ml.execution.state_machine import reconcile_with_catalog
    from deriva_ml.execution.state_store import (
        ExecutionStateStore,
        ExecutionStatus,
    )

    eng = create_engine(f"sqlite:///{tmp_path}/t.db")
    store = ExecutionStateStore(engine=eng)
    store.ensure_schema()
    now = datetime.now(timezone.utc)
    store.insert_execution(
        rid=_EXE_A,
        workflow_rid=None,
        description=None,
        config_json="{}",
        status=ExecutionStatus.Running,
        mode=ConnectionMode.online,
        working_dir_rel=f"execution/{_EXE_A}",
        created_at=now,
        last_activity=now,
        sync_pending=False,
    )

    cat = _MockCatalogWithGet(get_row={"RID": _EXE_A, "Status": "Aborted"})
    reconcile_with_catalog(store=store, catalog=cat, execution_rid=_EXE_A)
    assert store.get_execution(_EXE_A)["status"] == "Aborted"


def test_reconcile_catalog_says_uploaded(tmp_path):
    """SQLite=pending_upload, catalog=uploaded → SQLite flips to uploaded."""
    from datetime import datetime, timezone

    from sqlalchemy import create_engine

    from deriva_ml.core.connection_mode import ConnectionMode
    from deriva_ml.execution.state_machine import reconcile_with_catalog
    from deriva_ml.execution.state_store import (
        ExecutionStateStore,
        ExecutionStatus,
    )

    eng = create_engine(f"sqlite:///{tmp_path}/t.db")
    store = ExecutionStateStore(engine=eng)
    store.ensure_schema()
    now = datetime.now(timezone.utc)
    store.insert_execution(
        rid=_EXE_A,
        workflow_rid=None,
        description=None,
        config_json="{}",
        status=ExecutionStatus.Pending_Upload,
        mode=ConnectionMode.online,
        working_dir_rel=f"execution/{_EXE_A}",
        created_at=now,
        last_activity=now,
        sync_pending=False,
    )

    cat = _MockCatalogWithGet(get_row={"RID": _EXE_A, "Status": "Uploaded"})
    reconcile_with_catalog(store=store, catalog=cat, execution_rid=_EXE_A)
    assert store.get_execution(_EXE_A)["status"] == "Uploaded"


def test_reconcile_sqlite_stopped_catalog_running(tmp_path):
    """SQLite=stopped, catalog=running (stale) → push SQLite to catalog."""
    from datetime import datetime, timezone

    from sqlalchemy import create_engine

    from deriva_ml.core.connection_mode import ConnectionMode
    from deriva_ml.execution.state_machine import reconcile_with_catalog
    from deriva_ml.execution.state_store import (
        ExecutionStateStore,
        ExecutionStatus,
    )

    eng = create_engine(f"sqlite:///{tmp_path}/t.db")
    store = ExecutionStateStore(engine=eng)
    store.ensure_schema()
    now = datetime.now(timezone.utc)
    store.insert_execution(
        rid=_EXE_A,
        workflow_rid=None,
        description=None,
        config_json="{}",
        status=ExecutionStatus.Stopped,
        mode=ConnectionMode.online,
        working_dir_rel=f"execution/{_EXE_A}",
        created_at=now,
        last_activity=now,
        sync_pending=False,
    )

    cat = _MockCatalogWithGet(get_row={"RID": _EXE_A, "Status": "Running"})
    reconcile_with_catalog(store=store, catalog=cat, execution_rid=_EXE_A)
    # SQLite unchanged; sync_pending set so next flush pushes.
    assert store.get_execution(_EXE_A)["status"] == "Stopped"
    assert store.get_execution(_EXE_A)["sync_pending"] is True


def test_reconcile_catalog_missing_raises(tmp_path):
    """SQLite has the row; catalog doesn't → orphan, raise."""
    from datetime import datetime, timezone

    from sqlalchemy import create_engine

    from deriva_ml.core.connection_mode import ConnectionMode
    from deriva_ml.core.exceptions import DerivaMLStateInconsistency
    from deriva_ml.execution.state_machine import reconcile_with_catalog
    from deriva_ml.execution.state_store import (
        ExecutionStateStore,
        ExecutionStatus,
    )

    eng = create_engine(f"sqlite:///{tmp_path}/t.db")
    store = ExecutionStateStore(engine=eng)
    store.ensure_schema()
    now = datetime.now(timezone.utc)
    store.insert_execution(
        rid=_EXE_A,
        workflow_rid=None,
        description=None,
        config_json="{}",
        status=ExecutionStatus.Stopped,
        mode=ConnectionMode.online,
        working_dir_rel=f"execution/{_EXE_A}",
        created_at=now,
        last_activity=now,
    )

    cat = _MockCatalogWithGet(get_row=None)
    with pytest.raises(DerivaMLStateInconsistency):
        reconcile_with_catalog(store=store, catalog=cat, execution_rid=_EXE_A)


def test_reconcile_catalog_error_logs_and_returns(tmp_path, caplog):
    """Transient catalog error → reconcile skips cleanly (caller decides)."""
    from datetime import datetime, timezone

    from sqlalchemy import create_engine

    from deriva_ml.core.connection_mode import ConnectionMode
    from deriva_ml.execution.state_machine import reconcile_with_catalog
    from deriva_ml.execution.state_store import (
        ExecutionStateStore,
        ExecutionStatus,
    )

    eng = create_engine(f"sqlite:///{tmp_path}/t.db")
    store = ExecutionStateStore(engine=eng)
    store.ensure_schema()
    now = datetime.now(timezone.utc)
    store.insert_execution(
        rid=_EXE_A,
        workflow_rid=None,
        description=None,
        config_json="{}",
        status=ExecutionStatus.Stopped,
        mode=ConnectionMode.online,
        working_dir_rel=f"execution/{_EXE_A}",
        created_at=now,
        last_activity=now,
        sync_pending=False,
    )

    cat = _MockCatalogWithGet(get_row="raise")
    import logging

    with caplog.at_level(logging.WARNING):
        reconcile_with_catalog(store=store, catalog=cat, execution_rid=_EXE_A)
    # SQLite unchanged.
    assert store.get_execution(_EXE_A)["status"] == "Stopped"
    assert any("reconcile" in r.message.lower() for r in caplog.records)


class _MockCatalogWithInsert(_MockCatalog):
    """Mock that records POSTs to Execution and returns a fake RID."""

    def __init__(self, *, assigned_rid: str = _EXE_NEW, **kw):
        super().__init__(**kw)
        self.assigned_rid = assigned_rid
        self.post_calls: list[dict] = []

    def post(self, path: str, json=None, **_kw):
        self.post_calls.append({"path": path, "json": json})

        class _R:
            def __init__(self, rid):
                self._rid = rid

            def json(self):
                return [{"RID": self._rid, **(json[0] if json else {})}]

            status_code = 201

        return _R(self.assigned_rid)


def test_create_catalog_execution_posts_and_returns_rid():
    from deriva_ml.execution.state_machine import create_catalog_execution

    cat = _MockCatalogWithInsert(assigned_rid=_EXE_NEW)
    rid = create_catalog_execution(
        catalog=cat,
        workflow_rid=_WFL_1,
        description="a test run",
    )
    assert rid == _EXE_NEW
    assert len(cat.post_calls) == 1
    body = cat.post_calls[0]["json"]
    assert body[0]["Workflow"] == _WFL_1
    assert body[0]["Description"] == "a test run"


def test_public_api_exported():
    import deriva_ml.execution.state_machine as sm

    expected = {
        "ALLOWED_TRANSITIONS",
        "InvalidTransitionError",
        "validate_transition",
        "transition",
        "flush_pending_sync",
        "reconcile_with_catalog",
        "create_catalog_execution",
    }
    assert expected.issubset(set(sm.__all__))
