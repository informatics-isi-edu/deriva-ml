"""Server-free tests of the DerivaML execution registry API (list, find_incomplete,
resume, gc, create_execution argument checks).

The registry methods read only the workspace SQLite store, so they run here
against a small host object that borrows the real ``ExecutionMixin`` methods;
no catalog is involved. The tests that create executions against a live
catalog are in ``tests/integration/execution/test_execution_registry.py``.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from deriva_ml.core.connection_mode import ConnectionMode
from deriva_ml.core.exceptions import DerivaMLException, DerivaMLOfflineError
from deriva_ml.core.mixins.execution import ExecutionMixin
from deriva_ml.dataset import DatasetSpec
from deriva_ml.execution import ExecutionConfiguration
from deriva_ml.execution.execution_snapshot import ExecutionSnapshot
from deriva_ml.execution.state_store import ExecutionStatus
from deriva_ml.execution.workflow import Workflow
from deriva_ml.local_db.workspace import Workspace
from tests.helpers.rids import rid


class _Host(ExecutionMixin):
    """Stand-in for ``DerivaML``: the mixin methods plus the attributes they read.

    Args:
        working_dir: Directory holding the workspace SQLite database.
        mode: Connection mode the host claims.

    Example:
        >>> host = _Host(tmp_path, ConnectionMode.online)  # doctest: +SKIP
    """

    def __init__(self, working_dir: Path, mode: ConnectionMode):
        self.workspace = Workspace(working_dir=working_dir, hostname="test.example.org", catalog_id="1")
        self.working_dir = working_dir
        self._mode = mode
        self.catalog = MagicMock()
        self.model = MagicMock()
        self.cache_dir = working_dir / "cache"
        self._logger = logging.getLogger("test")


@pytest.fixture
def host(tmp_path):
    """An online ``_Host`` over an empty workspace registry.

    Yields:
        The host; its workspace is closed at teardown.
    """
    h = _Host(tmp_path, ConnectionMode.online)
    yield h
    h.workspace.close()


@pytest.fixture
def offline_host(tmp_path):
    """An offline ``_Host`` over an empty workspace registry.

    Yields:
        The host; its workspace is closed at teardown.
    """
    h = _Host(tmp_path, ConnectionMode.offline)
    yield h
    h.workspace.close()


def _insert_test_execution(ws, exe_rid, status, mode="online", workflow_rid=None):
    """Insert an executions row without going through the catalog.

    Args:
        ws: The ``Workspace`` to insert into.
        exe_rid: RID-shaped key for the row.
        status: ``ExecutionStatus`` (or its string value).
        mode: Connection mode name or ``ConnectionMode``.
        workflow_rid: Optional workflow RID.

    Example:
        >>> _insert_test_execution(ws, rid(1), ExecutionStatus.Stopped)  # doctest: +SKIP
    """
    store = ws.execution_state_store()
    now = datetime.now(timezone.utc)
    store.insert_execution(
        rid=exe_rid,
        workflow_rid=workflow_rid,
        description=f"test {exe_rid}",
        config_json="{}",
        status=ExecutionStatus(status) if isinstance(status, str) else status,
        mode=ConnectionMode(mode) if isinstance(mode, str) else mode,
        working_dir_rel=f"execution/{exe_rid}",
        created_at=now,
        last_activity=now,
    )


def test_list_executions_empty(host):
    assert host.list_executions() == []


def test_list_executions_returns_snapshot(host):
    _insert_test_execution(host.workspace, rid(1), ExecutionStatus.Stopped)

    rows = host.list_executions()
    assert len(rows) == 1
    assert isinstance(rows[0], ExecutionSnapshot)
    assert rows[0].rid == rid(1)
    assert rows[0].status is ExecutionStatus.Stopped
    # Pending counts are always zero (the pending-rows writer surface is retired);
    # the snapshot still carries the fields.
    assert rows[0].pending_rows == 0
    assert rows[0].pending_files == 0


def test_list_executions_status_filter(host):
    _insert_test_execution(host.workspace, rid(1), ExecutionStatus.Running)
    _insert_test_execution(host.workspace, rid(2), ExecutionStatus.Uploaded)
    _insert_test_execution(host.workspace, rid(3), ExecutionStatus.Failed)

    incomplete = host.list_executions(status=[ExecutionStatus.Running, ExecutionStatus.Failed])
    assert {r.rid for r in incomplete} == {rid(1), rid(3)}


def test_find_incomplete_executions(host):
    _insert_test_execution(host.workspace, rid(1), ExecutionStatus.Running)
    _insert_test_execution(host.workspace, rid(2), ExecutionStatus.Uploaded)
    _insert_test_execution(host.workspace, rid(3), ExecutionStatus.Stopped)
    _insert_test_execution(host.workspace, rid(4), ExecutionStatus.Aborted)
    _insert_test_execution(host.workspace, rid(5), ExecutionStatus.Pending_Upload)

    rids = {r.rid for r in host.find_incomplete_executions()}
    # Incomplete = anything not terminally uploaded/aborted: running, stopped, pending_upload here.
    assert rids == {rid(1), rid(3), rid(5)}


def test_resume_execution_reads_from_sqlite(host, monkeypatch):
    _insert_test_execution(host.workspace, rid(1), ExecutionStatus.Stopped)

    # Isolate the SQLite read: stub reconcile, which would compare against the catalog.
    monkeypatch.setattr(
        "deriva_ml.core.mixins.execution.reconcile_with_catalog",
        lambda *, store, catalog, execution_rid: None,
    )

    exe = host.resume_execution(rid(1))
    assert exe.execution_rid == rid(1)


def test_resume_execution_missing_raises(host):
    with pytest.raises(DerivaMLException) as exc:
        host.resume_execution(rid(9))
    assert rid(9) in str(exc.value)


def test_resume_execution_offline_skips_reconcile(offline_host, monkeypatch):
    """Offline resume must not contact the server: neither flush nor reconcile runs."""

    def _fail(**_kwargs):
        raise AssertionError("offline resume contacted the catalog")

    monkeypatch.setattr("deriva_ml.core.mixins.execution.flush_pending_sync", _fail)
    monkeypatch.setattr("deriva_ml.core.mixins.execution.reconcile_with_catalog", _fail)
    _insert_test_execution(offline_host.workspace, rid(1), ExecutionStatus.Stopped, mode="offline")

    exe = offline_host.resume_execution(rid(1))
    assert exe.execution_rid == rid(1)


def test_resume_execution_online_flushes_sync_pending(host, monkeypatch):
    """If sync_pending=True on resume (online), flush to catalog, then reconcile."""
    _insert_test_execution(host.workspace, rid(1), ExecutionStatus.Stopped)
    # Simulate prior offline transition.
    host.workspace.execution_state_store().update_execution(rid(1), sync_pending=True)

    calls = []

    def _fake_flush(*, store, catalog, execution_rid):
        calls.append(("flush", execution_rid))
        store.update_execution(execution_rid, sync_pending=False)

    def _fake_reconcile(*, store, catalog, execution_rid):
        calls.append(("reconcile", execution_rid))

    monkeypatch.setattr("deriva_ml.core.mixins.execution.flush_pending_sync", _fake_flush)
    monkeypatch.setattr("deriva_ml.core.mixins.execution.reconcile_with_catalog", _fake_reconcile)

    host.resume_execution(rid(1))
    # Reconcile runs AFTER flush (so we compare catalog vs synced state).
    assert calls == [("flush", rid(1)), ("reconcile", rid(1))]


def test_gc_executions_deletes_matching(host):
    # Three executions of different statuses and ages.
    _insert_test_execution(host.workspace, rid(1), ExecutionStatus.Uploaded)  # old
    _insert_test_execution(host.workspace, rid(2), ExecutionStatus.Uploaded)  # new
    _insert_test_execution(host.workspace, rid(3), ExecutionStatus.Running)

    # Backdate the first so it matches older_than.
    store = host.workspace.execution_state_store()
    now = datetime.now(timezone.utc)
    store.update_execution(rid(1), last_activity=now - timedelta(days=30), created_at=now - timedelta(days=30))

    n = host.gc_executions(status=ExecutionStatus.Uploaded, older_than=timedelta(days=7))
    assert n == 1
    assert {r.rid for r in host.list_executions()} == {rid(2), rid(3)}


def test_gc_executions_status_only(host):
    _insert_test_execution(host.workspace, rid(1), ExecutionStatus.Aborted)
    _insert_test_execution(host.workspace, rid(2), ExecutionStatus.Running)

    n = host.gc_executions(status=ExecutionStatus.Aborted)
    assert n == 1
    assert {r.rid for r in host.list_executions()} == {rid(2)}


def test_gc_executions_delete_working_dir(host):
    _insert_test_execution(host.workspace, rid(1), ExecutionStatus.Uploaded)

    work = Path(host.working_dir) / "execution" / rid(1)
    work.mkdir(parents=True)
    (work / "scratch.txt").write_text("hi")

    n = host.gc_executions(status=ExecutionStatus.Uploaded, delete_working_dir=True)
    assert n == 1
    assert not work.exists()


def test_dataset_spec_from_shorthand():
    """The string-coercion path, without constructing an Execution."""
    a = DatasetSpec.from_shorthand(f"{rid(1)}@1.0.0")
    assert a.rid == rid(1)
    assert str(a.version) == "1.0.0"

    b = DatasetSpec.from_shorthand(rid(1))
    assert b.rid == rid(1)
    # Bare RID means no explicit version; default is 0.0.0.
    assert str(b.version) == "0.0.0"

    with pytest.raises(ValueError):
        DatasetSpec.from_shorthand("")
    with pytest.raises(ValueError):
        DatasetSpec.from_shorthand(f"{rid(1)}@1.0.0@extra")


def test_create_execution_rejects_mixed_forms(host):
    cfg = ExecutionConfiguration(
        workflow=Workflow(name="D6 Mixed Test", workflow_type="Test Workflow", description="mixed-form rejection"),
        description="cfg",
    )

    with pytest.raises(TypeError) as exc:
        host.create_execution(cfg, datasets=[f"{rid(1)}@1.0.0"])
    assert "cannot mix" in str(exc.value).lower() or "exactly one" in str(exc.value).lower()


def test_create_execution_offline_raises(offline_host):
    """Offline create_execution must raise DerivaMLOfflineError, before any lookup."""
    with pytest.raises(DerivaMLOfflineError):
        offline_host.create_execution(
            description="can't",
            workflow="any-url",  # doesn't need to exist — offline check fires first
        )
