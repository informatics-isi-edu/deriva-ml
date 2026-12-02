"""Tests for SQLite-backed read-through properties on Execution."""

from __future__ import annotations

import pytest

from deriva_ml import MLVocab as vc  # noqa: N812
from deriva_ml.core.exceptions import DerivaMLStateInconsistency
from deriva_ml.execution.state_store import ExecutionStatus


def _make_exe(ml, description: str):
    """Build a test workflow + execution for readthrough tests.

    Args:
        ml: A ``DerivaML`` on a private catalog.
        description: Execution description; also names the workflow.

    Returns:
        The new ``Execution``, in status ``Created``.

    Example:
        >>> exe = _make_exe(ml, "readthrough test")  # doctest: +SKIP
    """
    # add_term is idempotent on name collisions (exists_ok=True), so calling
    # this twice on one catalog is fine.
    ml.add_term(vc.workflow_type, "Test Workflow", description="for E1 readthrough tests")
    wf = ml.create_workflow(
        name=f"E1 Readthrough: {description}",
        workflow_type="Test Workflow",
        description=f"for {description}",
    )
    return ml.create_execution(workflow=wf, description=description)


def test_status_reads_through_to_sqlite(empty_ml, monkeypatch):
    """Mutating SQLite is visible via exe.status on the very next read, from every instance.

    No per-instance caching: two Execution instances bound to one rid see the
    same SQLite row. If the registry row is deleted (gc), the read-through
    property surfaces that clearly rather than returning a stale cache.
    """
    exe = _make_exe(empty_ml, "readthrough test")

    # Bypass reconcile during resume: we're testing read-through here, not reconcile.
    monkeypatch.setattr(
        "deriva_ml.core.mixins.execution.reconcile_with_catalog",
        lambda *, store, catalog, execution_rid: None,
    )
    second_view = empty_ml.resume_execution(exe.execution_rid)

    # Direct SQLite mutation (simulating state_machine.transition):
    store = empty_ml.workspace.execution_state_store()
    store.update_execution(exe.execution_rid, status=ExecutionStatus.Running)
    assert exe.status is ExecutionStatus.Running
    assert second_view.status is ExecutionStatus.Running

    store.update_execution(exe.execution_rid, status=ExecutionStatus.Stopped)
    assert exe.status is ExecutionStatus.Stopped
    assert second_view.status is ExecutionStatus.Stopped

    store.delete_execution(exe.execution_rid)
    with pytest.raises(DerivaMLStateInconsistency):
        _ = exe.status


def test_execute_lifecycle_reads_through(empty_ml):
    """``with exe.execute():`` moves status created → running → stopped and sets start/stop times.

    Before __enter__ both times are None; after __enter__ start_time is set;
    after a clean __exit__ stop_time is set and stop_time >= start_time.
    __repr__ shows the rid and status; the pending-counts suffix is omitted
    because the counts are always zero since the pending-rows write surface
    was retired (audit §1.5).
    """
    exe = _make_exe(empty_ml, "E2 enter test")
    assert exe.status is ExecutionStatus.Created
    assert exe.start_time is None
    assert exe.stop_time is None
    r = repr(exe)
    assert exe.execution_rid in r
    assert "Created" in r  # status (SQLite is title-case ExecutionStatus)
    assert "pending=" not in r

    with exe.execute():
        assert exe.status is ExecutionStatus.Running
        assert exe.start_time is not None
        assert exe.stop_time is None

    assert exe.status is ExecutionStatus.Stopped
    assert exe.stop_time is not None
    assert exe.stop_time >= exe.start_time


def test_failure_and_abort_transitions(empty_ml):
    """An exception in execute() ends in Failed with the error captured; abort() ends in Aborted.

    The exception propagates (``__exit__`` returns False, unlike the legacy
    True-suppression). ``abort()`` is legal from any non-terminal state.
    """
    failing = _make_exe(empty_ml, "E2 failure test")
    with pytest.raises(RuntimeError):
        with failing.execute():
            raise RuntimeError("boom")
    assert failing.status is ExecutionStatus.Failed
    assert "boom" in (failing.error or "")

    aborted = _make_exe(empty_ml, "E2 abort test")
    aborted.abort()
    assert aborted.status is ExecutionStatus.Aborted
