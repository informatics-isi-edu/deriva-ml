"""Tests for the Execution.update_status / ExecutionRecord.update_status API (online).

The offline state-machine test is in ``tests/unit/execution/test_update_status.py``.
"""

from __future__ import annotations

import logging

import pytest

from deriva_ml import MLVocab as vc  # noqa: N812
from deriva_ml.execution.state_machine import InvalidTransitionError
from deriva_ml.execution.state_store import ExecutionStatus


def _make_execution(ml, description: str):
    """Create a workflow and an execution for the update_status tests.

    Args:
        ml: A ``DerivaML`` on a private catalog.
        description: Execution description.

    Returns:
        The new ``Execution``, in status ``Created``.

    Example:
        >>> exe = _make_execution(ml, "valid")  # doctest: +SKIP
    """
    ml.add_term(vc.workflow_type, "Test Workflow", description="for update_status tests")
    wf = ml.create_workflow(name="update_status", workflow_type="Test Workflow", description="for update_status tests")
    return ml.create_execution(description=description, workflow=wf)


def test_execution_update_status_transitions(empty_ml, caplog):
    """Exe.update_status follows the state machine, persists to SQLite, and routes ``error=``.

    One execution walks the four documented behaviours in order: a violating
    transition raises, a non-terminal transition with ``error=`` warns and
    leaves the error column empty, and a terminal ``Failed`` transition
    stores the error.
    """
    exe = _make_execution(empty_ml, "transitions")
    store = empty_ml.workspace.execution_state_store()

    # Created → Uploaded is not an allowed direct transition.
    with pytest.raises(InvalidTransitionError):
        exe.update_status(ExecutionStatus.Uploaded)
    assert store.get_execution(exe.execution_rid)["status"] == "Created"

    # Created → Running is valid; error= on a non-terminal transition warns and is dropped.
    with caplog.at_level(logging.WARNING):
        exe.update_status(ExecutionStatus.Running, error="this should warn")
    assert any(
        "error= ignored on non-terminal" in rec.message or "non-terminal transition" in rec.message
        for rec in caplog.records
    )
    row = store.get_execution(exe.execution_rid)
    assert row["status"] == "Running"
    assert row["error"] is None

    # error= on a terminal transition is stored.
    exe.update_status(ExecutionStatus.Failed, error="Network timeout")
    row = store.get_execution(exe.execution_rid)
    assert row["status"] == "Failed"
    assert row["error"] == "Network timeout"


def test_record_update_status_transitions(empty_ml):
    """ExecutionRecord.update_status(target, *, ml, error=None) parallel."""
    exe = _make_execution(empty_ml, "rec")
    rec = next(r for r in empty_ml.list_executions() if r.rid == exe.execution_rid)

    rec.update_status(ExecutionStatus.Running, ml=empty_ml)
    store = empty_ml.workspace.execution_state_store()
    row = store.get_execution(exe.execution_rid)
    assert row["status"] == "Running"

    rec.update_status(ExecutionStatus.Failed, ml=empty_ml, error="boom")
    row = store.get_execution(exe.execution_rid)
    assert row["status"] == "Failed"
    assert row["error"] == "boom"
