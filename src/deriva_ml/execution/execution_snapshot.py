"""SQLite-backed ExecutionSnapshot — one execution registry row.

Per spec §2.9 (originally drafted as execution_record_v2). A frozen
Pydantic snapshot of one ``execution_state__executions`` row. Returned
by ``DerivaML.list_executions`` and ``DerivaML.find_incomplete_executions``.

This is a VALUE OBJECT, not a live catalog record:

- Constructed from a SQLite registry row (``from_row``) or directly.
- Immutable (``ConfigDict(frozen=True)``) — the snapshot captures a
  moment in time; mutating it would be meaningless.
- Reads do not contact the catalog; works in offline mode.
- The behavior method ``update_status`` takes ``ml: DerivaML`` as a
  kwarg because the snapshot itself doesn't carry a server connection.
  To commit a snapshot's staged outputs, resume the execution and call
  its ``commit_output_assets`` method:
  ``ml.resume_execution(snap.rid).commit_output_assets()``.

For a live, catalog-bound record whose property setters write
through to the catalog, see
:class:`~deriva_ml.execution.execution_record.ExecutionRecord`,
returned by :meth:`~deriva_ml.DerivaML.lookup_execution` and
:meth:`~deriva_ml.DerivaML.find_executions`.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from deriva_ml.core.connection_mode import ConnectionMode
from deriva_ml.core.exceptions import DerivaMLException
from deriva_ml.core.logging_config import get_logger
from deriva_ml.execution.state_store import ExecutionStatus

logger = get_logger(__name__)

if TYPE_CHECKING:
    from deriva_ml.core.base import DerivaML  # noqa: F401


__all__ = ["ExecutionSnapshot"]


class ExecutionSnapshot(BaseModel):
    """Frozen snapshot of an execution's registry row.

    A Pydantic value object — no mutation, no server reads on property
    access. If you need lifecycle fields that change over time (live
    status, etc.), use the Execution object returned by
    ``resume_execution`` or the
    :class:`~deriva_ml.execution.execution_record.ExecutionRecord`
    returned by ``lookup_execution``/``find_executions``.

    Attributes:
        rid: Server-assigned Execution RID.
        workflow_rid: Workflow FK; None if not set.
        description: Free-form description from the configuration.
        status: Current lifecycle status as of this snapshot.
        mode: ConnectionMode the execution was last active under.
        working_dir_rel: Relative path to the execution root.
        start_time: Lifecycle start timestamp; None if not yet started.
        stop_time: Lifecycle stop timestamp; None if still running.
        last_activity: Time of the last registry update for this execution.
        error: Last error message if status == Failed.
        sync_pending: True if SQLite is ahead of the catalog.
        created_at: When the local registry first knew about this row.

    Example:
        >>> snapshots = ml.find_incomplete_executions()  # doctest: +SKIP
        >>> for snap in snapshots:  # doctest: +SKIP
        ...     print(snap.rid, snap.status)
    """

    model_config = ConfigDict(frozen=True)

    rid: str
    workflow_rid: str | None
    description: str | None
    status: ExecutionStatus
    mode: ConnectionMode
    working_dir_rel: str
    start_time: datetime | None
    stop_time: datetime | None
    last_activity: datetime
    error: str | None
    sync_pending: bool
    created_at: datetime

    @classmethod
    def from_row(cls, row: dict) -> "ExecutionSnapshot":
        """Construct from a SQLite executions row.

        Args:
            row: Dict returned by ``ExecutionStateStore.get_execution``
                or ``list_executions``. Must contain all the
                ``execution_state__executions`` columns.

        Returns:
            A frozen ``ExecutionSnapshot`` instance.

        Example:
            >>> row = store.get_execution("EXE-A")  # doctest: +SKIP
            >>> snap = ExecutionSnapshot.from_row(row)  # doctest: +SKIP
        """
        return cls(
            rid=row["rid"],
            workflow_rid=row["workflow_rid"],
            description=row["description"],
            status=ExecutionStatus(row["status"]),
            mode=ConnectionMode(row["mode"]),
            working_dir_rel=row["working_dir_rel"],
            start_time=row["start_time"],
            stop_time=row["stop_time"],
            last_activity=row["last_activity"],
            error=row["error"],
            sync_pending=bool(row["sync_pending"]),
            created_at=row["created_at"],
        )

    def update_status(
        self,
        target: ExecutionStatus,
        *,
        ml: "DerivaML",
        error: str | None = None,
    ) -> None:
        """Transition this execution's status via the workspace state machine.

        Parallel to ``Execution.update_status``. The snapshot is a
        frozen Pydantic model and doesn't carry an ml reference —
        caller passes one.

        Args:
            target: Target ExecutionStatus enum member.
            ml: The DerivaML instance whose workspace owns the registry.
            error: For Failed/Aborted, a human-readable message.

        Raises:
            InvalidTransitionError: If the transition is not allowed.
            DerivaMLStateInconsistency: If catalog sync detects divergence.

        Example:
            >>> snap.update_status(ExecutionStatus.Aborted, ml=ml, error="user cancel")  # doctest: +SKIP
        """
        from deriva_ml.execution.state_machine import transition

        store = ml.workspace.execution_state_store()
        row = store.get_execution(self.rid)
        if row is None:
            raise DerivaMLException(f"Execution {self.rid} not in workspace registry")
        current = ExecutionStatus(row["status"])

        extra_fields: dict = {}
        if target in (ExecutionStatus.Failed, ExecutionStatus.Aborted):
            if error is not None:
                extra_fields["error"] = error
        elif error is not None:
            logger.warning(
                "error= ignored on non-terminal transition to %s: %s",
                target.value,
                error,
            )

        transition(
            store=store,
            catalog=ml.catalog if ml._mode is ConnectionMode.online else None,
            execution_rid=self.rid,
            current=current,
            target=target,
            mode=ml._mode,
            extra_fields=extra_fields,
        )
