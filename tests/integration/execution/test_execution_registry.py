"""Live tests of the DerivaML execution registry API (create_execution forms, offline resume).

The registry reads (list, find_incomplete, gc, resume from SQLite) and the
argument checks that need no catalog are in
``tests/unit/execution/test_execution_registry.py``.
"""

from __future__ import annotations

from datetime import datetime, timezone

from deriva_ml import ConnectionMode, DerivaML
from deriva_ml import MLVocab as vc  # noqa: N812
from deriva_ml.execution.state_store import ExecutionStatus
from tests.helpers.rids import rid


def test_resume_execution_offline_skips_reconcile(empty_catalog):
    """Offline resume must not contact the server.

    Offline mode requires a pre-populated schema cache; the lease's online
    ``DerivaML`` already wrote ``<working_dir>/schema-cache.json``, so an
    offline instance over the same working directory reads it.
    """
    ml = DerivaML(
        empty_catalog.hostname,
        empty_catalog.catalog_id,
        default_schema=empty_catalog.ml.default_schema,
        working_dir=empty_catalog.ml.working_dir,
        use_minid=False,
        mode=ConnectionMode.offline,
    )
    store = ml.workspace.execution_state_store()
    store.insert_execution(
        rid=rid(1),
        workflow_rid=None,
        description="offline resume",
        config_json="{}",
        status=ExecutionStatus.Stopped,
        mode=ConnectionMode.offline,
        working_dir_rel=f"execution/{rid(1)}",
        created_at=datetime.now(timezone.utc),
        last_activity=datetime.now(timezone.utc),
    )

    # Just must not raise — offline reconcile is a no-op.
    exe = ml.resume_execution(rid(1))
    assert exe.execution_rid == rid(1)


def test_create_execution_kwargs_form(empty_ml):
    """The kwargs form assembles a config (Workflow object or URL string) and writes the registry row."""
    ml = empty_ml
    ml.add_term(vc.workflow_type, "Test Workflow", description="for kwargs-form tests")
    wf = ml.create_workflow(name="D6 Test Workflow", workflow_type="Test Workflow", description="kwargs form")

    # Workflow object — skips the lookup_workflow_by_url path.
    exe = ml.create_execution(workflow=wf, description="kwargs form")
    assert exe.configuration.description == "kwargs form"
    assert exe.configuration.workflow.url == wf.url

    # After create_execution, the workspace SQLite has the row (initial status Created).
    row = ml.workspace.execution_state_store().get_execution(exe.execution_rid)
    assert row is not None
    assert row["rid"] == exe.execution_rid
    assert row["status"] == ExecutionStatus.Created
    assert row["mode"] == "online"
    assert row["config_json"]  # non-empty
    assert row["working_dir_rel"].startswith("execution/")

    # workflow=<url string> routes through lookup_workflow_by_url; create_execution
    # above registered the workflow in the catalog so the lookup finds it.
    exe_by_url = ml.create_execution(workflow=wf.url, description="string workflow")
    assert exe_by_url.configuration.workflow.url == wf.url

