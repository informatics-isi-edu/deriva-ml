"""Integration tests for ``find_executions(sort=...)``.

Validates the sort modes (None / True / callable / invalid). Newest-first is
asserted on the catalog's ``RCT`` (row creation time), never on RID order. The
three executions are built once per module on a private catalog; every test
only reads it.
"""

from __future__ import annotations

import pytest

from deriva_ml import MLVocab as vc
from deriva_ml.execution.execution_configuration import ExecutionConfiguration


def _rcts(ml) -> dict[str, str]:
    """Map every Execution RID to its ``RCT``.

    Args:
        ml: DerivaML instance.

    Returns:
        ``{execution_rid: RCT}`` read from the catalog.
    """
    rows = ml.pathBuilder().schemas["deriva-ml"].tables["Execution"].entities().fetch()
    return {row["RID"]: row["RCT"] for row in rows}


@pytest.fixture(scope="module")
def catalog_with_executions(ground_states, tmp_path_factory, request):
    """Create 3 executions once on a private ``empty`` catalog.

    Each is a no-op execution against a single workflow, inserted sequentially
    so their RCTs are distinct.

    Args:
        ground_states: Session ground-state manager.
        tmp_path_factory: Pytest temp-dir factory.
        request: Pytest request, for the module name in the failure message.

    Yields:
        The DerivaML instance; the catalog is deleted at module teardown, and
        the module fails if a test wrote to it.
    """
    lease = ground_states.lease("empty", tmp_path_factory.mktemp("sort-executions"))
    try:
        ml = lease.ml
        ml.add_term(vc.workflow_type, "Sort Test Workflow", description="Workflow type for sort tests")
        workflow = ml.create_workflow(
            name="sort_test",
            workflow_type="Sort Test Workflow",
            description="Workflow for find_executions sort tests",
        )
        for i in range(3):
            ml.create_execution(
                ExecutionConfiguration(workflow=workflow, description=f"sort-test-execution-{i}"), dry_run=False
            )
        before = lease.snaptime()
        yield ml
        after = lease.snaptime()
    finally:
        ground_states.release(lease)
    if after != before:
        pytest.fail(f"{request.module.__name__} modified its shared catalog (snaptime {before} -> {after})")


@pytest.mark.integration
def test_find_executions_sort_none_uses_backend_order(catalog_with_executions):
    """sort=None preserves the existing unsorted-by-design behavior.

    We don't assert a specific order here -- the contract is "whatever
    the backend returns." We just confirm the method runs and yields
    records.
    """
    ml = catalog_with_executions
    records = list(ml.find_executions())
    assert len(records) >= 3, "fixture should provide at least 3 executions"


@pytest.mark.integration
def test_find_executions_sort_true_returns_newest_first(catalog_with_executions):
    """sort=True yields records ordered by RCT descending."""
    ml = catalog_with_executions
    rcts = _rcts(ml)
    records = list(ml.find_executions(sort=True))
    assert len(records) >= 3
    observed = [rcts[r.execution_rid] for r in records]
    assert observed == sorted(observed, reverse=True), f"records should be newest-first by RCT; got {observed}"


@pytest.mark.integration
def test_find_executions_sort_callable_applies_user_keys(catalog_with_executions):
    """A user-supplied sort callable receives the path and returns sort keys."""
    ml = catalog_with_executions
    rcts = _rcts(ml)

    def by_rct_asc(path):
        return path.RCT  # ascending RCT

    records = list(ml.find_executions(sort=by_rct_asc))
    assert len(records) >= 3
    observed = [rcts[r.execution_rid] for r in records]
    assert observed == sorted(observed), f"records should be RCT-ascending; got {observed}"


@pytest.mark.integration
def test_find_executions_sort_invalid_type_raises(catalog_with_executions):
    """Passing a bare string (not None/True/callable) raises TypeError."""
    ml = catalog_with_executions
    with pytest.raises(TypeError, match="sort must be None, True, or a callable"):
        list(ml.find_executions(sort="newest"))  # type: ignore[arg-type]
