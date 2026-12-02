"""Integration tests for ``find_workflows(sort=...)``.

Validates the sort modes (None / True / callable / invalid). ``Workflow`` has
no public ``rct`` attribute, so ordering is asserted on the catalog's ``RCT``
read through the path builder, never on RID order. The three workflows are
built once per module on a private catalog; every test only reads it.
"""

from __future__ import annotations

import pytest

from deriva_ml import MLVocab as vc


def _rcts(ml) -> dict[str, str]:
    """Map every Workflow RID to its ``RCT``.

    Args:
        ml: DerivaML instance.

    Returns:
        ``{workflow_rid: RCT}`` read from the catalog.
    """
    rows = ml.pathBuilder().schemas["deriva-ml"].tables["Workflow"].entities().fetch()
    return {row["RID"]: row["RCT"] for row in rows}


@pytest.fixture(scope="module")
def catalog_with_workflows(ground_states, tmp_path_factory, request):
    """Create 3 distinct workflows once on a private ``empty`` catalog.

    Workflows are deduplicated by checksum, so each gets a unique checksum.

    Args:
        ground_states: Session ground-state manager.
        tmp_path_factory: Pytest temp-dir factory.
        request: Pytest request, for the module name in the failure message.

    Yields:
        The DerivaML instance; the catalog is deleted at module teardown, and
        the module fails if a test wrote to it.
    """
    lease = ground_states.lease("empty", tmp_path_factory.mktemp("sort-workflows"))
    try:
        ml = lease.ml
        ml.add_term(vc.workflow_type, "Sort Test Workflow", description="Workflow type for sort tests")
        for i in range(3):
            workflow = ml.create_workflow(
                name=f"sort_test_{i}",
                workflow_type="Sort Test Workflow",
                description=f"Workflow for find_workflows sort tests (variant {i})",
            )
            workflow.checksum = f"dummy-sort-test-{i}"
            ml._add_workflow(workflow)
        before = lease.snaptime()
        yield ml
        after = lease.snaptime()
    finally:
        ground_states.release(lease)
    if after != before:
        pytest.fail(f"{request.module.__name__} modified its shared catalog (snaptime {before} -> {after})")


@pytest.mark.integration
def test_find_workflows_sort_none_returns_records(catalog_with_workflows):
    """sort=None preserves backend order; just verify it returns rows."""
    ml = catalog_with_workflows
    workflows = list(ml.find_workflows())
    assert len(workflows) >= 3, "fixture should provide at least 3 workflows"


@pytest.mark.integration
def test_find_workflows_sort_true_returns_newest_first(catalog_with_workflows):
    """sort=True yields records ordered by RCT descending."""
    ml = catalog_with_workflows
    rcts = _rcts(ml)
    workflows = list(ml.find_workflows(sort=True))
    assert len(workflows) >= 3
    observed = [rcts[w.workflow_rid] for w in workflows]
    assert observed == sorted(observed, reverse=True), f"workflows should be newest-first by RCT; got {observed}"


@pytest.mark.integration
def test_find_workflows_sort_callable_applies_user_keys(catalog_with_workflows):
    """User-supplied sort callable applies."""
    ml = catalog_with_workflows
    rcts = _rcts(ml)

    def by_rct_asc(path):
        return path.RCT

    workflows = list(ml.find_workflows(sort=by_rct_asc))
    assert len(workflows) >= 3
    observed = [rcts[w.workflow_rid] for w in workflows]
    assert observed == sorted(observed), f"workflows should be RCT-ascending; got {observed}"


@pytest.mark.integration
def test_find_workflows_sort_invalid_type_raises(catalog_with_workflows):
    """Passing a bare string (not None/True/callable) raises TypeError."""
    ml = catalog_with_workflows
    with pytest.raises(TypeError, match="sort must be None, True, or a callable"):
        list(ml.find_workflows(sort="newest"))  # type: ignore[arg-type]
