"""Integration tests for ``find_datasets(sort=...)``.

Read-only: all tests share one ``demo_catalog_ro``. Validates the three sort
modes (None / True / callable) against the catalog's own ``RCT`` column.
"""

from __future__ import annotations

import pytest


def _rct_by_rid(ml) -> dict[str, str]:
    """Return ``{dataset_rid: RCT}`` for every dataset, read straight from the catalog.

    Args:
        ml: A ``DerivaML`` instance.

    Returns:
        Map from Dataset RID to its row creation time.

    Example:
        >>> rcts = _rct_by_rid(ml)  # doctest: +SKIP
    """
    table = ml.pathBuilder().schemas[ml._dataset_table.schema.name].tables[ml._dataset_table.name]
    return {row["RID"]: row["RCT"] for row in table.entities().fetch()}


@pytest.mark.integration
def test_find_datasets_sort_none_returns_records(demo_catalog_ro):
    """sort=None preserves backend order; it returns every demo dataset."""
    datasets = list(demo_catalog_ro.ml.find_datasets())
    assert len(datasets) >= 2, "fixture should provide at least 2 datasets"


@pytest.mark.integration
def test_find_datasets_sort_true_returns_newest_first(demo_catalog_ro):
    """sort=True yields records ordered by RCT descending (newest first)."""
    ml = demo_catalog_ro.ml
    rcts = _rct_by_rid(ml)
    datasets = list(ml.find_datasets(sort=True))
    assert len(datasets) >= 2
    got = [rcts[d.dataset_rid] for d in datasets]
    assert got == sorted(got, reverse=True), f"datasets should be newest-first by RCT; got {got}"


@pytest.mark.integration
def test_find_datasets_sort_callable_applies_user_keys(demo_catalog_ro):
    """A user-supplied sort callable decides the order (here RCT ascending, the reverse of sort=True)."""
    ml = demo_catalog_ro.ml
    rcts = _rct_by_rid(ml)

    def by_rct_asc(path):
        return path.RCT

    datasets = list(ml.find_datasets(sort=by_rct_asc))
    got = [rcts[d.dataset_rid] for d in datasets]
    assert len(got) >= 2
    assert got == sorted(got), f"datasets should be RCT-ascending; got {got}"


@pytest.mark.integration
def test_find_datasets_sort_invalid_type_raises(demo_catalog_ro):
    """Passing a bare string (not None/True/callable) raises TypeError."""
    with pytest.raises(TypeError, match="sort must be None, True, or a callable"):
        list(demo_catalog_ro.ml.find_datasets(sort="newest"))  # type: ignore[arg-type]
