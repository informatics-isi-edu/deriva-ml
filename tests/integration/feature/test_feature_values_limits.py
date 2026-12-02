"""Integration tests for the materialize_limit= and execution_rids= parameters
on ``feature_values`` (catalog FeatureMixin).

Read-only: they share the ``scored_catalog`` scenario (``conftest.py``), where
``Image.Score`` has one value per Image from each of two executions.
"""

from __future__ import annotations

import pytest

from deriva_ml.core.exceptions import DerivaMLMaterializeLimitExceeded


def test_feature_values_materialize_limit_not_exceeded(scored_catalog):
    """When the row count is below the limit, no exception is raised."""
    records = list(scored_catalog.ml.feature_values("Image", "Score", materialize_limit=10_000))
    assert len(records) == 2 * len(scored_catalog.image_rids)


def test_feature_values_materialize_limit_exceeded_raises(scored_catalog):
    """When the row count exceeds the limit, raises DerivaMLMaterializeLimitExceeded."""
    with pytest.raises(DerivaMLMaterializeLimitExceeded) as exc_info:
        list(scored_catalog.ml.feature_values("Image", "Score", materialize_limit=0))
    assert exc_info.value.limit == 0
    assert exc_info.value.actual_count > 0


def test_feature_values_execution_rids_filters_results(scored_catalog):
    """execution_rids= restricts results to the named executions only."""
    ml = scored_catalog.ml
    target_rid = scored_catalog.score_executions[0]
    filtered = list(ml.feature_values("Image", "Score", execution_rids=[target_rid]))
    assert len(filtered) == len(scored_catalog.image_rids)
    assert all(r.Execution == target_rid for r in filtered)


def test_feature_values_execution_rids_empty_list_returns_nothing(scored_catalog):
    """execution_rids=[] short-circuits to an empty result."""
    assert list(scored_catalog.ml.feature_values("Image", "Score", execution_rids=[])) == []


def test_feature_values_execution_rids_with_materialize_limit_combine(scored_catalog):
    """The two parameters compose: filter is applied first, limit checked after."""
    ml = scored_catalog.ml
    target_rid = scored_catalog.score_executions[0]
    target_count = len(scored_catalog.image_rids)

    # Limit equal to the filtered count (below the unfiltered count): succeeds.
    records = list(ml.feature_values("Image", "Score", execution_rids=[target_rid], materialize_limit=target_count))
    assert len(records) == target_count

    # Limit below the filtered count: raises.
    with pytest.raises(DerivaMLMaterializeLimitExceeded):
        list(ml.feature_values("Image", "Score", execution_rids=[target_rid], materialize_limit=target_count - 1))
