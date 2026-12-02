"""Unit tests (no server) for the denormalize-size API surface.

The live ``describe_denormalized`` / ``estimate_denormalized_size`` tests are in
``tests/integration/dataset/test_describe_denormalized.py``.
"""

from __future__ import annotations

from unittest.mock import MagicMock


class TestMixinSignature:
    """Tests for the DerivaML-level estimate_denormalized_size signature."""

    def test_mixin_does_not_require_dataset_rid(self):
        """The mixin method takes only include_tables, no dataset."""
        import inspect

        from deriva_ml.core.mixins.dataset import DatasetMixin

        sig = inspect.signature(DatasetMixin.estimate_denormalized_size)
        params = list(sig.parameters.keys())
        assert "self" in params
        assert "include_tables" in params
        assert "dataset_rid" not in params


class TestAggregateAPI:
    """Tests that aggregate queries use the correct datapath API.

    These tests use spec-constrained mocks that raise AttributeError for
    methods that don't exist on the real classes — catching API misuse
    that unconstrained MagicMock would silently accept.
    """

    def test_uses_cnt_aggregate_class_not_column_attribute(self):
        """Row count query must use Cnt(col).alias(), not col.count or col.cnt."""
        from deriva.core.datapath import Cnt, _ColumnWrapper

        mock_col = MagicMock(spec=_ColumnWrapper)

        assert not hasattr(mock_col, "count"), "_ColumnWrapper should not have .count — use Cnt(col) instead"
        assert not hasattr(mock_col, "cnt"), "_ColumnWrapper should not have .cnt — use Cnt(col) instead"

        agg = Cnt(mock_col)
        assert hasattr(agg, "alias"), "Cnt(col) should have .alias() method"

    def test_uses_sum_aggregate_class_not_column_attribute(self):
        """Asset size query must use Sum(col).alias(), not col.sum."""
        from deriva.core.datapath import Sum, _ColumnWrapper

        mock_col = MagicMock(spec=_ColumnWrapper)

        assert not hasattr(mock_col, "sum"), "_ColumnWrapper should not have .sum — use Sum(col) instead"

        agg = Sum(mock_col)
        assert hasattr(agg, "alias"), "Sum(col) should have .alias() method"
