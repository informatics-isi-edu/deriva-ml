"""Unit tests for the argument guards of ``find_executions(dataset_role=...)``.

Both guards raise before any catalog query, so a mixin whose path builder is a
stub is enough. The catalog-backed behaviour is covered by
``tests/integration/execution/test_find_executions_by_dataset.py``.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from deriva_ml.core.mixins.execution import ExecutionMixin
from tests.helpers.rids import rid


class _StubML(ExecutionMixin):
    """An ``ExecutionMixin`` with a stub path builder and no catalog."""

    ml_schema = "deriva-ml"

    def pathBuilder(self):  # noqa: N802 - mirrors the DerivaML method name
        """Return a stub path builder.

        Returns:
            A ``MagicMock`` standing in for the datapath builder.
        """
        return MagicMock()


def test_find_executions_role_without_dataset_raises():
    """dataset_role without a dataset argument raises ValueError early."""
    with pytest.raises(ValueError, match="dataset_role requires a dataset"):
        list(_StubML().find_executions(dataset_role="input"))


def test_find_executions_invalid_role_raises():
    """An invalid dataset_role raises ValueError (find_executions is a generator,
    so the guard fires on iteration -- wrap in list())."""
    with pytest.raises(ValueError, match="invalid dataset_role"):
        list(_StubML().find_executions(dataset=rid(1), dataset_role="in"))
