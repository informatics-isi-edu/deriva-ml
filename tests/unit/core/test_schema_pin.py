"""Server-free tests for pin/unpin/diff on an offline ``DerivaML``.

Each test plants a schema cache so offline init succeeds. The live
online pin/diff behaviour is in ``tests/integration/core/test_schema_pin.py``.
"""

from __future__ import annotations

import pytest

from deriva_ml import ConnectionMode, DerivaML
from deriva_ml.core.exceptions import DerivaMLOfflineError
from deriva_ml.core.schema_cache import SchemaCache


def _offline_ml(tmp_path, snapshot_id: str = "s0") -> DerivaML:
    """Build an offline DerivaML from a planted minimal schema cache.

    Args:
        tmp_path: Workspace directory to plant the cache in.
        snapshot_id: Snapshot id recorded in the cache.

    Returns:
        An offline ``DerivaML`` over the planted cache.

    Example:
        >>> ml = _offline_ml(tmp_path)  # doctest: +SKIP
    """
    SchemaCache(tmp_path).write(
        snapshot_id=snapshot_id,
        hostname="h",
        catalog_id="1",
        ml_schema="deriva-ml",
        schema={"schemas": {"deriva-ml": {"schema_name": "deriva-ml", "tables": {}}}},
    )
    return DerivaML(hostname="h", catalog_id="1", mode=ConnectionMode.offline, working_dir=tmp_path)


def test_pin_and_unpin_offline(tmp_path):
    """Offline pin_schema persists the pin and returns None; unpin_schema clears it."""
    ml = _offline_ml(tmp_path)
    assert ml.pin_schema(reason="offline test") is None
    assert ml.pin_status().pinned is True
    assert ml.pin_status().pin_reason == "offline test"
    ml.unpin_schema()
    assert ml.pin_status().pinned is False


def test_pin_status_reflects_cache_state(tmp_path):
    """An unpinned workspace reports the cached snapshot id."""
    status = _offline_ml(tmp_path, snapshot_id="s-current").pin_status()
    assert status.pinned is False
    assert status.pinned_snapshot_id == "s-current"


def test_diff_schema_offline_raises(tmp_path):
    """diff_schema needs the live catalog, so offline mode refuses."""
    with pytest.raises(DerivaMLOfflineError):
        _offline_ml(tmp_path).diff_schema()
