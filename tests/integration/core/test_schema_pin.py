"""Live tests of pin/unpin/diff on an online ``DerivaML``.

The offline pin/unpin/diff tests need no server and are in
``tests/unit/core/test_schema_pin.py``. Each test here gets its own
private catalog and workspace, so a pin never outlives its test.
"""

from __future__ import annotations

import logging

import pytest

from deriva_ml.core.exceptions import DerivaMLSchemaPinned
from deriva_ml.core.schema_cache import SchemaCache
from deriva_ml.core.schema_diff import SchemaDiff


def test_pin_schema_online_no_drift_returns_none(empty_ml):
    """Freshly-initialized online ml: cache is at the live snapshot, so no drift."""
    assert empty_ml.pin_schema(reason="no-drift test") is None
    assert empty_ml.pin_status().pinned is True


def test_pin_schema_online_with_drift_returns_diff_and_logs_warning(empty_ml, caplog):
    """Forge a drift scenario: rewrite the cache with a bogus snapshot and a
    schema missing the live tables; pin; expect a SchemaDiff and a warning."""
    cache = SchemaCache(empty_ml.working_dir)
    current = cache.load()
    cache.write(
        snapshot_id="FORGED-SNAPSHOT-00",
        hostname=current["hostname"],
        catalog_id=current["catalog_id"],
        ml_schema=current["ml_schema"],
        schema={
            "schemas": {
                current["ml_schema"]: {
                    "schema_name": current["ml_schema"],
                    "tables": {},  # live has many tables, so all show as added
                }
            }
        },
    )

    caplog.set_level(logging.WARNING, logger="deriva_ml")
    diff = empty_ml.pin_schema(reason="drift test")

    assert diff is not None
    assert not diff.is_empty()
    assert len(diff.added_tables) > 0
    assert any("drift" in r.getMessage().lower() or "pin_schema" in r.getMessage().lower() for r in caplog.records)


def test_refresh_schema_refuses_while_pinned_until_unpinned(empty_ml):
    """refresh_schema raises while a pin is held and succeeds once it is removed."""
    empty_ml.pin_schema(reason="refuse test")
    with pytest.raises(DerivaMLSchemaPinned) as ei:
        empty_ml.refresh_schema()
    assert "pinned" in str(ei.value).lower()

    empty_ml.unpin_schema()
    empty_ml.refresh_schema()  # must not raise now


def test_diff_schema_online_returns_empty_diff(empty_ml):
    """diff_schema returns a SchemaDiff online; on a fresh instance the cache IS live, so it is empty."""
    diff = empty_ml.diff_schema()
    assert isinstance(diff, SchemaDiff)
    assert diff.is_empty()
