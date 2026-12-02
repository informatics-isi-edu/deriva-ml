"""Live tests of online ``DerivaML.__init__`` writing the schema cache, and ``refresh_schema()``.

The server-free offline error paths are in ``tests/unit/core/test_offline_init.py``;
the online-then-offline round trip is in ``test_offline_mode_smoke.py``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from deriva_ml import ConnectionMode


def test_online_init_populates_cache(empty_ml):
    """A default (online) init leaves a ``schema-cache.json`` in the workspace."""
    assert empty_ml.mode is ConnectionMode.online

    cache_file = Path(empty_ml.working_dir) / "schema-cache.json"
    assert cache_file.is_file(), f"schema-cache.json not found in {empty_ml.working_dir}"
    data = json.loads(cache_file.read_text())
    assert "snapshot_id" in data
    assert data["hostname"] == empty_ml.host_name
    assert "schemas" in data["schema"]


def test_refresh_schema_succeeds(empty_ml, caplog):
    """refresh_schema() rewrites the cache and logs the transition."""
    cache_file = Path(empty_ml.working_dir) / "schema-cache.json"
    cache_file.unlink()

    with caplog.at_level(logging.INFO, logger="deriva_ml"):
        empty_ml.refresh_schema()

    assert cache_file.is_file()
    assert any("refreshed" in r.getMessage().lower() for r in caplog.records), (
        f"expected 'refreshed' in log; got {[r.getMessage() for r in caplog.records]}"
    )
