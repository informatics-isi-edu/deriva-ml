"""Server-free tests for offline-mode ``DerivaML.__init__`` error paths.

The live online-then-offline round trip is in
``tests/integration/core/test_offline_mode_smoke.py``.
"""

from __future__ import annotations

import pytest

from deriva_ml import ConnectionMode, DerivaML
from deriva_ml.core.exceptions import DerivaMLConfigurationError
from deriva_ml.core.schema_cache import SchemaCache


def test_offline_without_cache_raises(tmp_path):
    """Offline init against a workspace with no cache file raises ``DerivaMLConfigurationError``."""
    with pytest.raises(DerivaMLConfigurationError) as ei:
        DerivaML(
            hostname="example.org",
            catalog_id="1",
            mode=ConnectionMode.offline,
            working_dir=tmp_path,
        )
    assert "offline" in str(ei.value).lower()
    assert "cache" in str(ei.value).lower()


def test_offline_hostname_mismatch_raises(tmp_path):
    """A cache written for host A is refused by an offline init for host B."""
    SchemaCache(tmp_path).write(
        snapshot_id="fake-snap",
        hostname="host-a.example.org",
        catalog_id="99",
        ml_schema="deriva-ml",
        schema={
            "schemas": {
                "deriva-ml": {
                    "schema_name": "deriva-ml",
                    "tables": {},
                    "annotations": {},
                    "comment": None,
                },
            },
            "acls": {},
            "annotations": {},
        },
    )

    with pytest.raises(DerivaMLConfigurationError) as ei:
        DerivaML(
            hostname="host-b.example.org",
            catalog_id="99",
            mode=ConnectionMode.offline,
            working_dir=tmp_path,
        )
    msg = str(ei.value)
    assert "host-a.example.org" in msg
    assert "host-b.example.org" in msg
