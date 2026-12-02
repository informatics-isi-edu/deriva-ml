"""Live round trip for cache-backed offline mode: online once, then offline.

Offline init is only possible after an online run has populated
``<working_dir>/schema-cache.json``. This one test covers the whole
contract: the string mode is coerced, the offline instance reads the cache
with a ``CatalogStub`` in place of a catalog, the model is usable for schema
inspection, and anything that reaches for the network is refused. The
server-free offline error paths are in ``tests/unit/core/test_offline_init.py``.
"""

from __future__ import annotations

import pytest

from deriva_ml import ConnectionMode, DerivaML
from deriva_ml.core.catalog_stub import CatalogStub
from deriva_ml.core.exceptions import DerivaMLOfflineError, DerivaMLReadOnlyError


def test_offline_mode_end_to_end_usage(empty_catalog, tmp_path):
    """After going online-then-offline, the instance is usable for schema inspection
    and rejects any catalog access."""
    workspace = tmp_path / "offline-workspace"

    # Phase 1: online init (mode given as a string) populates the cache.
    ml_online = DerivaML(
        hostname=empty_catalog.hostname,
        catalog_id=empty_catalog.catalog_id,
        working_dir=workspace,
        mode="online",
    )
    assert (workspace / "schema-cache.json").is_file()

    # Phase 2: offline init reads the cache with no network.
    ml_offline = DerivaML(
        hostname=empty_catalog.hostname,
        catalog_id=empty_catalog.catalog_id,
        working_dir=workspace,
        mode="offline",
    )
    assert ml_offline.mode is ConnectionMode.offline

    # The catalog is a stub, not a real ErmrestCatalog.
    assert isinstance(ml_offline.catalog, CatalogStub), f"expected CatalogStub, got {type(ml_offline.catalog).__name__}"

    # Schema names survive the round trip through the cache.
    assert ml_offline.model.ml_schema == ml_online.model.ml_schema
    assert ml_offline.model.default_schema == ml_online.model.default_schema
    assert set(ml_offline.model.domain_schemas) == set(ml_online.model.domain_schemas)

    # Model methods that walk the cached schema work.
    offline_assets = {t.name for t in ml_offline.model.find_assets()}
    online_assets = {t.name for t in ml_online.model.find_assets()}
    assert offline_assets == online_assets

    # Any reach-through to the catalog raises DerivaMLReadOnlyError.
    with pytest.raises(DerivaMLReadOnlyError) as ei:
        ml_offline.catalog.getCatalogModel()
    assert "offline" in str(ei.value).lower()
    assert "getCatalogModel" in str(ei.value)

    # Online-only operations raise DerivaMLOfflineError (a different
    # exception from the stub's: online-only operation vs. write to a
    # read-only resource).
    with pytest.raises(DerivaMLOfflineError) as ei:
        ml_offline.refresh_schema()
    assert "online" in str(ei.value).lower()
