"""Shared fixtures for ``tests/integration/schema/``.

The read-only model assertions (FK conventions, the Dataset_Execution version
FK, the Directory_Dataset table) look at the schema ``create_ml_catalog``
generates. The ``empty`` ground state is exactly that, so they read a shared
copy of it instead of creating a catalog of their own.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from tests.integration.ground_states import CatalogLease, GroundStates


@pytest.fixture(scope="module")
def empty_ro(
    ground_states: GroundStates, tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> Iterator[CatalogLease]:
    """One ``empty`` copy shared by a module that only reads its model.

    Yields:
        The shared lease, deleted at module teardown. Teardown fails the module
        if the catalog's snaptime moved; tests that write use ``empty_catalog``.
    """
    lease = ground_states.lease("empty", tmp_path_factory.mktemp("empty-ro"))
    before = lease.snaptime()
    try:
        yield lease
        after = lease.snaptime()
    finally:
        ground_states.release(lease)
    if after != before:
        pytest.fail(
            f"{request.module.__name__} modified its shared empty_ro (snaptime {before} -> {after}); "
            "tests that write must use empty_catalog."
        )


@pytest.fixture(scope="module")
def ml_model(empty_ro: CatalogLease):
    """The introspected catalog model of the shared ``empty`` copy."""
    return empty_ro.ml.model.model


@pytest.fixture(scope="module")
def ml_schema(empty_ro: CatalogLease) -> str:
    """The name of the deriva-ml schema in the shared copy."""
    return empty_ro.ml.ml_schema
