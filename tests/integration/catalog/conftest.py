"""Fixtures shared by the live catalog-clone tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.integration.ground_states import CatalogLease, GroundStates


@pytest.fixture
def dest_catalog(
    demo_catalog_ro: CatalogLease, ground_states: GroundStates, tmp_path: Path
) -> Iterator[CatalogLease]:
    """A private, schema-ready destination for cloning ``demo_catalog_ro``.

    ``BagCatalogLoader`` requires the destination to already hold the source's
    model. The lease is a copy of the ``empty`` ground state (deriva-ml schema
    and domain schema); the source's remaining tables (feature association
    tables, vocabularies, asset tables) are cloned in without data, so the
    destination holds no rows beyond the ground state's sentinels.

    Args:
        demo_catalog_ro: The shared read-only source.
        ground_states: The session's ground-state manager.
        tmp_path: Per-test directory for the lease's working files.

    Yields:
        The destination lease (``.ml.catalog`` is the ``ErmrestCatalog``), deleted
        at teardown.
    """
    lease = ground_states.lease("empty", tmp_path / "dest")
    try:
        demo_catalog_ro.ml.catalog.clone_catalog(
            dst_catalog=lease.ml.catalog,
            copy_data=False,
            copy_annotations=True,
            copy_policy=False,
            truncate_after=False,
        )
        yield lease
    finally:
        ground_states.release(lease)
