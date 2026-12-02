"""Fixtures shared by the live catalog-clone tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.integration.ground_states import CatalogLease, GroundStates


def _schema_ready_dest(source: CatalogLease, ground_states: GroundStates, working_dir: Path) -> Iterator[CatalogLease]:
    """Lease an ``empty`` catalog and give it ``source``'s full model, without data.

    Args:
        source: The lease whose model the destination copies.
        ground_states: The session's ground-state manager.
        working_dir: Directory for the lease's working files.

    Yields:
        The destination lease, deleted afterwards.
    """
    lease = ground_states.lease("empty", working_dir)
    try:
        source.ml.catalog.clone_catalog(
            dst_catalog=lease.ml.catalog,
            copy_data=False,
            copy_annotations=True,
            copy_policy=False,
            truncate_after=False,
        )
        yield lease
    finally:
        ground_states.release(lease)


@pytest.fixture
def dest_catalog(demo_catalog_ro: CatalogLease, ground_states: GroundStates, tmp_path: Path) -> Iterator[CatalogLease]:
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
    yield from _schema_ready_dest(demo_catalog_ro, ground_states, tmp_path / "dest")


@pytest.fixture
def writable_dest_catalog(
    demo_catalog: CatalogLease, ground_states: GroundStates, tmp_path: Path
) -> Iterator[CatalogLease]:
    """A schema-ready destination for cloning the private, writable ``demo_catalog``.

    For tests that add rows to the source before cloning it. Built like
    :func:`dest_catalog`.

    Args:
        demo_catalog: The test's private, writable source.
        ground_states: The session's ground-state manager.
        tmp_path: Per-test directory for the lease's working files.

    Yields:
        The destination lease, deleted at teardown.
    """
    yield from _schema_ready_dest(demo_catalog, ground_states, tmp_path / "dest")
