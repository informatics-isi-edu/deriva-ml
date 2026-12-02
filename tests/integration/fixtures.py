"""Catalog fixtures for integration tests, backed by per-session ground states.

Every catalog a test gets here is private to it (or, for ``*_ro``, to its
module), so there is no ``reset()``: a test that needs a clean state gets a
new copy, and the copy is deleted at teardown.

=================  ========  ===================================================
fixture            scope     what you get
=================  ========  ===================================================
``empty_catalog``  function  a fresh copy of the ``empty`` ground state
``empty_ml``       function  ``empty_catalog.ml`` (drop-in for ``test_ml``)
``demo_catalog``   function  a fresh copy of the ``demo`` ground state
``demo_catalog_ro`` module   one ``demo`` copy shared by a module that only
                             reads it; teardown fails if the catalog changed
``demo_bag_ro``    module    the demo top dataset (current version) downloaded
                             and materialized once from ``demo_catalog_ro``
=================  ========  ===================================================

Each lease is a :class:`~tests.integration.ground_states.CatalogLease` with
``hostname``, ``catalog_id``, ``ml`` and, for ``demo``, ``dataset_description``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from deriva_ml.dataset.dataset_bag import DatasetBag
from tests.host_guard import check_test_host

from .ground_states import CatalogLease, GroundStates
from .server import DerivaTestServer, TestServerUnavailableError


def connect_test_server() -> DerivaTestServer:
    """Connect to the configured local test server, or end the run with the reason.

    Returns:
        The connected server.
    """
    host = os.environ.get("DERIVA_HOST", "localhost")
    check_test_host(host)
    try:
        return DerivaTestServer.connect(host)
    except TestServerUnavailableError as e:
        pytest.exit(str(e), returncode=pytest.ExitCode.USAGE_ERROR)


@pytest.fixture(scope="session")
def deriva_test_server() -> Iterator[DerivaTestServer]:
    """The session's local Deriva server (login checked once, stale leftovers purged).

    Yields:
        The connected :class:`DerivaTestServer`; every catalog it still holds is
        deleted at session end.
    """
    server = connect_test_server()
    yield server
    server.close()


@pytest.fixture(scope="session")
def ground_states(
    deriva_test_server: DerivaTestServer, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[GroundStates]:
    """Lazily built ``empty`` / ``demo`` ground states for this session.

    Yields:
        The :class:`GroundStates` manager; its templates are dropped at
        session end.
    """
    states = GroundStates(deriva_test_server, tmp_path_factory.mktemp("ground-states"))
    yield states
    states.close()


def _lease(states: GroundStates, state: str, working_dir: Path) -> Iterator[CatalogLease]:
    lease = states.lease(state, working_dir)
    try:
        yield lease
    finally:
        states.release(lease)


@pytest.fixture
def empty_catalog(ground_states: GroundStates, tmp_path: Path) -> Iterator[CatalogLease]:
    """A private copy of the ``empty`` ground state; mutate freely.

    Yields:
        The lease, deleted at teardown.
    """
    yield from _lease(ground_states, "empty", tmp_path / "ml")


@pytest.fixture
def empty_ml(empty_catalog: CatalogLease):
    """``DerivaML`` on a private ``empty`` catalog (the replacement for ``test_ml``).

    Returns:
        The lease's ``DerivaML`` instance.
    """
    return empty_catalog.ml


@pytest.fixture
def demo_catalog(ground_states: GroundStates, tmp_path: Path) -> Iterator[CatalogLease]:
    """A private copy of the ``demo`` ground state; mutate freely.

    Yields:
        The lease, deleted at teardown.
    """
    yield from _lease(ground_states, "demo", tmp_path / "ml")


@pytest.fixture(scope="module")
def demo_catalog_ro(
    ground_states: GroundStates, tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> Iterator[CatalogLease]:
    """One ``demo`` copy shared by every test in a module that only reads it.

    Its ``DerivaML`` cache is shared too, so repeated bag downloads of the same
    dataset version hit the cache. Teardown fails the module if the catalog's
    snaptime moved, i.e. if any test wrote to it; such tests belong on
    ``demo_catalog``.

    Yields:
        The shared lease, deleted at module teardown.
    """
    lease = ground_states.lease("demo", tmp_path_factory.mktemp("demo-ro"))
    before = lease.snaptime()
    try:
        yield lease
        after = lease.snaptime()
    finally:
        ground_states.release(lease)
    if after != before:
        pytest.fail(
            f"{request.module.__name__} modified its shared demo_catalog_ro (snaptime {before} -> {after}); "
            "tests that write must use demo_catalog."
        )


@pytest.fixture(scope="module")
def demo_bag_ro(demo_catalog_ro: CatalogLease) -> DatasetBag:
    """The demo top dataset at its current version, downloaded and materialized once per module.

    Read-only by contract, like ``demo_catalog_ro``: tests must not delete its
    cache entry or change files under ``bag.path``. Tests that exercise cache
    deletion or re-download use ``demo_catalog`` and download their own bag.

    Returns:
        The materialized :class:`~deriva_ml.dataset.dataset_bag.DatasetBag`.
    """
    top = demo_catalog_ro.dataset_description.dataset
    return top.download_dataset_bag(top.current_version, use_minid=False)
