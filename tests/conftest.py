"""Pytest configuration and shared fixtures.

This module provides a hierarchical fixture system optimized for test performance:

Session-Scoped (created once per test session):
    - catalog_host: Test server hostname
    - catalog_manager: CatalogManager instance that owns the test catalog

Function-Scoped (reset per test):
    - deriva_catalog: Legacy fixture for compatibility (uses catalog_manager)
    - test_ml: Clean DerivaML instance with empty catalog
    - populated_catalog: DerivaML instance with subjects/images
    - catalog_with_datasets: Full dataset hierarchy

The key optimization is that catalog creation (~5-10 seconds) happens once per
session, while table-level reset (~0.1-0.5 seconds) happens between tests.

Configuration:
    DERIVA_HOST: Environment variable for test server (default: localhost)
    DERIVA_TEST_SCOPE: Set to "function" to create fresh catalog per test (slower)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from deriva_ml import DerivaML

from .catalog_manager import CatalogManager, CatalogState
from .host_guard import HostNotAllowedError, check_test_host

# Template-backed catalog fixtures (restructure step 2). Imported here so every
# test module can use them until step 3 moves integration tests under
# tests/integration/.
from .integration.fixtures import (  # noqa: F401
    connect_test_server,
    demo_bag_ro,
    demo_catalog,
    demo_catalog_ro,
    deriva_test_server,
    empty_catalog,
    empty_ml,
    ground_states,
)
from .integration.server import DerivaTestServer, TestServerUnavailableError
from .test_utils import (
    create_jupyter_kernel,
    destroy_jupyter_kernel,
)

if TYPE_CHECKING:
    from deriva_ml.dataset.dataset import Dataset
    from deriva_ml.demo_catalog import DatasetDescription


# =============================================================================
# Run-level guards
# =============================================================================


def pytest_configure(config: pytest.Config) -> None:
    """Refuse to start unless ``DERIVA_HOST`` names a local Deriva server.

    The suite creates and deletes catalogs, so it must never reach a shared
    server such as eye-ai. Every module that reads ``DERIVA_HOST`` (directly
    or through ``catalog_host``) is covered by this one check.

    Args:
        config: The pytest configuration object.

    Raises:
        pytest.UsageError: If ``DERIVA_HOST`` is set to a non-local host.
    """
    try:
        check_test_host(os.environ.get("DERIVA_HOST", "localhost"))
    except HostNotAllowedError as e:
        raise pytest.UsageError(str(e)) from None


LIVE_CATALOG_FIXTURES = frozenset({"catalog_host", "catalog_manager", "_schema_catalog", "deriva_test_server"})
"""Fixtures that reach a live Deriva server; every live-catalog fixture depends on one."""

UNIT_DIR = Path(__file__).parent / "unit"
INTEGRATION_DIR = Path(__file__).parent / "integration"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark every test that needs a live catalog as ``integration``.

    A test is live when it sits under ``tests/integration/`` or its fixture
    closure reaches a server fixture, so ``-m "not integration"`` selects
    exactly the tests that run with no Deriva server (the unit tier CI runs).
    Tests outside both trees that build their own catalog carry an explicit
    ``@pytest.mark.integration``.

    Args:
        config: The pytest configuration object.
        items: The collected test items, marked in place.

    Raises:
        pytest.UsageError: If a test under ``tests/unit/`` requests a
            live-catalog fixture.
    """
    misplaced = []
    for item in items:
        path = Path(item.path)
        live = LIVE_CATALOG_FIXTURES.intersection(getattr(item, "fixturenames", ()))
        if live and path.is_relative_to(UNIT_DIR):
            misplaced.append(f"{item.nodeid} ({', '.join(sorted(live))})")
        if live or path.is_relative_to(INTEGRATION_DIR):
            item.add_marker(pytest.mark.integration)
    if misplaced:
        raise pytest.UsageError(
            "tests under tests/unit/ must not reach a Deriva server; move these to tests/integration/:\n  "
            + "\n  ".join(misplaced)
        )


# =============================================================================
# Session-Scoped Fixtures (Created Once)
# =============================================================================


@pytest.fixture(scope="session")
def catalog_host() -> str:
    """Return the test host, after checking once that the client is logged in.

    A missing or expired login ends the run with the login command, instead
    of failing every live test separately at setup.
    """
    host = os.environ.get("DERIVA_HOST", "localhost")
    try:
        DerivaTestServer(host).preflight()
    except TestServerUnavailableError as e:
        pytest.exit(str(e), returncode=pytest.ExitCode.USAGE_ERROR)
    return host


@pytest.fixture(scope="session")
def catalog_manager(catalog_host: str) -> CatalogManager:
    """Create a session-scoped catalog manager.

    This is the core fixture that owns the test catalog. The catalog is
    created once at session start and destroyed at session end. Individual
    tests reset the catalog data without recreating the catalog itself.

    Yields:
        CatalogManager instance managing the test catalog.
    """
    manager = CatalogManager(catalog_host)
    print(f"\n🚀 Created session catalog {manager.catalog_id}")
    yield manager
    print(f"\n🗑️ Destroying session catalog {manager.catalog_id}")
    manager.destroy()


# =============================================================================
# Function-Scoped Fixtures (Reset Per Test)
# =============================================================================


@pytest.fixture(scope="function")
def deriva_catalog(catalog_manager: CatalogManager):
    """Create a demo ML instance for testing with schema, but no data.

    Legacy wrapper (``hostname``, ``catalog_id``, ``catalog``) over the
    session-scoped catalog; replaced by the template fixtures in step 2 of
    the test-suite restructure.

    Yields:
        A wrapper around the session catalog.
    """
    catalog_manager.reset()

    # Create an MLCatalog-compatible wrapper
    class SessionMLCatalog:
        """Wrapper providing MLCatalog interface over session catalog."""

        def __init__(self, manager: CatalogManager):
            self._manager = manager
            self.catalog = manager.catalog
            self.catalog_id = manager.catalog_id
            self.hostname = manager.hostname
            self.default_schema = manager.default_schema

        def cleanup(self) -> None:
            """No-op: session catalog is cleaned up at session end."""
            pass

        def reset_demo_catalog(self) -> None:
            """Reset catalog to clean state."""
            self._manager.reset()

    wrapper = SessionMLCatalog(catalog_manager)
    yield wrapper
    # Mark state as unknown since test may have modified catalog
    catalog_manager.state = CatalogState.POPULATED


@pytest.fixture(scope="function")
def test_ml(catalog_manager: CatalogManager, tmp_path: Path) -> DerivaML:
    """Create a clean DerivaML instance for testing.

    Resets the catalog before the test to ensure isolation.

    Yields:
        DerivaML instance with empty catalog.
    """
    catalog_manager.reset()
    ml = catalog_manager.get_ml_instance(tmp_path)
    yield ml
    # Mark state as unknown since test may have modified catalog
    # This ensures next test's reset() actually runs
    catalog_manager.state = CatalogState.POPULATED


@pytest.fixture(scope="function")
def populated_catalog(catalog_manager: CatalogManager, tmp_path: Path) -> DerivaML:
    """Create a DerivaML instance with populated data (subjects, images).

    Yields:
        DerivaML instance with populated domain schema.
    """
    catalog_manager.reset()
    ml = catalog_manager.ensure_populated(tmp_path)
    yield ml
    # Note: No after-test reset - next test's before-reset handles isolation


@pytest.fixture(scope="function")
def catalog_with_datasets(catalog_manager: CatalogManager, tmp_path: Path) -> tuple[DerivaML, DatasetDescription]:
    """Create a DerivaML instance with full dataset hierarchy.

    This fixture provides both the ML instance and the DatasetDescription
    that describes the created dataset hierarchy.

    Yields:
        Tuple of (DerivaML instance, DatasetDescription).
    """
    catalog_manager.reset()
    ml, dataset_desc = catalog_manager.ensure_datasets(tmp_path)
    yield ml, dataset_desc
    # Note: No after-test reset - next test's before-reset handles isolation


@pytest.fixture(scope="function")
def subject_partitioned_dataset(catalog_with_datasets, tmp_path: Path) -> tuple[DerivaML, "Dataset"]:
    """A dataset whose members are Subjects ONLY — Image is FK-reachable via
    Image.Subject, never a direct member. Exercises the FK-reachable feature-read
    path the denormalize union fixes.

    Mirrors ``create_demo_datasets`` (src/deriva_ml/demo_catalog.py) and
    ``CatalogManager.ensure_datasets`` (tests/catalog_manager.py) for the
    workflow / execution / create_dataset / add_dataset_members / commit calls.

    Returns:
        Tuple of (DerivaML instance, Dataset).
    """
    from deriva_ml import ExecutionConfiguration

    ml, _desc = catalog_with_datasets

    # Choose Subjects that actually HAVE Images, so the FK-reachable Image set is
    # non-empty. Fetch Image rows, collect their Subject FK values, and pick a
    # couple of Subjects that appear there. RIDs come from the live catalog
    # — never literals.
    image_rows = ml._domain_path().tables["Image"].entities().fetch()
    subjects_with_images = {row["Subject"] for row in image_rows if row["Subject"] is not None}
    assert len(subjects_with_images) >= 2, (
        f"Demo catalog should have >=2 Subjects with Images, got {len(subjects_with_images)}"
    )
    subject_rids = list(subjects_with_images)[:2]

    # Create the subject-partitioned dataset via an execution, exactly as
    # ensure_datasets does, then add ONLY Subject members (no Image members —
    # that is the whole point: Images become FK-reachable, not direct members).
    workflow = ml.create_workflow(name="Subject Partitioned Dataset", workflow_type="Test Workflow")
    execution = ml.create_execution(workflow=workflow, configuration=ExecutionConfiguration())
    with execution.execute() as exe:
        ds = exe.create_dataset(
            dataset_types=[],
            description="Subject-partitioned dataset (Subjects only; Image FK-reachable)",
        )
        ds.add_dataset_members({"Subject": subject_rids}, description="Subjects only")
    execution.commit_output_assets()

    return ml, ds


@pytest.fixture(scope="function")
def dataset_test(catalog_manager: CatalogManager, tmp_path: Path) -> SessionMLDatasetCatalog:
    """Create a dataset test fixture with MLDatasetCatalog-compatible interface.

    This provides backward compatibility with tests expecting the MLDatasetCatalog
    interface (catalog.hostname, catalog.catalog_id, list_datasets, etc).

    Yields:
        SessionMLDatasetCatalog with dataset hierarchy.
    """
    catalog_manager.reset()
    ml, dataset_desc = catalog_manager.ensure_datasets(tmp_path)
    wrapper = SessionMLDatasetCatalog(catalog_manager, ml, dataset_desc)
    yield wrapper
    # Note: No after-test reset - next test's before-reset handles isolation


# =============================================================================
# Legacy Compatibility Fixtures
# =============================================================================


@pytest.fixture(scope="function")
def notebook_test(catalog_manager: CatalogManager, tmp_path: Path) -> DerivaML:
    """Create a DerivaML instance for notebook testing.

    Creates a Jupyter kernel and cleans up after the test.

    Yields:
        DerivaML instance for notebook testing.
    """
    catalog_manager.reset()
    create_jupyter_kernel("test_kernel", tmp_path)
    ml = catalog_manager.get_ml_instance(tmp_path)
    yield ml
    destroy_jupyter_kernel("test_kernel")


# =============================================================================
# Shared Workflow/Execution Fixtures
# =============================================================================


@pytest.fixture(scope="function")
def workflow_terms(test_ml):
    """Add common vocabulary terms needed for workflow/execution tests."""
    from deriva_ml import MLVocab as vc

    test_ml.add_term(vc.asset_type, "Test Model", description="Model for our Test workflow")
    test_ml.add_term(vc.workflow_type, "Test Workflow", description="A ML Workflow that uses Deriva ML API")
    return test_ml


# =============================================================================
# Utility Fixtures
# =============================================================================


@pytest.fixture(autouse=True)
def _reset_multirun_state_between_tests():
    """Clear the multirun singleton before and after every test.

    ``deriva_ml.execution.runner._multirun_state`` is a module-level
    singleton holding the active parent-execution context. A test that
    leaves a parent execution set would otherwise make the next test link
    new children to it (execution audit §C.S6). The reset is one in-process
    call, so it runs for every test rather than only the execution area.
    """
    from deriva_ml.execution.runner import reset_multirun_state

    reset_multirun_state()
    yield
    reset_multirun_state()


@pytest.fixture(autouse=True)
def log_test_boundaries():
    """Print test start/end markers for debugging."""
    print("\n--- Starting test ---")
    yield
    print("\n--- Ending test ---")


# =============================================================================
# Backward Compatibility: MLDatasetCatalog wrapper
# =============================================================================


class SessionMLDatasetCatalog:
    """Wrapper providing MLDatasetCatalog interface over session catalog.

    This class provides backward compatibility with tests that expect
    the MLDatasetCatalog interface (e.g., list_datasets, collect_rids).

    Attributes:
        catalog: MLCatalog-like object with hostname and catalog_id.
        ml_instance: The DerivaML instance.
        dataset_description: The DatasetDescription for the created hierarchy.
    """

    def __init__(
        self,
        manager: CatalogManager,
        ml_instance: DerivaML,
        dataset_description: DatasetDescription,
    ):
        self._manager = manager
        self.ml_instance = ml_instance
        self.dataset_description = dataset_description
        self.hostname = manager.hostname

        # Create a catalog-like object for backward compatibility
        class CatalogWrapper:
            """Wrapper providing catalog.hostname and catalog.catalog_id."""

            def __init__(inner_self):
                inner_self.hostname = manager.hostname
                inner_self.catalog_id = manager.catalog_id

        self.catalog = CatalogWrapper()

    def cleanup(self) -> None:
        """No-op: session catalog cleanup happens at session end."""
        pass

    def list_datasets(self, dataset_description: DatasetDescription) -> list[DatasetDescription]:
        """Return a list of all datasets in the hierarchy."""
        nested_datasets = [
            ds
            for dset_member in dataset_description.members.get("Dataset", [])
            for ds in self.list_datasets(dset_member)
        ]
        return [dataset_description] + nested_datasets

    def collect_rids(self, description: DatasetDescription) -> set[str]:
        """Collect RIDs for a dataset and its nested datasets."""
        rids = {description.dataset.dataset_rid}
        for member_type, member_descriptor in description.members.items():
            rids |= set(description.member_rids.get(member_type, []))
            if member_type == "Dataset":
                for dataset in member_descriptor:
                    rids |= self.collect_rids(dataset)
        return rids

    def reset_catalog(self) -> None:
        """Reset and recreate datasets."""
        self._manager.reset()
        # Note: This changes dataset RIDs, which may break some tests
        _, self.dataset_description = self._manager.ensure_datasets(self.ml_instance.working_dir)


@pytest.fixture(scope="function")
def ml_dataset_catalog(catalog_manager: CatalogManager, tmp_path: Path) -> SessionMLDatasetCatalog:
    """Create an MLDatasetCatalog-compatible fixture.

    This provides the same interface as MLDatasetCatalog for tests that
    need methods like list_datasets() and collect_rids().

    Yields:
        SessionMLDatasetCatalog with dataset hierarchy.
    """
    catalog_manager.reset()
    ml, dataset_desc = catalog_manager.ensure_datasets(tmp_path)
    wrapper = SessionMLDatasetCatalog(catalog_manager, ml, dataset_desc)
    yield wrapper
