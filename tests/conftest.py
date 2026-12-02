"""Run-level guards and process hygiene for the whole suite.

Catalog fixtures live in ``tests/integration/conftest.py``, so only tests under
``tests/integration/`` can reach a Deriva server. This module:

- refuses to start unless ``DERIVA_HOST`` names a local server;
- marks every test under ``tests/integration/`` as ``integration`` and fails
  collection if a test sits outside the two tiers;
- resets process-wide state between tests.

Configuration:
    DERIVA_HOST: The local test server (default ``localhost``).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from .host_guard import HostNotAllowedError, check_test_host


def pytest_configure(config: pytest.Config) -> None:
    """Refuse to start unless ``DERIVA_HOST`` names a local Deriva server.

    The suite creates and deletes catalogs, so it must never reach a shared
    server such as eye-ai.

    Args:
        config: The pytest configuration object.

    Raises:
        pytest.UsageError: If ``DERIVA_HOST`` is set to a non-local host.
    """
    try:
        check_test_host(os.environ.get("DERIVA_HOST", "localhost"))
    except HostNotAllowedError as e:
        raise pytest.UsageError(str(e)) from None


TESTS_DIR = Path(__file__).parent
UNIT_DIR = TESTS_DIR / "unit"
INTEGRATION_DIR = TESTS_DIR / "integration"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark the integration tier and keep every test in one of the two tiers.

    ``-m "not integration"`` then selects exactly the tests that run with no
    Deriva server (the unit tier CI runs) plus the ``src`` doctests.

    Args:
        config: The pytest configuration object.
        items: The collected test items, marked in place.

    Raises:
        pytest.UsageError: If a ``test_*.py`` module under ``tests/`` sits
            outside ``tests/unit/`` and ``tests/integration/`` (doctests in
            ``tests/helpers/`` are fine).
    """
    stray = []
    for item in items:
        path = Path(item.path)
        if path.is_relative_to(INTEGRATION_DIR):
            item.add_marker(pytest.mark.integration)
        elif path.name.startswith("test_") and path.is_relative_to(TESTS_DIR) and not path.is_relative_to(UNIT_DIR):
            stray.append(item.nodeid)
    if stray:
        raise pytest.UsageError("tests must live in tests/unit/ or tests/integration/:\n  " + "\n  ".join(stray))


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
