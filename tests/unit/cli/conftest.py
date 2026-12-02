"""Isolation for CLI tests that run entry points in-process.

``tests/unit/cli/test_run_notebook_cli.py`` calls ``cli.main()`` directly. That
sets process-global state the CLI expects to own for the rest of a real run:
environment variables (``DERIVA_ML_NOTEBOOK_PATH`` and, with
``--allow-dirty``, ``DERIVA_ML_ALLOW_DIRTY``) and Hydra's ``HydraConfig``
singleton. In a single-process test run that state leaks into later tests,
for example ``DerivaMLConfig`` then reads a half-populated ``HydraConfig``
and fails with ``MissingMandatoryValue: hydra.runtime.output_dir``.
"""

from __future__ import annotations

import os

import pytest
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig


@pytest.fixture(autouse=True)
def _restore_cli_process_state():
    """Restore ``os.environ`` and Hydra's global state after every CLI test.

    Yields:
        None. Restoration happens on teardown, even if the test fails.
    """
    saved_env = dict(os.environ)
    saved_hydra_cfg = HydraConfig.instance().cfg
    yield
    os.environ.clear()
    os.environ.update(saved_env)
    HydraConfig.instance().cfg = saved_hydra_cfg
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
