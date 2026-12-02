"""Catalog fixtures for the integration tier.

The fixtures are defined in ``tests/integration/fixtures.py`` and imported here
so that every test under ``tests/integration/`` can request them and no unit
test can.
"""

from .fixtures import (  # noqa: F401
    demo_bag_ro,
    demo_catalog,
    demo_catalog_ro,
    deriva_test_server,
    empty_catalog,
    empty_ml,
    ground_states,
)
