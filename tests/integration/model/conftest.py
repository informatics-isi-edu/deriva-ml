"""Shared fixtures for ``tests/model/``.

``materialized_bag_with_feature`` serves the bag-view tests in
``test_catalog.py``. It still sits on the legacy ``catalog_manager`` and moves
to the template fixtures when the model area is restructured (step 3 of
``docs/specs/2026-12-01-test-suite-restructure-design.md``).
"""

from __future__ import annotations

import dataclasses

import pytest


@dataclasses.dataclass
class MaterializedBagFixture:
    """Container for a downloaded + materialized bag with feature data."""

    ml: object
    bag: object
    feature_name: str
    target_table: str = "Image"


@pytest.fixture
def materialized_bag_with_feature(catalog_manager, tmp_path):
    """Download the demo top dataset as a materialized bag with Image/Quality feature values.

    Yields:
        MaterializedBagFixture with .ml, .bag, .feature_name, .target_table.
    """
    catalog_manager.reset()
    ml, dataset_desc = catalog_manager.ensure_datasets(tmp_path)
    dataset = dataset_desc.dataset
    bag = dataset.download_dataset_bag(version=dataset.current_version, use_minid=False)
    yield MaterializedBagFixture(ml=ml, bag=bag, feature_name="Quality", target_table="Image")
