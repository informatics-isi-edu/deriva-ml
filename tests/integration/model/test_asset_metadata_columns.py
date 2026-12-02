"""Tests for DerivaModel.asset_metadata_columns (read-only, on the shared demo catalog)."""

from __future__ import annotations

import pytest


def test_asset_metadata_columns_returns_column_objects(demo_catalog_ro):
    """For an asset table with metadata cols, returns sorted Column objects."""
    # Use Execution_Metadata which is a known asset table with known columns.
    # We're not checking specific columns here; we're checking shape.
    cols = demo_catalog_ro.ml.model.asset_metadata_columns("Execution_Metadata")
    assert isinstance(cols, list)
    for c in cols:
        assert hasattr(c, "name")
        assert hasattr(c, "nullok")


def test_asset_metadata_columns_sorted_by_name(demo_catalog_ro):
    cols = demo_catalog_ro.ml.model.asset_metadata_columns("Execution_Metadata")
    names = [c.name for c in cols]
    assert names == sorted(names)


def test_asset_metadata_columns_excludes_standard_asset_columns(demo_catalog_ro):
    """Must not include Filename, URL, Length, MD5, Description, or system columns."""
    cols = demo_catalog_ro.ml.model.asset_metadata_columns("Execution_Metadata")
    names = {c.name for c in cols}
    for forbidden in ("Filename", "URL", "Length", "MD5", "Description", "RID", "RCT", "RMT", "RCB", "RMB"):
        assert forbidden not in names


def test_asset_metadata_columns_matches_asset_metadata_set(demo_catalog_ro):
    """The column-object list names must equal asset_metadata()'s set."""
    cols = demo_catalog_ro.ml.model.asset_metadata_columns("Execution_Metadata")
    names = {c.name for c in cols}
    assert names == demo_catalog_ro.ml.model.asset_metadata("Execution_Metadata")


def test_asset_metadata_columns_raises_for_non_asset_table(demo_catalog_ro):
    from deriva_ml.core.exceptions import DerivaMLTableTypeError

    with pytest.raises(DerivaMLTableTypeError):
        demo_catalog_ro.ml.model.asset_metadata_columns("Workflow")  # not an asset
