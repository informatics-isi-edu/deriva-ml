"""Tests for DerivaML.create_asset_table (issue #74).

The public method promotes the canonical asset-table wiring (the
internal ``schema.create_schema.create_asset_table`` used at catalog
bootstrap) to a user-facing ``DerivaML`` method: the five standard
hatrac columns, the ``<Asset>_Asset_Type`` tag association, the
``<Asset>_Execution`` association carrying the ``Asset_Role`` FK, and
the standard Chaise asset annotations -- plus ``additional_columns``
for domain extensions. Validation-by-construction: a table created
this way always satisfies ``model.is_asset``.

The server-free ``AssetTableDef`` shape tests are in
``tests/unit/core/test_asset_table.py``.
"""

import pytest

from deriva_ml import DerivaMLException
from deriva_ml.core.definitions import BuiltinTypes, ColumnDefinition


class TestCreateAssetTable:
    """Integration: DerivaML.create_asset_table against the test catalog."""

    def test_create_asset_table_full_shape(self, empty_ml):
        ml = empty_ml
        table = ml.create_asset_table(
            "Scan_File",
            additional_columns=[
                ColumnDefinition(name="Scanner_Model", type=BuiltinTypes.text),
            ],
            comment="Raw scanner output files.",
        )
        # The created table satisfies the asset contract (hatrac columns,
        # NOT NULL constraints, URL asset annotation).
        assert ml.model.is_asset("Scan_File")
        # Domain extension column present.
        assert "Scanner_Model" in [c.name for c in table.columns]
        # Asset_Type tag association exists.
        assoc_type = ml.model.name_to_table("Scan_File_Asset_Type")
        assert ml.model.is_association(assoc_type)
        # Execution association exists and carries the Asset_Role FK.
        assoc_exec = ml.model.name_to_table("Scan_File_Execution")
        assert ml.model.is_association(assoc_exec, max_arity=3, pure=False)
        assert "Asset_Role" in [c.name for c in assoc_exec.columns]

    def test_create_asset_table_duplicate_raises(self, empty_ml):
        ml = empty_ml
        ml.create_asset_table("Dup_File", update_navbar=False)
        with pytest.raises(DerivaMLException):
            ml.create_asset_table("Dup_File", update_navbar=False)

    def test_create_asset_table_no_hatrac(self, empty_ml):
        """use_hatrac=False still yields a valid asset table (plain URL column)."""
        ml = empty_ml
        ml.create_asset_table("Plain_File", use_hatrac=False, update_navbar=False)
        assert ml.model.is_asset("Plain_File")
