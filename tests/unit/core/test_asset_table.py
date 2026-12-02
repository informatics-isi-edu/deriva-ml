"""Server-free test of the ``AssetTableDef`` shape that ``DerivaML.create_asset_table`` relies on."""

from deriva_ml.core.definitions import AssetTableDef, BuiltinTypes, ColumnDefinition


class TestAssetTableDefShape:
    """Unit: the AssetTableDef contract create_asset_table relies on."""

    def test_hatrac_columns_auto_generated(self):
        """AssetTableDef.to_dict() carries the 5 standard hatrac columns."""
        d = AssetTableDef(schema_name="s", name="Widget_File").to_dict()
        names = [c["name"] for c in d["column_definitions"]]
        for required in ("URL", "Filename", "Length", "MD5", "Description"):
            assert required in names, f"missing standard column {required}"

    def test_additional_columns_extend_shape(self):
        """columns= extends, not replaces, the standard hatrac shape."""
        extra = ColumnDefinition(name="Frame_Count", type=BuiltinTypes.int4)
        d = AssetTableDef(schema_name="s", name="Widget_File", columns=[extra]).to_dict()
        names = [c["name"] for c in d["column_definitions"]]
        assert "Frame_Count" in names
        for required in ("URL", "Filename", "Length", "MD5", "Description"):
            assert required in names
