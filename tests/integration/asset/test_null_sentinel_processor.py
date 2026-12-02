"""Live tests: the upload spec built for asset tables wires NullSentinelProcessor."""

from __future__ import annotations


def test_asset_table_upload_spec_includes_null_sentinel_processor_when_metadata_present(empty_ml):
    """Upload spec for an asset table with metadata wires the processor."""
    from deriva_ml import BuiltinTypes, ColumnDefinition
    from deriva_ml.core.upload_layout import asset_table_upload_spec

    # Create an asset table with a metadata column — expect the processor wired.
    empty_ml.create_asset(
        "NullSentinelMetaAsset",
        column_defs=[ColumnDefinition(name="foo", type=BuiltinTypes.int4)],
    )
    spec = asset_table_upload_spec(empty_ml.model, "NullSentinelMetaAsset")
    pre = spec.get("pre_processors", [])
    types = [p.get("processor_type") for p in pre]
    assert any(t and t.endswith("NullSentinelProcessor") for t in types), (
        f"pre_processors must wire NullSentinelProcessor; got {pre}"
    )


def test_asset_table_upload_spec_omits_pre_processors_when_no_metadata(empty_ml):
    """Asset tables with zero metadata columns don't need the processor."""
    from deriva_ml.core.upload_layout import asset_table_upload_spec

    # Execution_Asset is a built-in ML asset table with zero user metadata
    # columns — a clean canonical example.
    spec = asset_table_upload_spec(empty_ml.model, "Execution_Asset")
    assert "pre_processors" not in spec or not spec["pre_processors"]


def test_asset_table_upload_spec_has_use_pre_allocated_rid_flag(empty_ml):
    from deriva_ml import BuiltinTypes, ColumnDefinition
    from deriva_ml.core.upload_layout import asset_table_upload_spec

    empty_ml.create_asset(
        "UsePreAllocatedFlagTest",
        column_defs=[ColumnDefinition(name="foo", type=BuiltinTypes.int4)],
    )
    spec = asset_table_upload_spec(empty_ml.model, "UsePreAllocatedFlagTest")
    assert spec.get("use_pre_allocated_rid") is True


def test_asset_table_upload_spec_file_pattern_captures_rid(empty_ml):
    from deriva_ml import BuiltinTypes, ColumnDefinition
    from deriva_ml.core.upload_layout import asset_table_upload_spec

    empty_ml.create_asset(
        "UsePreAllocatedRegexTest",
        column_defs=[ColumnDefinition(name="foo", type=BuiltinTypes.int4)],
    )
    spec = asset_table_upload_spec(empty_ml.model, "UsePreAllocatedRegexTest")
    pattern = spec["file_pattern"]
    # Regex must contain a (?P<RID>...) named group.
    assert "(?P<RID>" in pattern, f"file_pattern missing RID capture: {pattern}"


def test_asset_table_upload_spec_column_map_includes_rid(empty_ml):
    from deriva_ml import BuiltinTypes, ColumnDefinition
    from deriva_ml.core.upload_layout import asset_table_upload_spec

    empty_ml.create_asset(
        "UsePreAllocatedColumnMapTest",
        column_defs=[ColumnDefinition(name="foo", type=BuiltinTypes.int4)],
    )
    spec = asset_table_upload_spec(empty_ml.model, "UsePreAllocatedColumnMapTest")
    assert spec["column_map"].get("RID") == "{RID}"
