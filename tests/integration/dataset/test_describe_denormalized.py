"""Live tests for describe_denormalized() and estimate_denormalized_size().

The tests that need no server (mixin signature, datapath aggregate API) are in
``tests/unit/dataset/test_describe_denormalized.py``.

Note: ``DerivaML.estimate_denormalized_size`` (mixin, catalog-wide) returns
the legacy shape (columns, join_path, tables, total_rows, total_asset_bytes,
total_asset_size) aligned with ``estimate_bag_size``.
``Dataset.describe_denormalized`` / ``DatasetBag.describe_denormalized``
delegate to ``Denormalizer.describe`` and return the spec §5 shape
(row_per, row_per_source, row_per_candidates, columns, include_tables, via,
join_path, transparent_intermediates, ambiguities, estimated_row_count,
anchors, source).

Everything except the exact-estimate case only reads, so it shares one
``demo_catalog_ro``; the exact-estimate case builds its own dataset on
``demo_catalog``.
"""

from __future__ import annotations

from deriva_ml.execution.execution import ExecutionConfiguration


class TestMixinIntegration:
    """``DerivaML.estimate_denormalized_size`` against the demo catalog."""

    def test_mixin_returns_valid_structure(self, demo_catalog_ro):
        """The legacy-shape dict has every key, typed columns, and per-table counts."""
        info = demo_catalog_ro.ml.estimate_denormalized_size(["Image", "Observation", "Subject"])

        for key in ("columns", "join_path", "tables", "total_rows", "total_asset_bytes", "total_asset_size"):
            assert key in info

        # Columns: non-empty list of (name, type) tuples.
        assert len(info["columns"]) > 0
        for col in info["columns"]:
            assert isinstance(col, tuple)
            assert len(col) == 2
            assert all(isinstance(part, str) for part in col)

        # Join path covers every requested table.
        assert {"Image", "Observation", "Subject"} <= set(info["join_path"])
        assert isinstance(info["total_rows"], int)
        assert info["total_rows"] > 0

        # Per-table entries; some association tables may legitimately have 0 rows.
        assert {"Image", "Observation", "Subject"} <= set(info["tables"])
        assert any(t["row_count"] > 0 for t in info["tables"].values())
        for table_name, table_info in info["tables"].items():
            assert isinstance(table_info["row_count"], int)
            assert table_info["row_count"] >= 0, f"{table_name} has negative row count"
            assert isinstance(table_info["is_asset"], bool)
            assert isinstance(table_info["asset_bytes"], int)
            assert table_info["asset_bytes"] >= 0
            if not table_info["is_asset"]:
                assert table_info["asset_bytes"] == 0, f"non-asset {table_name} must report asset_bytes 0"
        assert info["tables"]["Image"]["is_asset"] is True


class TestDatasetDescribeDenormalized:
    """``Dataset.describe_denormalized`` (spec §5 shape, 12 keys)."""

    SPEC_KEYS = {
        "row_per",
        "row_per_source",
        "row_per_candidates",
        "columns",
        "include_tables",
        "via",
        "join_path",
        "transparent_intermediates",
        "ambiguities",
        "estimated_row_count",
        "anchors",
        "source",
    }

    def test_dataset_returns_spec_keys(self, demo_catalog_ro):
        """Dataset.describe_denormalized() returns all spec §5 keys."""
        info = demo_catalog_ro.dataset_description.dataset.describe_denormalized(["Image"])

        missing = self.SPEC_KEYS - set(info.keys())
        assert not missing, f"Plan dict missing keys: {missing}"

        assert isinstance(info["columns"], list)
        assert len(info["columns"]) > 0
        assert "Image" in info["include_tables"]
        assert isinstance(info["join_path"], list)
        assert info["ambiguities"] == []
        assert info["anchors"]["total"] > 0
        assert info["anchors"]["by_type"]
        assert isinstance(info["source"], str)

    def test_dataset_reports_ambiguity_without_raising(self, demo_catalog_ro):
        """describe_denormalized reports the Image→Subject diamond in the dict; it never raises."""
        info = demo_catalog_ro.dataset_description.dataset.describe_denormalized(["Image", "Subject"])

        assert len(info["ambiguities"]) == 1
        ambiguity = info["ambiguities"][0]
        assert ambiguity["type"] == "multiple_paths"
        assert (ambiguity["from"], ambiguity["to"]) == ("Image", "Subject")
        assert "Image → Observation → Subject" in ambiguity["paths"]
        assert "Observation" in ambiguity["suggestions"]["add_to_via"]


class TestEstimatedRowCount:
    """Regression tests for ``estimated_row_count`` in ``describe()``.

    The spec §5 plan-dict field surfaced as finding A02 of the 2026-05-21 e2e
    Analyst arc (preflight returned 0 while the actual fetch returned rows).

    Contract pinned here:

    - Every anchor sits at ``row_per`` -> the estimate is exact (anchor count).
    - Any anchor table is downstream of ``row_per`` via an FK chain -> the
      estimate is ``None`` with a ``reason`` (honest: unknown without a
      catalog query), never a silent 0.
    """

    def test_estimate_exact_when_anchor_is_row_per(self, demo_catalog):
        """A dataset whose only members are Images has an exact estimate for ``row_per='Image'``.

        The demo hierarchy only has mixed-anchor datasets (Subject and Dataset
        anchors reach Image downstream), so the exact branch needs a dataset
        of Image members only; this test creates one.
        """
        ml = demo_catalog.ml
        image_table = ml.pathBuilder().schemas[ml.default_schema].tables["Image"]
        image_rids = [row["RID"] for row in image_table.entities().fetch()]
        assert len(image_rids) >= 3, "Demo data should have Images"
        chosen = image_rids[:3]

        workflow = ml.create_workflow(name="Image-only dataset", workflow_type="Test Workflow", description="x")
        execution = ml.create_execution(ExecutionConfiguration(description="Image-only dataset", workflow=workflow))
        ml.add_term("Dataset_Type", "ImageOnly", description="Dataset of Image members only")
        dataset = execution.create_dataset(dataset_types="ImageOnly", description="Only Image members")
        dataset.add_dataset_members(chosen)

        info = dataset.describe_denormalized(["Image"], row_per="Image")

        assert info["anchors"]["by_type"] == {"Image": len(chosen)}
        estimated = info["estimated_row_count"]
        assert estimated["in_scope_row_per_rows"] == len(chosen)
        assert estimated["total"] == len(chosen)

    def test_estimate_unknown_when_anchors_downstream_of_row_per(self, demo_catalog_ro):
        """The demo top dataset (mixed anchors) gives ``None`` with a reason for ``row_per='Image'``."""
        info = demo_catalog_ro.dataset_description.dataset.describe_denormalized(["Image"], row_per="Image")
        estimated = info["estimated_row_count"]

        assert info["anchors"]["by_type"].get("Image", 0) > 0
        other_anchor_types = {t for t, c in info["anchors"]["by_type"].items() if t != "Image" and c > 0}
        assert other_anchor_types, "Demo top dataset should have non-Image anchors"
        assert estimated["in_scope_row_per_rows"] is None
        assert estimated["total"] is None
        assert "downstream" in estimated["reason"]

    def test_estimate_unknown_when_row_per_downstream_of_anchor(self, demo_catalog_ro):
        """Regression for 2026-05-21 finding A02.

        When ``row_per`` is downstream of the anchor table (via FK chain), the
        row count is N rows per anchor for an N only the catalog knows, so the
        honest answer is ``None`` with a reason, NOT a silent 0.

        The demo's ``Execution_Image_Quality`` feature table is downstream of
        ``Image``. Before the A02 fix, ``row_per=Execution_Image_Quality`` with
        Image anchors returned ``in_scope_row_per_rows: 0`` because no anchor
        table matched ``row_per`` literally.
        """
        info = demo_catalog_ro.dataset_description.dataset.describe_denormalized(
            ["Image", "Execution_Image_Quality"],
            row_per="Execution_Image_Quality",
        )
        estimated = info["estimated_row_count"]

        assert info["anchors"]["by_type"].get("Image", 0) > 0, "Demo dataset should have Image anchors"
        assert estimated["in_scope_row_per_rows"] is None, "silently 0 was finding A02"
        assert estimated["total"] is None
        assert "downstream" in estimated["reason"].lower()
