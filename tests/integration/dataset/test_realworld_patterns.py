"""Tests for FK patterns found in real-world catalogs (FaceBase, eye-ai, etc.).

These tests create schemas that mimic the structural patterns found in complex
production catalogs, without depending on those external catalogs. Each test
creates its own schema extensions on top of a private empty catalog.

Patterns tested:
  - Deep FK chains (5+ hops) with max_depth pruning
  - Nullable composite FKs (LEFT JOIN semantics)
  - denormalize_columns() preview method
  - Self-referential FKs (hierarchical data)
  - Wide schema with many tables (path explosion guard)
"""

from deriva.core.typed import BuiltinType, ColumnDef, ForeignKeyDef, KeyDef, TableDef

from deriva_ml import DerivaML
from deriva_ml.core.definitions import MLVocab
from deriva_ml.execution.execution import ExecutionConfiguration

# ---------------------------------------------------------------------------
# Helpers shared across test classes
# ---------------------------------------------------------------------------


def _ensure_workflow(ml: DerivaML, name: str = "Pattern Test") -> None:
    """Ensure the workflow type and a workflow exist for creating executions."""
    try:
        ml.lookup_term(MLVocab.workflow_type, "Test Workflow")
    except Exception:
        ml.add_term(MLVocab.workflow_type, "Test Workflow", description="Testing")


def _create_dataset_with_members(ml: DerivaML, element_table: str, rids: list[str], description: str):
    """Create a dataset with the given members."""
    ml.model.refresh_model()
    ml.add_dataset_element_type(element_table)
    _ensure_workflow(ml)
    workflow = ml.create_workflow(name="Pattern Test", workflow_type="Test Workflow")
    execution = ml.create_execution(ExecutionConfiguration(description="Test", workflow=workflow))
    dataset = execution.create_dataset(dataset_types=[], description=description)
    dataset.add_dataset_members(members={element_table: rids})
    return dataset


# ===========================================================================
# Deep FK chains (mimics FaceBase: Dataset → assoc → file → biosample →
# experiment → study → project)
# ===========================================================================


class TestDeepFKChains:
    """Test denormalization across deep FK chains (5+ hops).

    Mimics FaceBase-style schemas where data elements are connected through
    many intermediate tables: file → biosample → experiment → study → project.
    """

    def _create_deep_chain_schema(self, ml: DerivaML) -> None:
        """Create a 6-table linear FK chain: A → B → C → D → E → F."""
        schema_name = ml.default_schema
        model = ml.catalog.getCatalogModel()
        domain = model.schemas[schema_name]

        # Build chain from leaf to root (F has no FKs, E→F, D→E, etc.)
        domain.create_table(TableDef(name="ChainF", columns=[ColumnDef("F_Name", BuiltinType.text)]))
        for prev, cur in [("E", "F"), ("D", "E"), ("C", "D"), ("B", "C"), ("A", "B")]:
            domain.create_table(
                TableDef(
                    name=f"Chain{prev}",
                    columns=[
                        ColumnDef(f"{prev}_Name", BuiltinType.text),
                        ColumnDef(f"Chain{cur}_Ref", BuiltinType.text, nullok=False),
                    ],
                    foreign_keys=[
                        ForeignKeyDef(
                            columns=[f"Chain{cur}_Ref"],
                            referenced_schema=schema_name,
                            referenced_table=f"Chain{cur}",
                            referenced_columns=["RID"],
                        ),
                    ],
                )
            )

        # Created on a fresh getCatalogModel(); rebind the held model so the
        # cached ml.pathBuilder() sees the new tables (else KeyError in
        # _populate). See test_composite_fk_denormalize for the full rationale.
        ml.refresh_schema(force=True)

    def _populate_deep_chain(self, ml: DerivaML) -> dict:
        pb = ml.pathBuilder()
        domain = pb.schemas[ml.default_schema]

        f_rows = list(domain.tables["ChainF"].insert([{"F_Name": "Root"}]))
        e_rows = list(domain.tables["ChainE"].insert([{"E_Name": "Level5", "ChainF_Ref": f_rows[0]["RID"]}]))
        d_rows = list(domain.tables["ChainD"].insert([{"D_Name": "Level4", "ChainE_Ref": e_rows[0]["RID"]}]))
        c_rows = list(domain.tables["ChainC"].insert([{"C_Name": "Level3", "ChainD_Ref": d_rows[0]["RID"]}]))
        b_rows = list(domain.tables["ChainB"].insert([{"B_Name": "Level2", "ChainC_Ref": c_rows[0]["RID"]}]))
        a_rows = list(domain.tables["ChainA"].insert([{"A_Name": "Level1", "ChainB_Ref": b_rows[0]["RID"]}]))

        return {"a": a_rows, "b": b_rows, "c": c_rows, "d": d_rows, "e": e_rows, "f": f_rows}

    def test_deep_chain_denormalize(self, empty_ml: DerivaML):
        """Denormalize across a 6-table deep FK chain, from the bag and from the live catalog."""
        self._create_deep_chain_schema(empty_ml)
        data = self._populate_deep_chain(empty_ml)

        dataset = _create_dataset_with_members(empty_ml, "ChainA", [r["RID"] for r in data["a"]], "Deep chain test")
        chain = ["ChainA", "ChainB", "ChainC", "ChainD", "ChainE", "ChainF"]
        bag = dataset.download_dataset_bag(dataset.current_version, materialize=False)

        for source, df in (
            ("bag", bag.get_denormalized_as_dataframe(include_tables=chain)),
            ("catalog", dataset.get_denormalized_as_dataframe(include_tables=chain)),
        ):
            assert len(df) == 1, source
            assert df["ChainA.A_Name"].iloc[0] == "Level1", source
            assert df["ChainF.F_Name"].iloc[0] == "Root", source

    def test_schema_to_paths_max_depth(self, empty_ml: DerivaML):
        """_schema_to_paths with max_depth limits path length."""
        self._create_deep_chain_schema(empty_ml)

        # Register ChainA as a dataset element type so paths flow through it
        empty_ml.model.refresh_model()
        empty_ml.add_dataset_element_type("ChainA")
        empty_ml.model.refresh_model()

        # Without depth limit, should find paths reaching ChainF
        # Path: Dataset → Dataset_ChainA → ChainA → ChainB → ... → ChainF (8 hops)
        all_paths = empty_ml.model._planner._schema_to_paths()
        deep_sigs = {" -> ".join(t.name for t in p) for p in all_paths if any(t.name == "ChainF" for t in p)}
        assert len(deep_sigs) > 0, "Should find paths to ChainF without depth limit"

        # With max_depth=4, should NOT reach ChainF (needs 8 hops from Dataset)
        shallow_paths = empty_ml.model._planner._schema_to_paths(max_depth=4)
        shallow_sigs = {" -> ".join(t.name for t in p) for p in shallow_paths if any(t.name == "ChainF" for t in p)}
        assert len(shallow_sigs) == 0, "max_depth=4 should not reach ChainF"


# ===========================================================================
# Nullable composite FKs (LEFT JOIN semantics)
# ===========================================================================


class TestNullableCompositeFKs:
    """Test nullable composite FKs produce LEFT JOIN semantics.

    Mimics FaceBase patterns where file records may have nullable references
    to biosample via composite FKs. Records with NULL FK values should be
    preserved (not dropped by INNER JOIN).
    """

    def _create_nullable_composite_schema(self, ml: DerivaML) -> None:
        """Create tables with nullable composite FK.

        Schema:
            Target(RID, Name, Category)
              - compound key on (RID, Category)
            Source(RID, Label, Target_RID, Target_Category)
              - nullable composite FK: (Target_RID, Target_Category) → Target(RID, Category)
        """
        schema_name = ml.default_schema
        model = ml.catalog.getCatalogModel()
        domain = model.schemas[schema_name]

        domain.create_table(
            TableDef(
                name="NullTarget",
                columns=[
                    ColumnDef("Name", BuiltinType.text, nullok=False),
                    ColumnDef("Category", BuiltinType.text, nullok=False),
                ],
            )
        )

        target_table = model.schemas[schema_name].tables["NullTarget"]
        target_table.create_key(KeyDef(columns=["RID", "Category"]))

        domain.create_table(
            TableDef(
                name="NullSource",
                columns=[
                    ColumnDef("Label", BuiltinType.text, nullok=False),
                    ColumnDef("Target_RID", BuiltinType.text, nullok=True),
                    ColumnDef("Target_Category", BuiltinType.text, nullok=True),
                ],
                foreign_keys=[
                    ForeignKeyDef(
                        columns=["Target_RID", "Target_Category"],
                        referenced_schema=schema_name,
                        referenced_table="NullTarget",
                        referenced_columns=["RID", "Category"],
                    ),
                ],
            )
        )

        ml.refresh_schema(force=True)  # rebind held model so pathBuilder sees new tables

    def _populate_nullable_composite(self, ml: DerivaML) -> dict:
        pb = ml.pathBuilder()
        domain = pb.schemas[ml.default_schema]

        targets = list(
            domain.tables["NullTarget"].insert(
                [
                    {"Name": "T1", "Category": "CatA"},
                ]
            )
        )

        sources = list(
            domain.tables["NullSource"].insert(
                [
                    {"Label": "Linked", "Target_RID": targets[0]["RID"], "Target_Category": "CatA"},
                    {"Label": "Orphan", "Target_RID": None, "Target_Category": None},
                ]
            )
        )

        return {"targets": targets, "sources": sources}

    def test_nullable_composite_fk_preserves_null_rows(self, empty_ml: DerivaML):
        """Records with NULL composite FK should be preserved (LEFT JOIN)."""
        self._create_nullable_composite_schema(empty_ml)
        data = self._populate_nullable_composite(empty_ml)

        dataset = _create_dataset_with_members(
            empty_ml, "NullSource", [s["RID"] for s in data["sources"]], "Nullable composite FK"
        )
        bag = dataset.download_dataset_bag(dataset.current_version, materialize=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["NullSource", "NullTarget"])
        # Both rows should be present: the linked one AND the orphan with NULLs
        assert len(df) == 2, f"Expected 2 rows (LEFT JOIN preserves NULL FK rows), got {len(df)}"
        labels = set(df["NullSource.Label"].tolist())
        assert labels == {"Linked", "Orphan"}


# ===========================================================================
# denormalize_columns() preview tests
# ===========================================================================


class TestDenormalizeColumns:
    """Test list_denormalized_columns() returns correct column metadata without fetching data."""

    def test_columns_single_table(self, demo_catalog_ro):
        """A single table returns its columns, with their type info and without system columns."""
        dataset = demo_catalog_ro.dataset_description.dataset
        cols = dataset.list_denormalized_columns(include_tables=["Subject"])

        col_names = [name for name, _ in cols]
        assert "Subject.RID" in col_names
        assert "Subject.Name" in col_names
        # System columns should be excluded
        assert "Subject.RCT" not in col_names
        assert "Subject.RMB" not in col_names
        # Name column should be text type
        assert dict(cols)["Subject.Name"] == "text"

    def test_columns_bag_matches_catalog(self, demo_catalog_ro, demo_bag_ro):
        """Bag and catalog list the same dot-prefixed columns for several tables."""
        dataset = demo_catalog_ro.dataset_description.dataset
        tables = ["Subject", "Image", "Observation"]

        catalog_cols = dataset.list_denormalized_columns(include_tables=tables)
        bag_cols = demo_bag_ro.list_denormalized_columns(include_tables=tables)

        catalog_names = {name for name, _ in catalog_cols}
        bag_names = {name for name, _ in bag_cols}
        for table in tables:
            assert any(c.startswith(f"{table}.") for c in catalog_names), table
        assert catalog_names == bag_names, (
            f"Column name mismatch:\n"
            f"  Catalog only: {catalog_names - bag_names}\n"
            f"  Bag only: {bag_names - catalog_names}"
        )


# ===========================================================================
# Self-referential FK (hierarchical data)
# ===========================================================================


class TestSelfReferentialFK:
    """Test schemas with self-referential FKs (table references itself).

    Common in hierarchical data like Experiment.Parent → Experiment.RID.
    The path discovery should not infinite-loop on self-referential FKs.
    """

    def _create_hierarchical_schema(self, ml: DerivaML) -> None:
        schema_name = ml.default_schema
        model = ml.catalog.getCatalogModel()
        domain = model.schemas[schema_name]

        domain.create_table(
            TableDef(
                name="HierNode",
                columns=[
                    ColumnDef("Name", BuiltinType.text, nullok=False),
                    ColumnDef("Parent_Node", BuiltinType.text, nullok=True),
                ],
                foreign_keys=[
                    ForeignKeyDef(
                        columns=["Parent_Node"],
                        referenced_schema=schema_name,
                        referenced_table="HierNode",
                        referenced_columns=["RID"],
                    ),
                ],
            )
        )

        ml.refresh_schema(force=True)  # rebind held model so pathBuilder sees new tables

    def _populate_hierarchy(self, ml: DerivaML) -> dict:
        pb = ml.pathBuilder()
        domain = pb.schemas[ml.default_schema]

        root = list(
            domain.tables["HierNode"].insert(
                [
                    {"Name": "Root", "Parent_Node": None},
                ]
            )
        )
        child = list(
            domain.tables["HierNode"].insert(
                [
                    {"Name": "Child1", "Parent_Node": root[0]["RID"]},
                ]
            )
        )
        return {"root": root, "child": child}

    def test_self_referential_fk(self, empty_ml: DerivaML):
        """A self-referential FK neither loops path discovery nor breaks denormalizing the table."""
        self._create_hierarchical_schema(empty_ml)
        data = self._populate_hierarchy(empty_ml)

        all_rids = [r["RID"] for r in data["root"] + data["child"]]
        dataset = _create_dataset_with_members(empty_ml, "HierNode", all_rids, "Hierarchical test")
        empty_ml.model.refresh_model()

        # The cycle detection in _schema_to_paths prevents infinite recursion.
        assert len(empty_ml.model._planner._schema_to_paths()) > 0

        bag = dataset.download_dataset_bag(dataset.current_version, materialize=False)
        df = bag.get_denormalized_as_dataframe(include_tables=["HierNode"])
        assert len(df) == 2
        assert set(df["HierNode.Name"]) == {"Root", "Child1"}


# ===========================================================================
# Wide schema (many tables, path explosion guard)
# ===========================================================================


class TestWideSchema:
    """Test that path discovery handles wide schemas without path explosion.

    Mimics catalogs with many tables (like eye-ai with 20+ domain tables).
    Verifies _schema_to_paths terminates efficiently.
    """

    def _create_wide_schema(self, ml: DerivaML, n_tables: int = 8) -> None:
        """Create a star schema: Hub table with n_tables leaf tables pointing to it."""
        schema_name = ml.default_schema
        model = ml.catalog.getCatalogModel()
        domain = model.schemas[schema_name]

        domain.create_table(TableDef(name="Hub", columns=[ColumnDef("Name", BuiltinType.text)]))

        for i in range(n_tables):
            domain.create_table(
                TableDef(
                    name=f"Spoke{i}",
                    columns=[
                        ColumnDef("Value", BuiltinType.text),
                        ColumnDef("Hub_Ref", BuiltinType.text, nullok=False),
                    ],
                    foreign_keys=[
                        ForeignKeyDef(
                            columns=["Hub_Ref"],
                            referenced_schema=schema_name,
                            referenced_table="Hub",
                            referenced_columns=["RID"],
                        ),
                    ],
                )
            )

        ml.refresh_schema(force=True)  # rebind held model so pathBuilder sees new tables

    def test_wide_schema(self, empty_ml: DerivaML):
        """Path discovery on a star schema terminates, and a table subset denormalizes."""
        self._create_wide_schema(empty_ml, n_tables=8)
        empty_ml.model.refresh_model()

        # Star topology has bounded paths (Dataset → assoc → Hub → Spoke_i), not exponential.
        assert len(empty_ml.model._planner._schema_to_paths()) > 0

        domain = empty_ml.pathBuilder().schemas[empty_ml.default_schema]
        hubs = list(domain.tables["Hub"].insert([{"Name": "Center"}]))
        spokes = list(domain.tables["Spoke0"].insert([{"Value": "S0", "Hub_Ref": hubs[0]["RID"]}]))

        dataset = _create_dataset_with_members(empty_ml, "Spoke0", [s["RID"] for s in spokes], "Wide schema test")
        bag = dataset.download_dataset_bag(dataset.current_version, materialize=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["Spoke0", "Hub"])
        assert len(df) == 1
        assert df["Hub.Name"].iloc[0] == "Center"
