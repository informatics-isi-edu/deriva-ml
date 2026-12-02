"""
Tests for denormalization across composite (multi-column) foreign keys.

Composite FKs like file(biosample, dataset) → biosample(RID, dataset) are common
in FaceBase and other real-world catalogs. The denormalization pipeline must handle
these correctly — both in bag export (FK path traversal to populate tables) and in
local denormalization (SQL JOIN generation).

Bug reference: The file→biosample FK in FaceBase catalog 19 is composite, causing
bag.get_denormalized_as_dataframe(["file", "biosample"]) to return 0 rows because:
1. _table_relationship() uses [0] indexing, dropping the second FK column
2. Bag export follows incomplete join → biosample table exports with 0 rows
3. Denormalization can't join through an empty table
"""

from deriva.core.typed import BuiltinType, ColumnDef, ForeignKeyDef, KeyDef, TableDef

from deriva_ml import DerivaML
from deriva_ml.core.definitions import MLVocab
from deriva_ml.execution.execution import ExecutionConfiguration


class TestCompositeFKDenormalize:
    """Test denormalization across composite foreign keys."""

    def _create_composite_fk_schema(self, ml: DerivaML) -> None:
        """Add tables with a composite FK to the test catalog.

        Creates:
        - Parent table with a natural compound key (RID + group_id)
        - Child table with a composite FK referencing both columns
        - Grandchild vocab table linked to Parent via single FK

        Schema:
            Group(RID, Name)
            Parent(RID, Name, Group [FK→Group.RID])
              - compound unique key on (RID, Group)
            Child(RID, Label, Parent_RID, Parent_Group)
              - composite FK: (Parent_RID, Parent_Group) → Parent(RID, Group)
        """
        schema_name = ml.default_schema
        model = ml.catalog.getCatalogModel()
        domain = model.schemas[schema_name]

        # Create Group table (grandchild in the join chain)
        domain.create_table(
            TableDef(
                name="Group",
                columns=[ColumnDef("Name", BuiltinType.text, nullok=False)],
            )
        )

        # Create Parent table with FK to Group and compound unique key
        domain.create_table(
            TableDef(
                name="Parent",
                columns=[
                    ColumnDef("Name", BuiltinType.text, nullok=False),
                    ColumnDef("Group", BuiltinType.text, nullok=False),
                ],
                foreign_keys=[
                    ForeignKeyDef(
                        columns=["Group"],
                        referenced_schema=schema_name,
                        referenced_table="Group",
                        referenced_columns=["RID"],
                    ),
                ],
            )
        )

        # Add compound unique key on (RID, Group) to Parent
        # This is needed so the composite FK from Child can reference it
        parent_table = model.schemas[schema_name].tables["Parent"]
        parent_table.create_key(KeyDef(columns=["RID", "Group"]))

        # Create Child table with composite FK to Parent
        domain.create_table(
            TableDef(
                name="Child",
                columns=[
                    ColumnDef("Label", BuiltinType.text, nullok=False),
                    ColumnDef("Parent_RID", BuiltinType.text, nullok=False),
                    ColumnDef("Parent_Group", BuiltinType.text, nullok=False),
                ],
                foreign_keys=[
                    ForeignKeyDef(
                        columns=["Parent_RID", "Parent_Group"],
                        referenced_schema=schema_name,
                        referenced_table="Parent",
                        referenced_columns=["RID", "Group"],
                    ),
                ],
            )
        )

        # The tables above were created on a fresh getCatalogModel(), which
        # is a different object than the held model that ml.pathBuilder()
        # builds from (and caches by model identity). Without a refresh, the
        # subsequent _populate step's pathBuilder can't see the new tables
        # (KeyError 'Group'). Rebind the held model + invalidate the
        # path-builder cache so the new schema is visible.
        ml.refresh_schema(force=True)

    def _populate_composite_fk_data(self, ml: DerivaML) -> dict:
        """Insert test data into composite FK tables.

        Returns dict with RIDs for verification.
        """
        pb = ml.pathBuilder()
        domain = pb.schemas[ml.default_schema]

        # Insert Group
        groups = list(domain.tables["Group"].insert([{"Name": "Alpha"}, {"Name": "Beta"}]))
        group_a_rid = groups[0]["RID"]
        group_b_rid = groups[1]["RID"]

        # Insert Parents
        parents = list(
            domain.tables["Parent"].insert(
                [
                    {"Name": "Parent1", "Group": group_a_rid},
                    {"Name": "Parent2", "Group": group_b_rid},
                ]
            )
        )
        parent1_rid = parents[0]["RID"]
        parent2_rid = parents[1]["RID"]

        # Insert Children with composite FK
        children = list(
            domain.tables["Child"].insert(
                [
                    {"Label": "Child1A", "Parent_RID": parent1_rid, "Parent_Group": group_a_rid},
                    {"Label": "Child1B", "Parent_RID": parent1_rid, "Parent_Group": group_a_rid},
                    {"Label": "Child2A", "Parent_RID": parent2_rid, "Parent_Group": group_b_rid},
                ]
            )
        )

        return {
            "groups": groups,
            "parents": parents,
            "children": children,
            "group_a_rid": group_a_rid,
            "group_b_rid": group_b_rid,
            "parent1_rid": parent1_rid,
            "parent2_rid": parent2_rid,
        }

    def _create_dataset_with_children(self, ml: DerivaML, data: dict, description: str):
        """Helper: create a dataset with Child members via an execution."""
        # Refresh model to pick up dynamically created tables
        ml.model.refresh_model()
        ml.add_dataset_element_type("Child")
        # Ensure the workflow type exists (test_ml fixture starts with clean vocab)
        try:
            ml.lookup_term(MLVocab.workflow_type, "Test Workflow")
        except Exception:
            ml.add_term(MLVocab.workflow_type, "Test Workflow", description="Workflow type for testing")
        workflow = ml.create_workflow(name="Composite FK Test", workflow_type="Test Workflow")
        execution = ml.create_execution(ExecutionConfiguration(description="Test", workflow=workflow))
        dataset = execution.create_dataset(dataset_types=[], description=description)
        child_rids = [c["RID"] for c in data["children"]]
        dataset.add_dataset_members(members={"Child": child_rids})
        return dataset

    def test_table_relationship_composite_fk(self, empty_ml: DerivaML):
        """_table_relationship must return all columns of a composite FK.

        Used to break by indexing ``[0]``, which dropped the additional FK columns.
        """
        self._create_composite_fk_schema(empty_ml)

        # Pick up the newly created tables
        empty_ml.model.refresh_model()
        col_pairs = empty_ml.model._planner._table_relationship("Child", "Parent")

        # With a composite FK (Parent_RID, Parent_Group) → (RID, Group),
        # we expect 2 column pairs
        assert len(col_pairs) == 2, (
            f"Expected 2 column pairs for composite FK, got {len(col_pairs)}. "
            f"_table_relationship may be dropping columns with [0] indexing."
        )
        fk_col_names = {fk.name for fk, _ in col_pairs}
        pk_col_names = {pk.name for _, pk in col_pairs}
        assert fk_col_names == {"Parent_RID", "Parent_Group"}, f"FK columns: {fk_col_names}"
        assert pk_col_names == {"RID", "Group"}, f"PK columns: {pk_col_names}"

    def test_bag_export_and_denormalize_across_composite_fk(self, empty_ml: DerivaML):
        """Bag export and denormalization both follow a composite FK.

        FaceBase-style bug: the composite FK join was incomplete, so the bag
        exported ``Parent`` with 0 rows and ``["Child", "Parent"]`` denormalized
        to 0 rows. One dataset of Child members, one bag, three checks:

        * the bag holds the reachable Parent and Group rows (export traversal
          in :class:`deriva.bag.catalog_builder.CatalogBagBuilder` via
          :class:`DatasetBagBuilder`);
        * ``Child`` + ``Parent`` gives one row per Child joined to its Parent;
        * the chain Child →(composite FK)→ Parent →(simple FK)→ Group works.
        """
        self._create_composite_fk_schema(empty_ml)
        data = self._populate_composite_fk_data(empty_ml)
        dataset = self._create_dataset_with_children(empty_ml, data, "Composite FK test dataset")
        bag = dataset.download_dataset_bag(version=dataset.current_version, materialize=False)

        # Bag export
        assert len(bag.get_table_as_dataframe("Child")) == 3
        assert len(bag.get_table_as_dataframe("Parent")) == 2, (
            "Composite FK path traversal failed to export parent data."
        )
        assert len(bag.get_table_as_dataframe("Group")) == 2, "Transitive FK path through composite FK is broken."

        # Child + Parent: one row per child, each with its own parent.
        df = bag.get_denormalized_as_dataframe(include_tables=["Child", "Parent"])
        assert len(df) == 3, "Composite FK join in denormalization is incomplete."
        assert set(df["Child.Label"]) == {"Child1A", "Child1B", "Child2A"}
        assert set(df["Parent.Name"]) == {"Parent1", "Parent2"}
        parent_of = dict(zip(df["Child.Label"], df["Parent.Name"], strict=True))
        assert parent_of == {"Child1A": "Parent1", "Child1B": "Parent1", "Child2A": "Parent2"}

        # Three-table chain
        df3 = bag.get_denormalized_as_dataframe(include_tables=["Child", "Parent", "Group"])
        assert len(df3) == 3, "Composite FK breaks the multi-hop join."
        assert set(df3["Group.Name"]) == {"Alpha", "Beta"}
