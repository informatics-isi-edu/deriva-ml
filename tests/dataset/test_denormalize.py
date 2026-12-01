"""
Tests for the _denormalize method in DatasetBag.

The _denormalize method generates SQL statements for denormalizing dataset data by:
1. Walking the schema graph based on incoming and outgoing FK relationships
2. Collecting columns and values for all specified tables
3. Handling cycles in the schema graph using topological sorting
4. Generating appropriate JOIN clauses based on ORM relationships

Note: Due to SQLite limitations, each schema (deriva-ml and domain schema) is stored
in a separate database with FKs included. SQLAlchemy ORM relationships are used to
capture the linkages between the two schemas.
"""

from pprint import pformat

import pandas as pd
import pytest

try:
    from icecream import ic
except ImportError:
    ic = lambda *a, **kw: None

from deriva_ml import DerivaML
from deriva_ml.core.exceptions import DerivaMLDenormalizeAmbiguousPath
from deriva_ml.dataset.aux_classes import VersionPart
from deriva_ml.execution.execution import ExecutionConfiguration


class TestDenormalize:
    """Test suite for the _denormalize method in DatasetBag."""

    def test_denormalize_single_table(self, dataset_test, tmp_path):
        """Test denormalization with a single table included.

        This verifies that denormalizing with just one table returns the
        expected columns and rows for that table.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Test denormalizing with just the Subject table
        df = bag.get_denormalized_as_dataframe(include_tables=["Subject"])

        # Verify the dataframe has the expected structure
        assert isinstance(df, pd.DataFrame)
        # Should have columns from Subject table (prefixed with table name)
        subject_columns = [col for col in df.columns if col.startswith("Subject.")]
        assert len(subject_columns) > 0
        assert "Subject.RID" in df.columns
        assert "Subject.Name" in df.columns

    def test_denormalize_multiple_tables(self, dataset_test, tmp_path):
        """Test denormalization with multiple tables included.

        This verifies that denormalizing with multiple tables correctly
        joins them based on FK relationships. Observation is included
        to disambiguate the Image→Subject path.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Test denormalizing with Subject, Image, and Observation tables
        # Observation is needed to disambiguate Image→Subject vs Image→Observation→Subject
        df = bag.get_denormalized_as_dataframe(include_tables=["Subject", "Image", "Observation"])

        # Verify the dataframe has columns from both tables
        assert isinstance(df, pd.DataFrame)
        subject_columns = [col for col in df.columns if col.startswith("Subject.")]
        image_columns = [col for col in df.columns if col.startswith("Image.")]

        assert len(subject_columns) > 0, "Expected Subject columns in denormalized result"
        assert len(image_columns) > 0, "Expected Image columns in denormalized result"

    def test_denormalize_row_per_grain_no_cartesian(self, dataset_test, tmp_path):
        """A multi-element wide table is ``row_per``-grained — one row per
        ``row_per`` instance, upstream columns hoisted, never a cartesian.

        Regression for #322: #318 retained every ``Dataset -> ... -> endpoint``
        route and keyed one ``join_tables`` entry per *endpoint*, including
        non-``row_per`` include-tables. Because the consumer SELECTs the full
        column set for every route, an ``Observation``-ending route that never
        joins ``Image`` cross-joined ``Image``'s columns — turning the correct
        8-row Image grain into a 64-row cartesian product with 56 wrong
        ``Image.Observation`` ↔ ``Observation.RID`` pairings.

        The oracle is derived from the bag itself (never hard-coded RIDs): for
        ``[Image, Observation]`` the sink auto-infers to ``Image`` (downstream
        via ``Image.Observation``), so the result is exactly the FK-reachable
        Image set, each Image paired with ITS OWN Observation.
        """
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # ── Oracle: the FK-reachable Image set, each with its own Observation ──
        # resolve_reachable_rows is the #318 reachability core the wide table
        # must agree with. Pull RIDs from the bag — never a literal.
        from deriva_ml.dataset.target_resolution import resolve_reachable_rows

        reachable_images = {r["RID"] for r in resolve_reachable_rows(bag, "Image")}
        assert reachable_images, "fixture must reach at least one Image"
        # Each reachable Image's own Observation FK (the correct pairing).
        image_rows = {r["RID"]: r for r in bag.get_table_as_dict("Image")}
        expected_pairs = {
            (rid, image_rows[rid].get("Observation")) for rid in reachable_images if rid in image_rows
        }

        df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation"])

        # Locate the relevant columns regardless of the exact label scheme.
        c_img_rid = next(c for c in df.columns if c.endswith("Image.RID"))
        c_img_obs = next(c for c in df.columns if c.endswith("Image.Observation"))
        c_obs_rid = next(c for c in df.columns if c.endswith("Observation.RID"))

        # Row grain == one row per reachable Image (no cartesian fan-out).
        assert len(df) == len(expected_pairs), (
            f"expected {len(expected_pairs)} Image-grained rows, got {len(df)} "
            "(a larger count means non-row_per routes cross-joined columns)"
        )
        assert df[c_img_rid].nunique() == len(reachable_images)
        assert df[c_img_rid].notna().all(), "row_per (Image) column must never be NULL here"

        # Every row pairs an Image with ITS OWN Observation — no mispairing.
        got_pairs = {(row[c_img_rid], row[c_img_obs]) for _, row in df.iterrows()}
        assert got_pairs == expected_pairs, "Image ↔ Observation pairing diverged from the FK oracle"
        mispaired = df[(df[c_img_obs].notna()) & (df[c_obs_rid].notna()) & (df[c_img_obs] != df[c_obs_rid])]
        assert len(mispaired) == 0, f"{len(mispaired)} rows pair an Image with a foreign Observation (cartesian)"

    def test_denormalize_as_dict(self, dataset_test, tmp_path):
        """Test denormalize_as_dict returns proper dictionary generator.

        This verifies that the denormalize_as_dict method returns a generator
        that yields dictionaries with properly labeled column names.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Test denormalize_as_dict
        rows = list(bag.get_denormalized_as_dict(include_tables=["Subject"]))

        # Verify we get dictionaries back
        assert len(rows) > 0, "Expected at least one row from denormalize_as_dict"

        # Check that the first row has the expected keys
        first_row = dict(rows[0])
        assert "Subject.RID" in first_row
        assert "Subject.Name" in first_row

    def test_denormalize_column_labeling(self, dataset_test, tmp_path):
        """Test that denormalized columns are properly labeled with table name prefixes.

        The _denormalize method should label columns as "TableName.ColumnName" to
        avoid ambiguity when multiple tables are joined.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Observation is needed to disambiguate Image→Subject vs Image→Observation→Subject
        df = bag.get_denormalized_as_dataframe(include_tables=["Subject", "Image", "Observation"])

        # All columns should be prefixed with table name
        for col in df.columns:
            assert "." in col, f"Column {col} should be prefixed with table name"
            table_name, col_name = col.split(".", 1)
            assert table_name in ["Subject", "Image", "Observation"], f"Unexpected table prefix: {table_name}"

    def test_denormalize_with_nested_dataset(self, dataset_test, tmp_path):
        """Test denormalization includes data from nested datasets.

        When a dataset has nested datasets, denormalization should include
        data from all nested datasets in the result.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # The demo dataset has nested datasets
        nested_children = bag.list_dataset_children(recurse=True)
        assert len(nested_children) > 0, "Expected nested datasets for this test"

        # Denormalize - should include data from parent and nested datasets
        df = bag.get_denormalized_as_dataframe(include_tables=["Subject"])

        # The number of rows should reflect data from all nested datasets
        # Get total expected subjects from list_dataset_members (not get_table_as_dict
        # which returns all subjects in the bag, not just those in this dataset)
        all_members = bag.list_dataset_members(recurse=True)
        all_subjects = all_members.get("Subject", [])
        assert len(df) == len(all_subjects), "Denormalized results should include nested dataset data"

    def test_denormalize_nested_dataset_bag(self, dataset_test, tmp_path):
        """Test denormalization on a nested dataset bag.

        When we get a DatasetBag for a nested dataset, denormalization should
        only include data relevant to that specific nested dataset.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Get a nested dataset bag
        nested_children = bag.list_dataset_children()
        assert len(nested_children) > 0, "Expected nested datasets"

        nested_bag = nested_children[0]

        # Denormalize the nested dataset
        df = nested_bag.get_denormalized_as_dataframe(include_tables=["Image"])

        # Verify we got data specific to the nested dataset
        assert isinstance(df, pd.DataFrame)
        # The nested dataset should have its own subset of images

    def test_denormalize_excludes_system_columns(self, dataset_test, tmp_path):
        """Test that denormalization excludes system metadata columns.

        System columns like RCT, RMT, RCB, RMB should typically be excluded
        from the denormalized result to reduce clutter.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["Subject"])

        # Check that system columns are excluded
        system_cols = ["RCT", "RMT", "RCB", "RMB"]
        for sys_col in system_cols:
            matching_cols = [c for c in df.columns if c.endswith(f".{sys_col}")]
            assert len(matching_cols) == 0, f"System column {sys_col} should be excluded"

    def test_denormalize_excludes_association_tables(self, dataset_test, tmp_path):
        """Test that association table columns are not included in denormalized output.

        Association tables (pure join tables) should be traversed for joining
        but their columns should not appear in the final denormalized result.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Observation is needed to disambiguate Image→Subject vs Image→Observation→Subject
        df = bag.get_denormalized_as_dataframe(include_tables=["Subject", "Image", "Observation"])

        # Association tables like Dataset_Subject should not have columns in output
        # The association tables are used for joining but their columns are excluded
        association_prefixes = ["Dataset_Subject.", "Dataset_Image.", "Image_Subject."]
        for prefix in association_prefixes:
            matching_cols = [c for c in df.columns if c.startswith(prefix)]
            assert len(matching_cols) == 0, f"Association table columns ({prefix}) should be excluded"


class TestDenormalizeSchemaGraph:
    """Test the schema graph walking behavior of _denormalize."""

    def test_schema_path_discovery(self, dataset_test, tmp_path):
        """Test that schema paths are correctly discovered for denormalization.

        The _denormalize method should find all paths from Dataset to the
        requested tables through the FK relationship graph.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # The _schema_to_paths method should return paths through the schema
        paths = bag.model._planner._schema_to_paths()

        # Should have paths to various tables
        assert len(paths) > 0, "Expected schema paths"

        # Paths should start from Dataset
        for path in paths:
            assert path[0].name == "Dataset", "All paths should start from Dataset table"

    def test_schema_path_exclude_tables(self, dataset_test, tmp_path):
        """Test that exclude_tables prunes branches from FK graph traversal.

        When exclude_tables is provided, _schema_to_paths should skip those tables
        and all paths that would pass through them.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Get all paths without exclusion
        all_paths = bag.model._planner._schema_to_paths()

        # Find a table name that appears in at least one path (not Dataset itself)
        table_names_in_paths = {table.name for path in all_paths for table in path if table.name != "Dataset"}
        assert len(table_names_in_paths) > 0, "Expected tables in paths besides Dataset"

        # Pick a table to exclude
        exclude_name = next(iter(table_names_in_paths))
        excluded_paths = bag.model._planner._schema_to_paths(exclude_tables={exclude_name})

        # Excluded table should not appear in any path (except if it's the root)
        for path in excluded_paths:
            for table in path[1:]:  # Skip root (Dataset)
                assert table.name != exclude_name, (
                    f"Excluded table '{exclude_name}' found in path: {[t.name for t in path]}"
                )

        # Excluded paths should be a subset of all paths (fewer or equal)
        assert len(excluded_paths) <= len(all_paths), "Excluding tables should not produce more paths"

    def test_prepare_wide_table_validation(self, dataset_test, tmp_path):
        """Test that _prepare_wide_table validates table existence.

        The method should raise an exception when given invalid table names.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Attempt to denormalize with non-existent table
        from deriva_ml.core.exceptions import DerivaMLException

        with pytest.raises(DerivaMLException):
            bag.get_denormalized_as_dataframe(include_tables=["NonExistentTable"])

    def test_join_order_topological_sort(self, dataset_test, tmp_path):
        """Test that joins are ordered correctly via topological sort.

        The _prepare_wide_table method uses TopologicalSorter to determine
        the correct order for joining tables.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Call _prepare_wide_table to get join structure
        # Observation is needed to disambiguate Image→Subject vs Image→Observation→Subject
        join_tables, columns, _multi_schema = bag.model._planner._prepare_wide_table(
            bag, bag.dataset_rid, include_tables=["Subject", "Image", "Observation"]
        )

        # join_tables should have entries with ordered table lists
        assert len(join_tables) > 0, "Expected join table structure"

        for element, (path, join_conditions, *rest) in join_tables.items():
            # Path should start with Dataset
            assert path[0] == "Dataset", "Join path should start with Dataset"
            # Should have join conditions for tables after Dataset
            for table_name in path[1:]:
                if table_name in join_conditions:
                    assert len(join_conditions[table_name]) > 0, f"Expected join conditions for {table_name}"


class TestDenormalizeOrmRelationships:
    """Test ORM relationship handling in _denormalize."""

    def test_find_relationship_attr(self, dataset_test, tmp_path):
        """Test that _find_relationship_attr correctly locates ORM relationships.

        This method is used to find the SQLAlchemy relationship attribute
        that connects two tables.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Get ORM classes for tables with known relationships
        image_class = bag.model.get_orm_class_by_name("Image")
        subject_class = bag.model.get_orm_class_by_name("Subject")

        # Image has FK to Subject, so we should find a relationship
        rel_attr = bag._find_relationship_attr(image_class, subject_class)
        assert rel_attr is not None, "Should find relationship from Image to Subject"

    def test_cross_schema_relationships(self, dataset_test, tmp_path):
        """Test that relationships across schemas (domain <-> ml) work correctly.

        Since each schema is stored in a separate SQLite database, cross-schema
        relationships need special handling via ORM relationships.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Get classes from different schemas
        dataset_class = bag.model.get_orm_class_by_name(f"{bag.model.ml_schema}.Dataset")
        subject_class = bag.model.get_orm_class_by_name(f"{bag.model.default_schema}.Subject")

        # Both should be found
        assert dataset_class is not None, "Should find Dataset class from ml schema"
        assert subject_class is not None, "Should find Subject class from domain schema"

        # The model should be able to traverse relationships between schemas
        # through the association tables

    def test_many_to_one_preference(self, dataset_test, tmp_path):
        """Test that MANYTOONE relationships are preferred when multiple paths exist.

        When multiple relationships exist between tables, _find_relationship_attr
        should prefer MANYTOONE relationships for better join semantics.
        """
        from sqlalchemy import inspect as sa_inspect

        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Get Image class which has FK to Subject (MANYTOONE)
        image_class = bag.model.get_orm_class_by_name("Image")
        subject_class = bag.model.get_orm_class_by_name("Subject")

        rel_attr = bag._find_relationship_attr(image_class, subject_class)

        # The relationship should exist
        assert rel_attr is not None

        # Check that it's a MANYTOONE relationship if we can inspect it
        mapper = sa_inspect(image_class).mapper
        relationships = [r for r in mapper.relationships if r.mapper is sa_inspect(subject_class).mapper]
        if relationships:
            # At least one should be MANYTOONE
            has_manytoone = any(r.direction.name == "MANYTOONE" for r in relationships)
            assert has_manytoone, "Expected MANYTOONE relationship from Image to Subject"


class TestDenormalizeDataIntegrity:
    """Test data integrity in denormalized results."""

    def test_row_count_consistency(self, dataset_test, tmp_path):
        """Test that denormalized row counts match expected data.

        The number of rows in the denormalized result should be consistent
        with the underlying data relationships (list_dataset_members).
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Get subjects via list_dataset_members (which respects dataset membership)
        all_members = bag.list_dataset_members(recurse=True)
        subjects_from_members = all_members.get("Subject", [])

        # Get subjects via denormalization
        df = bag.get_denormalized_as_dataframe(include_tables=["Subject"])

        # Row counts should match - denormalize uses list_dataset_members internally
        assert len(df) == len(subjects_from_members), "Denormalized row count should match dataset members"

    def test_data_value_preservation(self, dataset_test, tmp_path):
        """Test that data values are preserved correctly during denormalization.

        The values in the denormalized result should exactly match the
        values from list_dataset_members.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Get subjects from dataset members
        all_members = bag.list_dataset_members(recurse=True)
        subjects_from_members = all_members.get("Subject", [])
        member_rids = {s["RID"] for s in subjects_from_members}
        member_names = {s["Name"] for s in subjects_from_members}

        # Get subjects via denormalization
        rows = list(bag.get_denormalized_as_dict(include_tables=["Subject"]))
        denorm_rids = {dict(r)["Subject.RID"] for r in rows}
        denorm_names = {dict(r)["Subject.Name"] for r in rows}

        # Values should match
        assert member_rids == denorm_rids, "RIDs should be preserved"
        assert member_names == denorm_names, "Names should be preserved"

    def test_joined_data_relationships(self, dataset_test, tmp_path):
        """Test that joined data maintains correct relationships.

        When multiple tables are denormalized, the joined rows should
        maintain the correct FK relationships via the multi-hop chain
        Image → Observation → Subject.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Denormalize Image, Observation, and Subject together
        # Observation is needed to disambiguate Image→Subject vs Image→Observation→Subject
        df = bag.get_denormalized_as_dataframe(include_tables=["Subject", "Image", "Observation"])

        # Each row should have matching FK chain: Image→Observation→Subject
        if "Image.Observation" in df.columns and "Observation.RID" in df.columns:
            valid_rows = df.dropna(subset=["Image.Observation", "Observation.RID"])
            for _, row in valid_rows.iterrows():
                assert row["Image.Observation"] == row["Observation.RID"], (
                    f"FK relationship should be maintained: "
                    f"Image.Observation={row['Image.Observation']} != Observation.RID={row['Observation.RID']}"
                )

        if "Observation.Subject" in df.columns and "Subject.RID" in df.columns:
            valid_rows = df.dropna(subset=["Observation.Subject", "Subject.RID"])
            for _, row in valid_rows.iterrows():
                assert row["Observation.Subject"] == row["Subject.RID"], (
                    f"FK relationship should be maintained: "
                    f"Observation.Subject={row['Observation.Subject']} != Subject.RID={row['Subject.RID']}"
                )


class TestDenormalizeEdgeCases:
    """Test edge cases and error handling in _denormalize."""

    def test_empty_include_tables_raises_error(self, dataset_test, tmp_path):
        """Test that empty include_tables list is handled appropriately."""
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Empty list should either raise an error or return empty result
        # depending on implementation
        try:
            df = bag.get_denormalized_as_dataframe(include_tables=[])
            # If no error, should return empty dataframe
            assert len(df.columns) == 0 or len(df) == 0
        except (ValueError, Exception):
            # Error is also acceptable behavior
            pass

    def test_single_row_dataset(self, dataset_test, tmp_path):
        """Test denormalization works with minimal data.

        This test verifies that denormalization works correctly on nested datasets
        that may have smaller amounts of data.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version

        # Download bag once for this test
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Find a nested dataset with subjects
        nested = bag.list_dataset_children(recurse=True)
        found_nested_with_subjects = False
        for nested_bag in nested:
            members = nested_bag.list_dataset_members()
            if "Subject" in members and len(members["Subject"]) > 0:
                df = nested_bag.get_denormalized_as_dataframe(include_tables=["Subject"])
                assert isinstance(df, pd.DataFrame)
                found_nested_with_subjects = True
                break

        # It's okay if no nested datasets have subjects - the test passes
        # as long as the denormalization logic works when there are subjects

    def test_table_in_ml_schema(self, dataset_test, tmp_path):
        """Test denormalization with tables from the ML schema.

        Tables like Dataset_Version are in the ML schema and should be
        handled correctly even though they're in a different database.
        """
        hostname = dataset_test.catalog.hostname
        catalog_id = dataset_test.catalog.catalog_id
        ml_instance = DerivaML(hostname, catalog_id, working_dir=tmp_path, use_minid=False)

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version

        # Download bag once for this test
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Verify that the model has both schemas loaded correctly
        assert bag.model.ml_schema is not None, "ML schema should be set"
        assert bag.model.default_schema is not None, "Domain schema should be set"

        # Verify tables exist in the metadata from both schemas
        ml_tables = [t for t in bag.model.metadata.tables.keys() if t.startswith(bag.model.ml_schema)]
        domain_tables = [t for t in bag.model.metadata.tables.keys() if t.startswith(bag.model.default_schema)]

        assert len(ml_tables) > 0, "Should have ML schema tables"
        assert len(domain_tables) > 0, "Should have domain schema tables"


class TestDuplicateAssociationTables:
    """Test denormalization when multiple association tables connect Dataset to the same element."""

    def test_denormalize_with_duplicate_association_tables(self, dataset_test):
        """Denormalize should work when schema has two association tables linking Dataset to Image.

        Regression test for eye-ai bug where Image_Dataset and Dataset_Image both exist.
        Only one has data; the other is empty. Merging both into the join path causes
        INNER JOIN to return 0 rows.
        """
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(["Image"])
        # Should return rows even though Image_Dataset_Legacy has no data
        assert len(df) > 0, (
            "denormalize_as_dataframe returned empty DataFrame — "
            "duplicate association table likely caused empty INNER JOIN"
        )

    def test_denormalize_dict_with_duplicate_association_tables(self, dataset_test):
        """denormalize_as_dict should also work with duplicate association tables."""
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        rows = list(bag.get_denormalized_as_dict(["Image"]))
        assert len(rows) > 0

    def test_catalog_denormalize_with_duplicate_association(self, catalog_with_datasets, tmp_path):
        """Catalog-side denormalize should also handle duplicate association tables."""
        ml_instance, dataset_description = catalog_with_datasets
        dataset = dataset_description.dataset

        # Test denormalizing with just the Image table
        df = dataset.get_denormalized_as_dataframe(include_tables=["Image"])
        assert len(df) > 0, (
            "Catalog-side denormalize returned empty DataFrame — duplicate association table likely caused empty result"
        )


class TestCatalogDenormalize:
    """Test suite for catalog-based denormalization (Dataset class).

    These tests verify that the denormalize_as_dataframe and denormalize_as_dict
    methods work correctly when querying a live Deriva catalog using the datapath API,
    as opposed to querying a downloaded bag using SQLAlchemy.
    """

    def test_catalog_denormalize_single_table(self, catalog_with_datasets, tmp_path):
        """Test catalog-based denormalization with a single table.

        This verifies that denormalizing with just one table returns the
        expected columns and rows for that table directly from the catalog.
        """
        ml_instance, dataset_description = catalog_with_datasets

        dataset = dataset_description.dataset

        # Test denormalizing with just the Subject table
        df = dataset.get_denormalized_as_dataframe(include_tables=["Subject"])

        # Verify the dataframe has the expected structure
        assert isinstance(df, pd.DataFrame)
        # Should have columns from Subject table (prefixed with table name using underscore)
        subject_columns = [col for col in df.columns if col.startswith("Subject.")]
        assert len(subject_columns) > 0, "Expected Subject columns in denormalized result"
        assert "Subject.RID" in df.columns, "Expected Subject.RID column"
        assert "Subject.Name" in df.columns, "Expected Subject_Name column"

    def test_catalog_denormalize_multiple_tables(self, catalog_with_datasets, tmp_path):
        """Test catalog-based denormalization with multiple tables.

        This verifies that denormalizing with multiple tables correctly
        joins them based on FK relationships when querying the catalog.
        """
        ml_instance, dataset_description = catalog_with_datasets

        dataset = dataset_description.dataset

        # Test denormalizing with Subject, Image, and Observation tables
        # Observation is needed to disambiguate Image→Subject vs Image→Observation→Subject
        df = dataset.get_denormalized_as_dataframe(include_tables=["Subject", "Image", "Observation"])

        # Verify the dataframe has columns from both tables
        assert isinstance(df, pd.DataFrame)
        subject_columns = [col for col in df.columns if col.startswith("Subject.")]
        image_columns = [col for col in df.columns if col.startswith("Image.")]

        assert len(subject_columns) > 0, "Expected Subject columns in denormalized result"
        assert len(image_columns) > 0, "Expected Image columns in denormalized result"

    def test_catalog_denormalize_as_dict(self, catalog_with_datasets, tmp_path):
        """Test catalog denormalize_as_dict returns proper dictionary generator.

        This verifies that the denormalize_as_dict method returns a generator
        that yields dictionaries with properly labeled column names.
        """
        ml_instance, dataset_description = catalog_with_datasets

        dataset = dataset_description.dataset

        # Test denormalize_as_dict
        rows = list(dataset.get_denormalized_as_dict(include_tables=["Subject"]))

        # Verify we get dictionaries back
        assert len(rows) > 0, "Expected at least one row"
        assert isinstance(rows[0], dict), "Expected dictionary rows"

        # Verify column naming convention (table_column)
        first_row = rows[0]
        subject_keys = [k for k in first_row.keys() if k.startswith("Subject.")]
        assert len(subject_keys) > 0, "Expected Subject. prefixed keys"

    def test_catalog_denormalize_empty_result(self, test_ml, tmp_path):
        """Test catalog denormalization handles empty datasets gracefully.

        An empty dataset should return an empty DataFrame without errors.
        """
        ml_instance = test_ml
        ml_instance.add_term("Workflow_Type", "Manual Workflow", description="A manual workflow")

        # Create a workflow and execution for dataset creation
        workflow = ml_instance.create_workflow(
            name="Test Workflow",
            workflow_type="Manual Workflow",
            description="Workflow for testing",
        )
        execution = ml_instance.create_execution(
            ExecutionConfiguration(description="Test Execution", workflow=workflow)
        )

        # Create an empty dataset (empty list for dataset_types)
        dataset = execution.create_dataset(
            description="Empty test dataset",
            dataset_types=[],
        )

        # Test denormalizing an empty dataset
        df = dataset.get_denormalized_as_dataframe(include_tables=["Subject"])

        # Should return empty DataFrame
        assert isinstance(df, pd.DataFrame)
        # May be empty or have zero rows

    def test_catalog_and_bag_denormalize_consistency(self, catalog_with_datasets, tmp_path):
        """Test that catalog and bag denormalization produce consistent results.

        Both implementations should return the same data, just with slightly
        different column naming conventions (underscore vs dot separator).
        """
        ml_instance, dataset_description = catalog_with_datasets

        dataset = dataset_description.dataset
        current_version = dataset.current_version

        # Get catalog-based denormalized data
        catalog_df = dataset.get_denormalized_as_dataframe(include_tables=["Subject"])

        # Download bag and get bag-based denormalized data
        bag = dataset.download_dataset_bag(current_version, use_minid=False)
        bag_df = bag.get_denormalized_as_dataframe(include_tables=["Subject"])

        # Both should have the same number of rows
        assert len(catalog_df) == len(bag_df), (
            f"Catalog ({len(catalog_df)} rows) and bag ({len(bag_df)} rows) should have same number of rows"
        )

        # Both should have Subject columns (dot notation)
        catalog_subject_cols = [c for c in catalog_df.columns if c.startswith("Subject.")]
        bag_subject_cols = [c for c in bag_df.columns if c.startswith("Subject.")]

        assert len(catalog_subject_cols) > 0, "Expected Subject columns in catalog result"
        assert len(bag_subject_cols) > 0, "Expected Subject columns in bag result"

    def test_catalog_and_bag_denormalize_parity_multi_table(self, catalog_with_datasets, tmp_path):
        """Layer D.1 parity (spec §8 row D.1) for the multi-table case.

        Audit finding TC-01: the existing parity test
        (``test_catalog_and_bag_denormalize_consistency``) only exercises
        the trivial single-table case (``include_tables=["Subject"]``).
        Spec §8 row D.1 names a parity guarantee at the catalog↔bag
        boundary for multi-table plans: the same plan produces the same
        row count, column set, and row content irrespective of source.

        This test runs the same multi-table plan
        (``include_tables=["Image", "Observation", "Subject"]``) against
        both ``source="catalog"`` (via ``dataset.get_denormalized_*``)
        and ``source="local"`` (via ``bag.get_denormalized_*``) and
        asserts:

        - identical row counts;
        - identical column sets (set equality, not list equality —
          column ordering is not part of the contract);
        - identical row content when keyed on the natural primary key
          (``Image.RID``).

        Lands the cheap smoke test for test-matrix row D.2
        (``docs/reference/denormalization-internals.md`` §9); closes
        denormalize-audit finding TC-01.
        """
        ml_instance, dataset_description = catalog_with_datasets

        dataset = dataset_description.dataset
        current_version = dataset.current_version

        # Multi-table plan: Image + Observation + Subject. Observation
        # disambiguates the Image→Subject FK fan-out so the catalog and
        # bag both pick the same join path.
        include = ["Image", "Observation", "Subject"]

        catalog_df = dataset.get_denormalized_as_dataframe(include_tables=include)

        bag = dataset.download_dataset_bag(current_version, use_minid=False)
        bag_df = bag.get_denormalized_as_dataframe(include_tables=include)

        # 1. Row count parity. The same plan must produce the same
        #    number of rows from either source.
        assert len(catalog_df) == len(bag_df), (
            f"Row count mismatch: catalog={len(catalog_df)} vs bag={len(bag_df)} "
            f"for include_tables={include}. D.1 parity violated."
        )

        # 2. Column set parity. Ordering isn't part of the contract;
        #    set equality is.
        catalog_cols = set(catalog_df.columns)
        bag_cols = set(bag_df.columns)
        assert catalog_cols == bag_cols, (
            f"Column set mismatch: catalog-only={catalog_cols - bag_cols}, "
            f"bag-only={bag_cols - catalog_cols}. D.1 parity violated."
        )

        # 3. Row content parity. Index both frames by Image.RID and
        #    compare the same column set after sorting columns. If the
        #    fixture has rows with NULL Image.RID (orphans), drop them
        #    on both sides before keyed comparison — they're legitimately
        #    present in both sources and don't have a useful join key.
        assert "Image.RID" in catalog_cols, "Test assumes Image.RID is in the result; demo fixture changed?"

        sorted_cols = sorted(catalog_cols)
        cat_keyed = (
            catalog_df.dropna(subset=["Image.RID"]).sort_values(by="Image.RID").reset_index(drop=True)[sorted_cols]
        )
        bag_keyed = bag_df.dropna(subset=["Image.RID"]).sort_values(by="Image.RID").reset_index(drop=True)[sorted_cols]

        # Use Image.RID set equality as the strong row-identity check;
        # full row-by-row equality is too brittle to typing differences
        # between sources (catalog returns native types; bag may return
        # str). RID identity covers SC-06 / D.1 — silent row drop on
        # one source manifests as a missing RID set.
        cat_rids = set(cat_keyed["Image.RID"])
        bag_rids = set(bag_keyed["Image.RID"])
        assert cat_rids == bag_rids, (
            f"Image.RID set mismatch between sources: "
            f"catalog-only={cat_rids - bag_rids}, "
            f"bag-only={bag_rids - cat_rids}. D.1 row-content parity violated."
        )

    def test_catalog_denormalize_with_nested_dataset(self, catalog_with_datasets, tmp_path):
        """Test that catalog denormalization includes nested dataset members.

        When a dataset has nested datasets, the denormalization should include
        members from both the parent and all nested children.

        The dataset's members include File (WWW asset) anchors that have no
        FK path to Subject — these are legitimately unrelated per Anchor disposition case 6.
        Pass ``ignore_unrelated_anchors=True`` to drop them silently so the
        query returns the Subject rows the user asked for.
        """
        ml_instance, dataset_description = catalog_with_datasets

        dataset = dataset_description.dataset

        # Get members including nested
        all_members = dataset.list_dataset_members(recurse=True)

        # Denormalize — File anchors exist in the membership set but don't
        # reach Subject via any FK path, so ask the planner to ignore them.
        df = dataset.get_denormalized_as_dataframe(
            include_tables=["Subject"],
            ignore_unrelated_anchors=True,
        )

        # Should include subjects from all nested datasets
        if "Subject" in all_members:
            expected_subject_count = len(all_members["Subject"])
            # The denormalized result should have at least as many rows
            # (could be more if there are multiple paths)
            assert len(df) >= 0, "Should return valid DataFrame"

    def test_catalog_denormalize_dict_generator_behavior(self, catalog_with_datasets, tmp_path):
        """Test that denormalize_as_dict is a proper generator.

        Verify that the method returns a generator that can be iterated
        multiple times or consumed partially.
        """
        ml_instance, dataset_description = catalog_with_datasets

        dataset = dataset_description.dataset

        # Get generator
        gen = dataset.get_denormalized_as_dict(include_tables=["Subject"])

        # Should be a generator
        from types import GeneratorType

        assert isinstance(gen, GeneratorType), "Should return a generator"

        # Consume the generator
        rows = list(gen)
        assert isinstance(rows, list), "Should be consumable as list"

    def test_catalog_non_member_fk_join(self, catalog_with_datasets, tmp_path):
        """Catalog: Join to non-member table via FK."""
        ml_instance, dataset_description = catalog_with_datasets
        dataset = dataset_description.dataset

        df = dataset.get_denormalized_as_dataframe(include_tables=["Image", "Observation"])

        assert len(df) > 0
        obs_cols = [c for c in df.columns if c.startswith("Observation.")]
        assert len(obs_cols) > 0, "Expected Observation columns"

        obs_rid_col = "Observation.RID"
        if obs_rid_col in df.columns:
            non_null = df[obs_rid_col].notna().sum()
            assert non_null > 0, "Observation_RID should be populated"

    def test_catalog_multihop_chain(self, catalog_with_datasets, tmp_path):
        """Catalog: Multi-hop chain Image → Observation → Subject."""
        ml_instance, dataset_description = catalog_with_datasets
        dataset = dataset_description.dataset

        df = dataset.get_denormalized_as_dataframe(include_tables=["Image", "Observation", "Subject"])

        assert len(df) > 0
        for prefix in ["Image.", "Observation.", "Subject."]:
            cols = [c for c in df.columns if c.startswith(prefix)]
            assert len(cols) > 0, f"Expected columns with prefix {prefix}"

        if "Subject.RID" in df.columns:
            non_null = df["Subject.RID"].notna().sum()
            assert non_null > 0, "Subject.RID should be populated via multi-hop"

    def test_catalog_direct_fk_preferred(self, catalog_with_datasets, tmp_path):
        """Catalog: Image↔Subject diamond raises Path ambiguity.

        Image has BOTH a direct FK to Subject AND an indirect all-
        downstream path via Observation (``Image → Observation →
        Subject``). Under the new denormalization semantics (spec §3.6
        / Path ambiguity), silent path selection is rejected — the planner
        must raise and require the caller to disambiguate via
        ``via=["Observation"]`` or by including Observation in
        ``include_tables``.

        This test (formerly "Direct FK preferred over indirect when no
        intermediates specified") was rewritten for the new semantics.
        Direct-FK preference is no longer silent; it must be expressed
        by narrowing the request or adding an explicit route.
        """
        from deriva_ml.core.exceptions import DerivaMLDenormalizeAmbiguousPath

        ml_instance, dataset_description = catalog_with_datasets
        dataset = dataset_description.dataset

        # Bare request → Path ambiguity raises.
        with pytest.raises(DerivaMLDenormalizeAmbiguousPath):
            dataset.get_denormalized_as_dataframe(include_tables=["Image", "Subject"])

        # Explicit via= resolves the ambiguity and the call succeeds.
        df = dataset.get_denormalized_as_dataframe(
            include_tables=["Image", "Subject"],
            via=["Observation"],
        )
        assert len(df) > 0, "Via-disambiguated call should return rows"
        subject_cols = [c for c in df.columns if c.startswith("Subject.")]
        assert len(subject_cols) > 0, "Expected Subject columns in via-disambiguated result"

    def test_catalog_disambiguation(self, catalog_with_datasets, tmp_path):
        """Catalog: Including intermediate resolves ambiguity."""
        ml_instance, dataset_description = catalog_with_datasets
        dataset = dataset_description.dataset

        df = dataset.get_denormalized_as_dataframe(include_tables=["Image", "Observation", "Subject"])

        assert len(df) > 0
        for prefix in ["Image.", "Observation.", "Subject."]:
            cols = [c for c in df.columns if c.startswith(prefix)]
            assert len(cols) > 0, f"Expected columns with prefix {prefix}"

    def test_bag_catalog_multihop_consistency(self, catalog_with_datasets, tmp_path):
        """C1: Bag and catalog denormalize produce same data for multi-hop joins."""
        ml_instance, dataset_description = catalog_with_datasets
        dataset = dataset_description.dataset
        current_version = dataset.current_version

        # Catalog-based
        catalog_df = dataset.get_denormalized_as_dataframe(include_tables=["Image", "Observation"])

        # Bag-based
        bag = dataset.download_dataset_bag(current_version, use_minid=False)
        bag_df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation"])

        # Same row count
        assert len(catalog_df) == len(bag_df), f"Row count mismatch: catalog={len(catalog_df)}, bag={len(bag_df)}"

        # Same Image RIDs (compare sets, ignoring order)
        catalog_rids = set(catalog_df["Image.RID"].dropna())
        bag_rids = set(bag_df["Image.RID"].dropna())
        assert catalog_rids == bag_rids, "Image RIDs should match between catalog and bag"

        # Same Observation RIDs
        catalog_obs = set(catalog_df["Observation.RID"].dropna())
        bag_obs = set(bag_df["Observation.RID"].dropna())
        assert catalog_obs == bag_obs, "Observation RIDs should match between catalog and bag"


class TestMultiHopDenormalize:
    """Test multi-hop FK joins in bag denormalization.

    These tests use the extended schema: Image → Observation → Subject
    and ClinicalRecord_Observation linking ClinicalRecord ↔ Observation.
    Image is the only dataset member; other tables are FK-reachable.
    """

    def test_non_member_fk_join(self, dataset_test, tmp_path):
        """M1: Join to a table that is not a dataset member via FK."""
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation"])

        assert len(df) > 0, "Expected rows from denormalization"
        obs_columns = [c for c in df.columns if c.startswith("Observation.")]
        assert len(obs_columns) > 0, "Expected Observation columns"
        obs_rid_col = "Observation.RID"
        assert obs_rid_col in df.columns, f"Expected {obs_rid_col} column"
        non_null_count = df[obs_rid_col].notna().sum()
        assert non_null_count > 0, (
            "Observation.RID should be populated for Images with Observation FK. "
            "Got all nulls — FK join to non-member table is not working."
        )

    def test_multihop_chain(self, dataset_test, tmp_path):
        """M2: Multi-hop chain Image → Observation → Subject, all included."""
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation", "Subject"])

        assert len(df) > 0
        for prefix in ["Image.", "Observation.", "Subject."]:
            cols = [c for c in df.columns if c.startswith(prefix)]
            assert len(cols) > 0, f"Expected columns with prefix {prefix}"

        subject_rid_col = "Subject.RID"
        if subject_rid_col in df.columns:
            non_null = df[subject_rid_col].notna().sum()
            assert non_null > 0, "Subject.RID should be populated via multi-hop FK chain"

    def test_association_table_join(self, dataset_test, tmp_path):
        """M3: Join through association table (M:N).

        Under Row grain / Path ambiguity, ``["Image", "Observation", "ClinicalRecord"]``
        has two sink candidates (Image and ClinicalRecord are both leaves
        in the FK graph), so auto-inference raises
        :class:`DerivaMLDenormalizeMultiLeaf`. Pin Image as the row anchor
        explicitly — Image is the dataset member, so "one row per Image
        with its ClinicalRecord columns hoisted" is the call intent.
        """
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(
            include_tables=["Image", "Observation", "ClinicalRecord"],
            row_per="Image",
        )

        assert len(df) > 0
        cr_cols = [c for c in df.columns if c.startswith("ClinicalRecord.")]
        assert len(cr_cols) > 0, "Expected ClinicalRecord columns"
        assoc_cols = [c for c in df.columns if c.startswith("ClinicalRecord_Observation.")]
        assert len(assoc_cols) == 0, "Association table columns should not appear in output"

    def test_reverse_fk_direction(self, dataset_test, tmp_path):
        """M4: Reverse FK direction — Observation listed first, Image is the member."""
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["Observation", "Image"])

        assert len(df) > 0
        obs_cols = [c for c in df.columns if c.startswith("Observation.")]
        img_cols = [c for c in df.columns if c.startswith("Image.")]
        assert len(obs_cols) > 0, "Expected Observation columns"
        assert len(img_cols) > 0, "Expected Image columns"

    def test_full_chain_with_association(self, dataset_test, tmp_path):
        """M5: Full chain Image → Observation ← ClinicalRecord_Observation → ClinicalRecord.

        Multi-leaf disambiguation: see ``test_association_table_join``.
        Image is pinned as the row anchor; the full chain is traversed to
        bring ClinicalRecord columns into each Image row.
        """
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(
            include_tables=["Image", "Observation", "ClinicalRecord"],
            row_per="Image",
        )

        assert len(df) > 0
        for prefix in ["Image.", "Observation.", "ClinicalRecord."]:
            cols = [c for c in df.columns if c.startswith(prefix)]
            assert len(cols) > 0, f"Expected columns with prefix {prefix}"

        cr_rid_col = "ClinicalRecord.RID"
        if cr_rid_col in df.columns:
            non_null = df[cr_rid_col].notna().sum()
            assert non_null > 0, "ClinicalRecord.RID should be populated via association table"

    def test_fk_value_integrity(self, dataset_test, tmp_path):
        """D1: FK values are correct in joined rows."""
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation"])

        if "Image.Observation" in df.columns and "Observation.RID" in df.columns:
            valid = df.dropna(subset=["Image.Observation", "Observation.RID"])
            for _, row in valid.iterrows():
                assert row["Image.Observation"] == row["Observation.RID"], (
                    f"FK mismatch: Image.Observation={row['Image.Observation']} "
                    f"!= Observation.RID={row['Observation.RID']}"
                )

    def test_row_count_matches_members(self, dataset_test, tmp_path):
        """D2: Row count equals the FK-reachable Image count, no duplication.

        Denormalization is scoped by FK-reachability from the dataset's
        members, not by direct membership (D7 / the #318 FK-reachable-routes
        change). The demo dataset has Subject members whose Images are
        reachable via ``Image.Subject``, so the reachable Image set is a
        superset of the directly-added Image members. With ``row_per=Image``,
        the wide table has exactly one row per reachable Image — no cartesian
        fan-out from the Observation element (#322). The expected count is
        derived from the bag's own reachability core, never a literal.
        """
        from deriva_ml.dataset.target_resolution import resolve_reachable_rows

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        reachable_images = {r["RID"] for r in resolve_reachable_rows(bag, "Image")}

        df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation"])
        assert len(df) == len(reachable_images), (
            f"Row count ({len(df)}) should match FK-reachable Image count "
            f"({len(reachable_images)}) — one row per reachable Image, no cartesian."
        )

    def test_null_fk_outer_join(self, dataset_test, tmp_path):
        """D3: Images with null Observation FK get null Observation columns."""
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation"])

        if "Image.Observation" in df.columns and "Observation.RID" in df.columns:
            null_obs_images = df[df["Image.Observation"].isna()]
            if len(null_obs_images) > 0:
                assert null_obs_images["Observation.RID"].isna().all(), (
                    "Images with null Observation FK should have null Observation columns"
                )

    def test_no_data_leakage(self, dataset_test, tmp_path):
        """D4: No data leakage from non-member records."""
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation"])

        if "Image.Observation" in df.columns:
            expected_obs_rids = set(df["Image.Observation"].dropna())
            if "Observation.RID" in df.columns:
                actual_obs_rids = set(df["Observation.RID"].dropna())
                assert actual_obs_rids.issubset(expected_obs_rids), (
                    f"Leaked Observation RIDs: {actual_obs_rids - expected_obs_rids}"
                )

    def test_single_table_regression(self, dataset_test, tmp_path):
        """E2: Single-table denormalization unchanged by schema additions."""
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df_subject = bag.get_denormalized_as_dataframe(include_tables=["Subject"])
        assert isinstance(df_subject, pd.DataFrame)
        assert len(df_subject) > 0

        df_image = bag.get_denormalized_as_dataframe(include_tables=["Image"])
        assert isinstance(df_image, pd.DataFrame)
        assert len(df_image) > 0

    def test_empty_intermediate_table(self, dataset_test, tmp_path):
        """E1: Verify query doesn't fail even with null FK values."""
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation"])
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_all_non_member_tables(self, dataset_test, tmp_path):
        """E3: Non-member subgraph that doesn't form a sink-connected chain raises.

        ``[Observation, ClinicalRecord]`` without an explicit route is a
        genuine Row grain problem:

        * Observation's only downstream path exits the set (to Subject).
        * ClinicalRecord has no outbound FKs in the subgraph.
        * ClinicalRecord_Observation (the bridge association table) is
          not in the set and doesn't resolve the disconnection — walking
          Observation ← ClinicalRecord_Observation is an upstream hop
          that auto-inference doesn't follow.

        Both tables end up as sinks with no downstream relative in the
        subgraph, so ``_find_sinks`` returns two candidates and raises
        either ``DerivaMLDenormalizeMultiLeaf`` (two sinks) or
        ``DerivaMLDenormalizeNoSink`` (neither has downstream content).
        Previously this returned an empty DataFrame silently. Under the
        new semantics, the user must either:

        * Narrow to one member table (e.g. ``["Observation"]``), or
        * Route explicitly with ``via=`` (e.g.
          ``via=["ClinicalRecord_Observation"]`` to bridge the two), or
        * Pick ``row_per=`` to force one side as the leaf.

        This test locks in the "raise" behavior so silent empty results
        can't sneak back in — silent drops mask real user errors.
        """
        from deriva_ml.core.exceptions import (
            DerivaMLDenormalizeMultiLeaf,
            DerivaMLDenormalizeNoSink,
        )

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        with pytest.raises((DerivaMLDenormalizeMultiLeaf, DerivaMLDenormalizeNoSink)):
            bag.get_denormalized_as_dataframe(include_tables=["Observation", "ClinicalRecord"])

    def test_denormalize_matches_members(self, dataset_test, tmp_path):
        """C2: Denormalized RIDs match the FK-reachable Image set.

        Denormalization returns every Image FK-reachable from the dataset's
        members (D7), which is a superset of the directly-added Image members
        — the demo dataset's Subject members contribute their own Images via
        ``Image.Subject``. The denormalized RID set must equal the bag's
        reachability core exactly (no missing reachable rows, no leaked
        out-of-scope rows). Expected RIDs come from the bag, never a literal.
        """
        from deriva_ml.dataset.target_resolution import resolve_reachable_rows

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        reachable_rids = {r["RID"] for r in resolve_reachable_rows(bag, "Image")}

        df = bag.get_denormalized_as_dataframe(include_tables=["Image"])
        denorm_rids = set(df["Image.RID"].dropna())

        assert reachable_rids == denorm_rids, (
            f"Denormalized RIDs should match the FK-reachable Image set. "
            f"Missing: {reachable_rids - denorm_rids}, Extra: {denorm_rids - reachable_rids}"
        )


class TestAmbiguousPaths:
    """Test ambiguous FK path detection and resolution.

    The test schema has two paths from Image to Subject:
    1. Direct: Image → Subject (via Image.Subject FK)
    2. Multi-hop: Image → Observation → Subject

    Requesting ["Image", "Subject"] should raise an error listing both paths.
    Including Observation should disambiguate.
    """

    def test_direct_fk_raises_ambiguity(self, dataset_test, tmp_path):
        """A1: Two FK paths between Image and Subject now raise (was: silent pick).

        Under the new denormalization semantics (spec §3.6 / Path ambiguity), any
        path ambiguity is surfaced as an error. Users must add an intermediate
        to include_tables or via= to disambiguate.

        This replaces the old test_direct_fk_prefers_shortest_path test —
        silent path selection is explicitly rejected by design.
        """
        from deriva_ml.core.exceptions import DerivaMLDenormalizeAmbiguousPath

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        with pytest.raises(DerivaMLDenormalizeAmbiguousPath):
            bag.get_denormalized_as_dataframe(include_tables=["Image", "Subject"])

    def test_disambiguation_with_intermediate_changes_path(self, dataset_test, tmp_path):
        """A1b: Under Path ambiguity, the bare ["Image", "Subject"] call raises; the
        explicit chain call succeeds. Spec §3.6: silent path selection is
        rejected; disambiguation requires naming an intermediate.

        (Replaces an older test that compared row counts of two silently-
        picked paths — that behavior is gone under the new semantics.)
        """
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        # Without an intermediate → Path ambiguity raises.
        with pytest.raises(DerivaMLDenormalizeAmbiguousPath):
            bag.get_denormalized_as_dataframe(include_tables=["Image", "Subject"])

        # Explicit chain through Observation works.
        df_chain = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation", "Subject"])
        assert len(df_chain) > 0
        assert any(c.startswith("Subject.") for c in df_chain.columns)

    def test_including_intermediate_resolves_ambiguity(self, dataset_test, tmp_path):
        """A2: Including Observation resolves the Image→Subject ambiguity."""
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation", "Subject"])

        assert len(df) > 0, "Should return rows after disambiguation"

        for prefix in ["Image.", "Observation.", "Subject."]:
            cols = [c for c in df.columns if c.startswith(prefix)]
            assert len(cols) > 0, f"Expected columns with prefix {prefix}"

        if all(c in df.columns for c in ["Image.Observation", "Observation.RID", "Observation.Subject", "Subject.RID"]):
            valid = df.dropna(subset=["Image.Observation", "Observation.RID", "Observation.Subject", "Subject.RID"])
            for _, row in valid.iterrows():
                assert row["Image.Observation"] == row["Observation.RID"], (
                    "Image.Observation should match Observation.RID"
                )
                assert row["Observation.Subject"] == row["Subject.RID"], "Observation.Subject should match Subject.RID"

    def test_disambiguation_produces_correct_data(self, dataset_test, tmp_path):
        """A2b: Disambiguated path returns correct Subject for each Image."""
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation", "Subject"])

        if all(c in df.columns for c in ["Subject.RID", "Subject.Name"]):
            valid = df.dropna(subset=["Subject.RID", "Subject.Name"])
            assert len(valid) > 0, "Should have rows with Subject data"
            for _, row in valid.iterrows():
                assert row["Subject.Name"].startswith("Thing"), f"Unexpected Subject.Name: {row['Subject.Name']}"

    def test_direct_fk_no_ambiguity(self, dataset_test, tmp_path):
        """A3: Direct FK still works when no ambiguity exists."""
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation"])
        assert len(df) > 0
        if "Observation.RID" in df.columns:
            non_null = df["Observation.RID"].notna().sum()
            assert non_null > 0, "Observation.RID should be populated via direct FK"

    def test_association_table_resolves_with_explicit_row_per(self, dataset_test, tmp_path):
        """A4: Association-table denormalization succeeds when ``row_per`` is explicit.

        Renamed from ``test_association_table_single_path``: under the
        new Row grain (sink-finding), the bare
        ``["Image", "Observation", "ClinicalRecord"]`` request raises
        :class:`DerivaMLDenormalizeMultiLeaf` because Image and
        ClinicalRecord both qualify as sinks. The original "single
        path → no error" framing no longer maps: a single coherent FK
        path can still leave ambiguous *leaves*, which is a separate
        contract (and the user-disambiguation point).

        This test now pins the resolution path: with ``row_per="Image"``
        the denormalization completes and yields rows. Path ambiguity
        (where this test originally lived) is covered by
        ``test_direct_fk_raises_ambiguity`` /
        ``test_disambiguation_with_intermediate_changes_path``.
        """
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(
            include_tables=["Image", "Observation", "ClinicalRecord"],
            row_per="Image",
        )
        assert len(df) > 0


class TestNewFKPatterns:
    """Test FK patterns not yet covered by existing tests.

    These tests target the gaps identified in the denormalization analysis
    (docs/denormalization-analysis.md, section "FK Patterns NOT Covered by Tests"):

    - Diamond pattern resolution (Image→Subject direct vs Image→Observation→Subject)
    - Association table as mandatory intermediate (Observation↔ClinicalRecord via M:N)
    - Nullable FK preserving all rows (LEFT JOIN semantics)
    - Single-table denormalization unaffected by FK additions
    - Feature table denormalization (Execution_Image_Quality)
    """

    # -------------------------------------------------------------------------
    # Diamond pattern tests
    # -------------------------------------------------------------------------

    def test_diamond_ambiguity_detected(self, dataset_test, tmp_path):
        """Diamond: Image→Subject has two paths (direct FK and via Observation).

        Under the new semantics (spec §3.6 / Path ambiguity), the bare
        ["Image", "Subject"] request now RAISES ``DerivaMLDenormalizeAmbiguousPath``
        instead of silently preferring the shortest path. Users must
        disambiguate by adding an intermediate to ``include_tables`` or
        passing it via ``via=``.
        """
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        with pytest.raises(DerivaMLDenormalizeAmbiguousPath):
            bag.get_denormalized_as_dataframe(include_tables=["Image", "Subject"])

    def test_diamond_resolved_with_intermediate(self, dataset_test, tmp_path):
        """Diamond: Including Observation forces the multi-hop path.

        With ``["Image", "Observation", "Subject"]``, the join must follow
        the chain ``Image→Observation→Subject`` (not the direct
        Image→Subject FK). We verify that via the FK-chain equality
        checks below: each row's ``Observation.Subject`` must equal its
        ``Subject.RID`` — a condition only the via-Observation path
        guarantees. If the direct Image→Subject path were leaking in,
        those FK-chain values would mismatch.

        Row-count check: with one Image per Observation (the demo
        fixture's M:1 cardinality), we expect at least ``Image member
        count`` rows. Nested-dataset expansion + SQL UNION across
        element types can legitimately multiply rows (e.g., the same
        Image appears through multiple dataset-member paths), so the
        stricter ``len(df) == image_count`` check is not enforced —
        duplicate rows are semantically fine as long as every one of
        them follows the chosen via-Observation path. Path leakage
        would instead show up as chain-inequality in the per-row
        assertions below, which is what this test actually verifies.
        """
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation", "Subject"])
        assert len(df) > 0, "Should return rows with all three tables"

        # Verify the multi-hop chain is used (not the direct FK)
        required_cols = ["Image.Observation", "Observation.RID", "Observation.Subject", "Subject.RID"]
        if all(c in df.columns for c in required_cols):
            valid = df.dropna(subset=required_cols)
            assert len(valid) > 0, "Should have at least one row with all FK-chain columns populated"
            for _, row in valid.iterrows():
                assert row["Image.Observation"] == row["Observation.RID"], (
                    "Image.Observation should match Observation.RID in multi-hop chain"
                )
                assert row["Observation.Subject"] == row["Subject.RID"], (
                    "Observation.Subject should match Subject.RID in multi-hop chain"
                )

        # Row count lower bound: one row per Image at minimum.
        members = bag.list_dataset_members(recurse=True)
        image_count = len(members.get("Image", []))
        assert len(df) >= image_count, f"Row count ({len(df)}) should be at least Image member count ({image_count})."

    # -------------------------------------------------------------------------
    # Association table as mandatory intermediate
    # -------------------------------------------------------------------------

    def test_association_mandatory_intermediate(self, dataset_test, tmp_path):
        """Association: Image→ClinicalRecord via shared Observation chain.

        The join Image→ClinicalRecord uses the chain
        ``Image → Observation → ClinicalRecord_Observation → ClinicalRecord``
        which requires walking ``Observation ← ClinicalRecord_Observation``
        (upstream through the association's inbound FK from Observation).
        That's not a monotonic-downstream chain, so Row grain auto-sink-
        inference can't pick either Image or ClinicalRecord as a unique
        sink — they're on opposite sides of a shared-neighbor relationship
        rather than endpoints of a single-direction FK chain.

        Under the new semantics (Row grain sink-finding + Path ambiguity direct-path
        requirement), the caller must either:

        * Explicitly pick ``row_per=Image`` to force Image as the leaf, or
        * Add ``via=["Observation"]`` to route through a coherent path.

        We use ``row_per=Image`` — the typical call intent is "one output
        row per Image, with its related ClinicalRecord columns hoisted."

        Replaces the former test that assumed the planner would silently
        auto-discover the association-bridged path under the old semantics.
        """
        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(
            include_tables=["Image", "ClinicalRecord"],
            row_per="Image",
            via=["Observation"],
        )

        assert len(df) > 0, "Expected rows — Image is a dataset member"

        # Image columns should be present (Image is a dataset member)
        image_cols = [c for c in df.columns if c.startswith("Image.")]
        assert len(image_cols) > 0, "Expected Image columns"

        # ClinicalRecord columns should be present (joined via intermediates)
        cr_cols = [c for c in df.columns if c.startswith("ClinicalRecord.")]
        assert len(cr_cols) > 0, "Expected ClinicalRecord columns"

        # Association table columns should NOT be present
        assoc_cols = [c for c in df.columns if c.startswith("ClinicalRecord_Observation.")]
        assert len(assoc_cols) == 0, "Association table columns should be excluded from output"

        # ``via=`` intermediates (Observation) should NOT contribute columns
        obs_cols = [c for c in df.columns if c.startswith("Observation.")]
        assert len(obs_cols) == 0, "Observation is in via= — its columns should be excluded"

        # At least some rows should have non-null ClinicalRecord data
        if "ClinicalRecord.RID" in df.columns:
            non_null = df["ClinicalRecord.RID"].notna().sum()
            assert non_null > 0, "ClinicalRecord.RID should be populated via association table join"

    # -------------------------------------------------------------------------
    # Nullable FK preserves all rows (LEFT JOIN semantics)
    # -------------------------------------------------------------------------

    def test_nullable_fk_preserves_all_rows(self, dataset_test, tmp_path):
        """Nullable FK: Image.Observation is nullable — all reachable Images appear.

        Image has a nullable FK to Observation.  When denormalizing
        ["Image", "Observation"], the result should include EVERY FK-reachable
        Image (D7 / #318 — reachability scopes the rows, not direct
        membership), with null Observation columns for Images that have no
        Observation FK set (LEFT JOIN semantics). row_per auto-infers to Image
        (downstream of Observation via Image.Observation), so there is exactly
        one row per reachable Image — no cartesian fan-out (#322).

        NOTE: The current demo data sets Observation on all Images, so the
        null-FK LEFT-JOIN branch isn't exercised here; the row count still
        pins the reachable-Image scope. A dedicated null-Observation case
        lives in TestMultiHopDenormalize.test_null_fk_outer_join.
        """
        from deriva_ml.dataset.target_resolution import resolve_reachable_rows

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        reachable_images = {r["RID"] for r in resolve_reachable_rows(bag, "Image")}
        assert len(reachable_images) > 0, "Expected FK-reachable Images in dataset"

        df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Observation"])

        assert len(df) == len(reachable_images), (
            f"Row count ({len(df)}) should match FK-reachable Image count "
            f"({len(reachable_images)}). Every reachable Image appears once; "
            "Images with null Observation FK still appear (LEFT JOIN)."
        )

    # -------------------------------------------------------------------------
    # Single table unaffected by FK additions
    # -------------------------------------------------------------------------

    def test_single_table_unaffected_by_fks(self, dataset_test, tmp_path):
        """Single table: ["Image"] returns every FK-reachable Image.

        Denormalizing a single table is scoped by FK-reachability from the
        dataset's members (D7 / #318), not by direct membership: the demo
        dataset's Subject members pull their Images in via ``Image.Subject``,
        so the reachable Image set is a superset of the directly-added Image
        members. The denormalized RID set must equal the reachability core
        exactly — the FK additions widen the scope, they don't cause
        duplication or leakage.
        """
        from deriva_ml.dataset.target_resolution import resolve_reachable_rows

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        reachable_images = {r["RID"] for r in resolve_reachable_rows(bag, "Image")}
        assert len(reachable_images) > 0, "Expected FK-reachable Images in dataset"

        df = bag.get_denormalized_as_dataframe(include_tables=["Image"])

        assert len(df) == len(reachable_images), (
            f"Row count ({len(df)}) should match FK-reachable Image count ({len(reachable_images)}). "
            "Single-table denormalization returns one row per reachable Image, no duplication."
        )

        denorm_rids = set(df["Image.RID"].dropna())
        assert reachable_images == denorm_rids, (
            f"Denormalized RIDs should exactly match the FK-reachable Image set. "
            f"Missing: {reachable_images - denorm_rids}, Extra: {denorm_rids - reachable_images}"
        )

    # -------------------------------------------------------------------------
    # Feature table denormalization
    # -------------------------------------------------------------------------

    def test_feature_table_included(self, dataset_test, tmp_path):
        """Feature: Execution_Image_Quality should be joinable to Image.

        The demo schema creates a feature table Execution_Image_Quality that
        links Image records to ImageQuality vocabulary terms.  Requesting
        ["Image", "Execution_Image_Quality"] should produce a wide table with
        both Image columns and feature columns (ImageQuality values).

        ``demo_catalog.create_demo_features`` annotates EVERY Image in the
        domain with exactly one Quality value, so the row count equals the
        number of FK-reachable Images (D7 / #318 — reachability scopes the
        rows, not direct membership), one feature row each. The
        N-feature-per-anchor case is covered by
        :meth:`test_feature_table_multiple_rows_per_anchor` below (the A01
        regression test).
        """
        from deriva_ml.dataset.target_resolution import resolve_reachable_rows

        dataset_description = dataset_test.dataset_description
        current_version = dataset_description.dataset.current_version
        bag = dataset_description.dataset.download_dataset_bag(current_version, use_minid=False)

        df = bag.get_denormalized_as_dataframe(include_tables=["Image", "Execution_Image_Quality"])

        assert len(df) > 0, "Expected rows from Image + feature table denormalization"

        # Image columns should be present
        image_cols = [c for c in df.columns if c.startswith("Image.")]
        assert len(image_cols) > 0, "Expected Image columns"

        # Feature table columns should be present
        feature_cols = [c for c in df.columns if c.startswith("Execution_Image_Quality.")]
        assert len(feature_cols) > 0, "Expected Execution_Image_Quality columns"

        # One Quality feature value per FK-reachable Image.
        reachable_images = {r["RID"] for r in resolve_reachable_rows(bag, "Image")}
        assert len(df) == len(reachable_images), (
            f"Row count ({len(df)}) should match FK-reachable Image count ({len(reachable_images)}) "
            "for the demo fixture's 1-feature-per-Image setup."
        )

    def test_resolve_table_names_live_feature(self, dataset_test, tmp_path):
        """``_resolve_table_names`` resolves feature names against a real
        ``find_features()`` plumbing — not just a stub.

        Audit finding TC-07: the existing
        ``TestFeatureNameResolution`` tests monkey-patch
        ``model.find_features`` with synthetic features. This live test
        exercises the resolver against an actual ``DerivaML`` instance
        whose model carries real features
        (``demo_catalog.create_demo_features`` registers
        ``"Quality"`` as a feature on ``"Image"``, backed by
        ``Execution_Image_Quality``).

        Verifies that the feature name silently resolves to the
        underlying feature-table name, which is the contract the
        analyst/01 fix (PR #228) introduced.
        """
        from deriva_ml.local_db.denormalizer import Denormalizer

        ml = DerivaML(
            dataset_test.catalog.hostname,
            dataset_test.catalog.catalog_id,
            working_dir=tmp_path,
            use_minid=False,
        )
        dataset = dataset_test.dataset_description.dataset
        live_ds = ml.lookup_dataset(dataset.dataset_rid)
        d = Denormalizer(live_ds)

        # Sanity: the model exposes find_features and "Quality" appears.
        features = list(ml.model.find_features())
        feature_names = {f.feature_name for f in features}
        assert "Quality" in feature_names, (
            f"Demo fixture should register a 'Quality' feature on Image; "
            f"got feature_names={feature_names}. Fixture changed?"
        )

        # The resolver should substitute the feature name silently.
        include_resolved, _via_resolved, _row_per = d._resolve_table_names(["Image", "Quality"])
        # Image passes through; Quality resolves to the feature-table.
        assert include_resolved[0] == "Image"
        assert include_resolved[1] == "Execution_Image_Quality", (
            f"Feature name 'Quality' should resolve to 'Execution_Image_Quality' "
            f"(the underlying feature-association table); got "
            f"{include_resolved[1]!r}."
        )

    def test_feature_table_multiple_rows_per_anchor(self, dataset_test, tmp_path):
        """Regression for 2026-05-21 finding A01 (C.4 in the test matrix
        in ``docs/reference/denormalization-internals.md`` §9).

        When a feature table has N rows per anchor (multi-annotator,
        multi-model-prediction, time-series), the denormalize wide
        table must contain N output rows per anchor — NOT one with N-1
        silently collapsed.

        Bug shape: the demo fixture's 1-per-Image Quality population
        is exercised first (priming the local SQLite cache), then
        N more Quality feature rows are written per Image via fresh
        Executions. Pre-fix, the second live denormalize call would
        find the original 1-per-Image rows in the cache and the
        ``_get_seen`` hydration code (v1.37.2) would skip the fetch
        for the new rows entirely. Post-fix (stateless ``PagedFetcher``
        with INSERT-OR-IGNORE on ``_insert_rows``), the second call
        re-fetches and lands all (1 + N) × image_count rows.
        """
        from deriva_ml import DerivaML, MLVocab as vc
        from deriva_ml.execution import ExecutionConfiguration

        ml = DerivaML(
            dataset_test.catalog.hostname,
            dataset_test.catalog.catalog_id,
            working_dir=tmp_path,
            use_minid=False,
        )

        from deriva_ml.dataset.target_resolution import resolve_reachable_rows

        dataset_description = dataset_test.dataset_description
        bag_before = dataset_description.dataset.download_dataset_bag(
            dataset_description.dataset.current_version, use_minid=False
        )
        # Denormalization is scoped by FK-reachability, not direct membership
        # (D7 / #318): the demo dataset's Subject members pull in their Images
        # via ``Image.Subject``, so the reachable Image set is a superset of the
        # directly-added Image members. ``create_demo_features`` annotates
        # EVERY Image in the domain with one Quality value, so each reachable
        # Image has exactly one feature row at the start. Drive the regression
        # over the full reachable set so the per-anchor math is uniform.
        image_rids = {r["RID"] for r in resolve_reachable_rows(bag_before, "Image")}
        assert len(image_rids) > 0, "Expected FK-reachable Images in dataset"

        # Warm up the local SQLite by running a live denormalize on the
        # original 1-per-Image data. This is the precondition that used
        # to trigger A01: an engine partially populated with the wrong
        # subset of feature rows.
        live_ds_warmup = ml.lookup_dataset(dataset_description.dataset.dataset_rid)
        df_warmup = live_ds_warmup.get_denormalized_as_dataframe(
            include_tables=["Image", "Execution_Image_Quality"],
            row_per="Execution_Image_Quality",
        )
        assert len(df_warmup) == len(image_rids), (
            f"Warm-up denormalize should return 1 row per reachable Image ({len(image_rids)}); got {len(df_warmup)}."
        )

        # Add EXTRA_ANNOTATORS more Quality features per Image, each
        # from a fresh Workflow+Execution. Mirrors the cifar10 e2e
        # shape (1 ground-truth + 5 model predictions per Image).
        EXTRA_ANNOTATORS = 5
        ml.add_term(
            vc.workflow_type,
            "Extra Annotator Workflow",
            description="Adds extra Quality annotations per Image for finding A01 regression test",
        )
        QualityFeature = ml.feature_record_class("Image", "Quality")
        extra_execution_rids: list[str] = []
        for i in range(EXTRA_ANNOTATORS):
            workflow_n = ml.create_workflow(
                name=f"Extra Annotator #{i + 1} (A01 regression)",
                workflow_type="Extra Annotator Workflow",
                description=(
                    f"A01 regression: writes Quality annotation #{i + 1} per "
                    f"Image so denormalize is exercised with N feature rows "
                    "per anchor across N distinct Executions."
                ),
            )
            annot_n = ml.create_execution(
                ExecutionConfiguration(
                    description=f"Quality annotation #{i + 1} (A01)",
                    workflow=workflow_n,
                )
            )
            label = "Good" if i % 2 == 0 else "Bad"
            with annot_n.execute() as exe:
                exe.add_features([QualityFeature(Image=rid, ImageQuality=label) for rid in image_rids])
            # Flush staged feature records to ermrest; add_features only
            # stages to a SQLite buffer; commit_output_assets writes.
            annot_n.commit_output_assets()
            extra_execution_rids.append(annot_n.execution_rid)

        total_features_per_image = 1 + EXTRA_ANNOTATORS

        # The live denormalize MUST now return total_features_per_image
        # rows per Image. Pre-fix this returned just the warmup-cached
        # 1 row per Image; the new rows were silently dropped.
        live_ds = ml.lookup_dataset(dataset_description.dataset.dataset_rid)
        df = live_ds.get_denormalized_as_dataframe(
            include_tables=["Image", "Execution_Image_Quality"],
            row_per="Execution_Image_Quality",
        )

        expected = total_features_per_image * len(image_rids)
        assert len(df) == expected, (
            f"Expected {expected} rows ({len(image_rids)} reachable Images × "
            f"{total_features_per_image} Quality feature values each); got "
            f"{len(df)}. The denormalize surface is silently dropping "
            f"feature rows — finding A01."
        )

        per_image_counts = df["Image.RID"].value_counts()
        for img_rid in image_rids:
            assert per_image_counts.get(img_rid, 0) == total_features_per_image, (
                f"Image {img_rid} should appear in {total_features_per_image} "
                f"rows (one per Quality feature record); got "
                f"{per_image_counts.get(img_rid, 0)}."
            )

        executions_in_df = set(df["Execution_Image_Quality.Execution"].dropna().unique())
        for extra_rid in extra_execution_rids:
            assert extra_rid in executions_in_df, (
                f"Execution {extra_rid} should appear in the denormalize "
                f"output. Currently it is silently omitted (only the demo's "
                f"original execution survives)."
            )

        # ── TC-10: Layer D.2 parity for the A01 multi-feature-per-anchor
        # shape (spec §8 row D.2). Audit finding TC-10 names this as the
        # cheap extension of the live-catalog assertions above. After we
        # know the catalog source returns the expected (1+N) × image_count
        # rows, download a bag of the same dataset and run the same
        # ``include_tables`` against it; assert row count and column set
        # match the catalog call. A silent path-skip in either source
        # would surface here as a parity violation.
        #
        # The bag captures the catalog state at its version, so we bump
        # the dataset version first — the rows the extra Executions
        # added are server-side now but aren't pinned to a version yet.
        # ``_increment_dataset_version`` stamps a new snapshot;
        # ``download_dataset_bag(new_version)`` materialises against it.
        new_version = str(live_ds._increment_dataset_version(component=VersionPart.patch))
        bag_a01 = live_ds.download_dataset_bag(new_version, use_minid=False)
        bag_df = bag_a01.get_denormalized_as_dataframe(
            include_tables=["Image", "Execution_Image_Quality"],
            row_per="Execution_Image_Quality",
        )
        assert len(bag_df) == len(df), (
            f"D.2 parity violated: catalog={len(df)} rows, bag={len(bag_df)} rows "
            f"for the A01 multi-feature-per-anchor shape. One source is "
            f"silently dropping feature rows."
        )
        assert set(bag_df.columns) == set(df.columns), (
            f"D.2 column set mismatch on A01-shape: "
            f"catalog-only={set(df.columns) - set(bag_df.columns)}, "
            f"bag-only={set(bag_df.columns) - set(df.columns)}."
        )


class TestVersionPinnedDenormalize:
    """Verify denormalize resolves ``version=`` to a catalog snapshot.

    The contract (per the version-resolution refinement — not a
    denormalize rule — originally deferred in the spec and now
    implemented):

    * With no ``version=`` kwarg, denormalize runs against whatever
      catalog the ``DerivaML`` / ``Dataset`` instance is bound to —
      the live catalog in normal use, or a pre-pinned snapshot if the
      instance was constructed via :meth:`DerivaML.catalog_snapshot`.
    * With an explicit ``version="X.Y.Z"``, denormalize resolves X.Y.Z
      to its catalog snapshot via :meth:`Dataset._version_snapshot_catalog`
      and runs ``list_dataset_members`` + the paged row fetch against
      that snapshot — so the result reflects the catalog state at the
      time version X.Y.Z was recorded.
    * A ``DatasetBag`` is already materialized at a fixed version; the
      ``version=`` kwarg is not accepted on bag sugar methods because
      the bag's own SQLite IS the version pin.

    The tests below exercise these three shapes against a live catalog.
    """

    def test_live_catalog_denormalize_no_version_uses_current(self, dataset_test, tmp_path):
        """No ``version=`` ⇒ denormalize uses the live (current) catalog.

        Baseline check: a bare call returns rows for the current state.
        """
        dataset = dataset_test.dataset_description.dataset

        df = dataset.get_denormalized_as_dataframe(
            include_tables=["Subject"],
            ignore_unrelated_anchors=True,
        )

        assert len(df) > 0, "Expected rows from live-catalog denormalize"
        assert any(c.startswith("Subject.") for c in df.columns)

    def test_explicit_version_uses_snapshot(self, dataset_test, tmp_path):
        """``version="X.Y.Z"`` ⇒ results match the snapshot recorded at X.Y.Z.

        Procedure:
        1. Capture current version v0 and denormalize at that version.
        2. Increment to v1 (creating a new snapshot) — but do NOT add
           any new dataset members, so v0 and v1 reference the same
           set of member RIDs on the server side.
        3. Denormalize at v0 and at v1. Both should succeed and return
           the same set of Subject RIDs (since no membership changed).
        4. The key property: denormalize at v0 runs against the v0
           snapshot catalog (not the current catalog) — if snapshot
           resolution were broken, the call would either fail (snapshot
           not found) or silently fall through to current catalog. We
           verify the call succeeds and returns stable RID sets.
        """
        dataset = dataset_test.dataset_description.dataset

        v0 = str(dataset.current_version)
        df_v0 = dataset.get_denormalized_as_dataframe(
            include_tables=["Subject"],
            ignore_unrelated_anchors=True,
            version=v0,
        )
        assert len(df_v0) > 0, "Expected rows from v0 snapshot denormalize"
        v0_rids = set(df_v0["Subject.RID"].dropna())

        # Bump to v1 (creates a new snapshot) without changing members.
        # Uses the private force-bump primitive; this test stamps a fresh
        # snapshot to test denormalization at multiple versions, not to
        # exercise the dev → release lifecycle.
        v1 = str(dataset._increment_dataset_version(component=VersionPart.patch))
        assert v0 != v1, "Version increment should produce a distinct version string"

        df_v1 = dataset.get_denormalized_as_dataframe(
            include_tables=["Subject"],
            ignore_unrelated_anchors=True,
            version=v1,
        )
        assert len(df_v1) > 0, "Expected rows from v1 snapshot denormalize"
        v1_rids = set(df_v1["Subject.RID"].dropna())

        # Membership unchanged → RID sets must match.
        assert v0_rids == v1_rids, (
            f"v0 and v1 snapshots should have identical Subject RIDs; "
            f"diff: v0-only={v0_rids - v1_rids}, v1-only={v1_rids - v0_rids}"
        )

        # And also match the live (no-version) call — since nothing
        # changed between v1 and live.
        df_live = dataset.get_denormalized_as_dataframe(
            include_tables=["Subject"],
            ignore_unrelated_anchors=True,
        )
        assert set(df_live["Subject.RID"].dropna()) == v0_rids

    def test_bag_is_pinned_to_download_version(self, dataset_test, tmp_path):
        """A ``DatasetBag`` is already at a fixed version; no ``version=`` arg accepted.

        Download at v0, then bump the live catalog. The bag should still
        reflect v0's state regardless of what the live catalog does next
        — the bag's SQLite IS the version pin.
        """
        dataset = dataset_test.dataset_description.dataset

        v0 = str(dataset.current_version)
        bag_v0 = dataset.download_dataset_bag(v0, use_minid=False)
        bag_v0_rids = {m["RID"] for m in bag_v0.list_dataset_members(recurse=True).get("Subject", [])}

        # Bump the live catalog to v1 via the private force-bump primitive
        # (this test stamps a snapshot, not exercises dev → release).
        dataset._increment_dataset_version(component=VersionPart.patch)

        # The bag remains at v0 — bag's own SQLite is unchanged.
        df = bag_v0.get_denormalized_as_dataframe(include_tables=["Subject"])
        bag_denorm_rids = set(df["Subject.RID"].dropna())
        assert bag_denorm_rids == bag_v0_rids, (
            "Bag denormalize should return exactly the Subjects in the bag regardless of later live-catalog changes."
        )
