"""Live-catalog tests for ``split_dataset``.

The server-free tests (size resolution, random/stratified selection, the
denormalization plumbing) are in ``tests/unit/dataset/test_split.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from deriva_ml import DerivaML, MLVocab
from deriva_ml.dataset.split import SplitResult, split_dataset
from deriva_ml.execution import ExecutionConfiguration

# =============================================================================
# Integration Tests: split_dataset
# =============================================================================


class TestSplitDataset:
    """Integration tests for split_dataset with a live catalog."""

    @staticmethod
    def _setup_splittable_dataset(ml: DerivaML) -> str:
        """Create a dataset with enough members to split.

        Creates a table 'SplitTestItem' with 12 records and a dataset
        containing all of them. Also registers a ``Dataset_Split``
        workflow-type vocabulary term so each test can open its own
        splitting execution without re-adding the term.

        Returns:
            RID of the created dataset.
        """
        from deriva_ml import BuiltinTypes, ColumnDefinition, TableDefinition

        # Create a table for split testing
        ml.model.create_table(
            TableDefinition(
                name="SplitTestItem",
                columns=[
                    ColumnDefinition(name="Name", type=BuiltinTypes.text),
                    ColumnDefinition(name="Category", type=BuiltinTypes.text),
                ],
            )
        )
        ml.add_dataset_element_type("SplitTestItem")

        # Insert records with categories for stratification testing
        table_path = ml.catalog.getPathBuilder().schemas[ml.default_schema].tables["SplitTestItem"]
        records = [{"Name": f"Item{i}", "Category": "A" if i < 6 else "B"} for i in range(12)]
        table_path.insert(records)
        item_rids = [r["RID"] for r in table_path.entities().fetch()]

        # Create workflow and dataset
        ml.add_term(MLVocab.workflow_type, "Setup", description="Setup workflow")
        ml.add_term(MLVocab.workflow_type, "Dataset_Split", description="Dataset split workflow")
        ml.add_term("Dataset_Type", "Source", description="Source dataset")
        workflow = ml.create_workflow(
            name="Setup Workflow",
            workflow_type="Setup",
            description="Creating test data",
        )
        execution = ml.create_execution(ExecutionConfiguration(description="Setup", workflow=workflow))
        dataset = execution.create_dataset(
            dataset_types=["Source"],
            description="Test dataset for splitting",
        )
        dataset.add_dataset_members({"SplitTestItem": item_rids})

        return dataset.dataset_rid

    @staticmethod
    def _split_in_execution(ml: DerivaML, source_rid: str, **kwargs) -> SplitResult:
        """Open a split execution, run ``split_dataset``, and commit.

        Tests use this to keep each call site to one line -- the
        per-test workflow and execution are boilerplate that doesn't
        vary across cases. Real callers (CLI, model-template scripts,
        the MCP wrapper) open the execution themselves.
        """
        workflow = ml.create_workflow(
            name="Test Split Workflow",
            workflow_type="Dataset_Split",
            description="Splitting workflow for tests",
        )
        with ml.create_execution(ExecutionConfiguration(workflow=workflow, description="Test split")) as exe:
            result = split_dataset(ml, source_rid, exe, **kwargs)
        exe.commit_output_assets(clean_folder=True)
        return result

    def test_basic_random_split(self, empty_ml):
        """Test basic 80/20 random split."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(
            ml,
            source_rid,
            test_size=0.25,
            seed=42,
        )

        assert isinstance(result, SplitResult)
        assert result.source == source_rid
        assert result.training.count == 9
        assert result.testing.count == 3
        assert result.validation is None

        # Verify the datasets were actually created
        split_ds = ml.lookup_dataset(result.split.rid)
        assert split_ds is not None
        training_ds = ml.lookup_dataset(result.training.rid)
        assert training_ds is not None
        testing_ds = ml.lookup_dataset(result.testing.rid)
        assert testing_ds is not None

    def test_split_creates_hierarchy(self, empty_ml):
        """Test that split creates correct parent-child hierarchy."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(ml, source_rid, test_size=3, seed=42)

        # Verify parent-child relationships
        split_ds = ml.lookup_dataset(result.split.rid)
        children = split_ds.list_dataset_children()
        child_rids = {c.dataset_rid for c in children}
        assert result.training.rid in child_rids
        assert result.testing.rid in child_rids

    def test_split_member_counts(self, empty_ml):
        """Test that train and test datasets have correct member counts."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(
            ml,
            source_rid,
            test_size=4,
            train_size=8,
            seed=42,
        )

        # Check training dataset members
        training_ds = ml.lookup_dataset(result.training.rid)
        train_members = training_ds.list_dataset_members()
        assert len(train_members.get("SplitTestItem", [])) == 8

        # Check testing dataset members
        testing_ds = ml.lookup_dataset(result.testing.rid)
        test_members = testing_ds.list_dataset_members()
        assert len(test_members.get("SplitTestItem", [])) == 4

    def test_split_no_overlap(self, empty_ml):
        """Test that training and testing sets have no overlapping members."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(ml, source_rid, test_size=4, seed=42)

        training_ds = ml.lookup_dataset(result.training.rid)
        testing_ds = ml.lookup_dataset(result.testing.rid)

        train_rids = {r["RID"] for r in training_ds.list_dataset_members().get("SplitTestItem", [])}
        test_rids = {r["RID"] for r in testing_ds.list_dataset_members().get("SplitTestItem", [])}

        assert len(train_rids & test_rids) == 0

    def test_split_deterministic(self, empty_ml):
        """Test that same seed produces same member assignments."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result1 = self._split_in_execution(ml, source_rid, test_size=4, seed=42)
        training_ds1 = ml.lookup_dataset(result1.training.rid)
        train_rids1 = {r["RID"] for r in training_ds1.list_dataset_members().get("SplitTestItem", [])}

        # Create another split with same parameters on same source
        result2 = self._split_in_execution(ml, source_rid, test_size=4, seed=42)
        training_ds2 = ml.lookup_dataset(result2.training.rid)
        train_rids2 = {r["RID"] for r in training_ds2.list_dataset_members().get("SplitTestItem", [])}

        assert train_rids1 == train_rids2

    def test_split_dataset_types(self, empty_ml):
        """Test that dataset types are applied correctly."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(
            ml,
            source_rid,
            test_size=4,
            seed=42,
            training_types=["Labeled"],
            testing_types=["Labeled"],
        )

        split_ds = ml.lookup_dataset(result.split.rid)
        training_ds = ml.lookup_dataset(result.training.rid)
        testing_ds = ml.lookup_dataset(result.testing.rid)

        assert "Split" in split_ds.dataset_types
        assert "Training" in training_ds.dataset_types
        assert "Testing" in testing_ds.dataset_types
        assert "Labeled" in training_ds.dataset_types
        assert "Labeled" in testing_ds.dataset_types

    def test_split_records_source_as_execution_input(self, empty_ml):
        """The source dataset is recorded as an INPUT of the split execution.

        Regression for the e2e finding where a split's source dataset
        was not discoverable from the catalog: ``split_dataset`` creates
        a self-contained Split hierarchy (Split -> Training/Testing) but
        the *source* it was derived from was recorded only in description
        prose and the returned ``SplitResult.source`` field, never as a
        walkable catalog edge. After the fix, the source is linked to the
        splitting execution as a consume edge so
        ``Execution.list_input_datasets()`` (and lineage walks) can reach
        it. The split's own children are OUTPUTS, not inputs, and must
        not appear.
        """
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        workflow = ml.create_workflow(
            name="Input-Provenance Split Workflow",
            workflow_type="Dataset_Split",
            description="Splitting workflow for the source-input test",
        )
        with ml.create_execution(
            ExecutionConfiguration(workflow=workflow, description="Split with input provenance")
        ) as exe:
            result = split_dataset(ml, source_rid, exe, test_size=4, seed=42)
            input_rids = {ds.dataset_rid for ds in exe.list_input_datasets()}
        exe.commit_output_assets(clean_folder=True)

        # The source is recorded as a consumed input...
        assert source_rid in input_rids, (
            f"source {source_rid} should be an input of the split execution; got inputs {input_rids}"
        )
        # ...and the split's outputs are NOT inputs (they were authored by
        # this execution, so the input/output inference must exclude them).
        assert result.split.rid not in input_rids
        assert result.training.rid not in input_rids
        assert result.testing.rid not in input_rids

    def test_split_dry_run_records_no_input_edge(self, empty_ml):
        """A dry-run split must not write the source-input edge.

        ``split_dataset(dry_run=True)`` returns a plan without mutating
        the catalog, so recording the source as an execution input would
        be a side effect that violates the dry-run contract.
        """
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        workflow = ml.create_workflow(
            name="Dry-Run Split Workflow",
            workflow_type="Dataset_Split",
            description="Dry-run splitting workflow for the input-edge test",
        )
        with ml.create_execution(ExecutionConfiguration(workflow=workflow, description="Dry-run split")) as exe:
            split_dataset(ml, source_rid, exe, test_size=4, seed=42, dry_run=True)
            input_rids = {ds.dataset_rid for ds in exe.list_input_datasets()}

        assert source_rid not in input_rids, "dry_run split must not record the source as an execution input"

    def test_dry_run(self, empty_ml):
        """Test dry run mode returns plan without modifying catalog."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        initial_datasets = list(ml.find_datasets())
        initial_count = len(initial_datasets)

        result = self._split_in_execution(
            ml,
            source_rid,
            test_size=4,
            seed=42,
            dry_run=True,
        )

        assert isinstance(result, SplitResult)
        assert result.dry_run is True
        assert result.split.rid == "(dry run)"
        assert result.training.rid == "(dry run)"
        assert result.testing.rid == "(dry run)"
        assert result.source == source_rid
        assert result.training.count == 8
        assert result.testing.count == 4

        # Verify no new datasets were created
        current_datasets = list(ml.find_datasets())
        assert len(current_datasets) == initial_count

    def test_custom_selection_function(self, empty_ml):
        """Test split with a custom selection function."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        def first_n_selector(
            df: pd.DataFrame,
            partition_sizes: dict[str, int],
            seed: int,
        ) -> dict[str, np.ndarray]:
            """Deterministic selector: allocate indices in order."""
            indices = np.arange(len(df))
            result = {}
            offset = 0
            for name, size in partition_sizes.items():
                result[name] = indices[offset : offset + size]
                offset += size
            return result

        result = self._split_in_execution(
            ml,
            source_rid,
            test_size=4,
            seed=42,
            selection_fn=first_n_selector,
            include_tables=["SplitTestItem"],
        )

        assert result.training.count == 8
        assert result.testing.count == 4

    def test_provenance_tracking(self, empty_ml):
        """Test that split creates proper execution provenance."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(ml, source_rid, test_size=4, seed=42)

        # The split dataset should have execution history
        split_ds = ml.lookup_dataset(result.split.rid)
        history = split_ds.dataset_history()
        assert len(history) > 0

    def test_versions_returned(self, empty_ml):
        """Test that result includes valid PEP 440 version strings.

        split_dataset creates sub-datasets and adds members to them,
        which per ADR-0003 lands them on a dev row. The version is
        therefore PEP 440 dev form: ``MAJOR.MINOR.PATCH.postN.devN``
        rather than a bare MAJOR.MINOR.PATCH. Any valid release-
        segment + optional dev-segment shape is acceptable.
        """
        from deriva_ml.dataset.aux_classes import DatasetVersion

        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(ml, source_rid, test_size=4, seed=42)

        # Versions should be valid PEP 440 strings — round-trip through
        # DatasetVersion.parse and have at least major.minor.patch in
        # the release segment.
        for info in [result.split, result.training, result.testing]:
            parsed = DatasetVersion.parse(str(info.version))
            assert parsed.release  # tuple (major, minor, patch?) is non-empty
            # Bare dev rows still anchor at a 3-segment release.
            release_parts = parsed.release
            assert len(release_parts) >= 2  # at least major.minor

    def test_no_shuffle(self, empty_ml):
        """Test splitting without shuffle preserves order."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(
            ml,
            source_rid,
            test_size=4,
            shuffle=False,
            seed=42,
        )

        assert result.training.count == 8
        assert result.testing.count == 4

    # =========================================================================
    # Three-way split integration tests
    # =========================================================================

    def test_three_way_split(self, empty_ml):
        """Test three-way train/val/test split."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(
            ml,
            source_rid,
            test_size=2,
            val_size=2,
            seed=42,
        )

        assert isinstance(result, SplitResult)
        assert result.training.count == 8
        assert result.validation is not None
        assert result.validation.count == 2
        assert result.testing.count == 2

        # Verify all three datasets were created
        assert ml.lookup_dataset(result.training.rid) is not None
        assert ml.lookup_dataset(result.validation.rid) is not None
        assert ml.lookup_dataset(result.testing.rid) is not None

    def test_three_way_hierarchy(self, empty_ml):
        """Test that three-way split creates correct parent-child hierarchy."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(
            ml,
            source_rid,
            test_size=2,
            val_size=2,
            seed=42,
        )

        split_ds = ml.lookup_dataset(result.split.rid)
        children = split_ds.list_dataset_children()
        child_rids = {c.dataset_rid for c in children}
        assert result.training.rid in child_rids
        assert result.validation.rid in child_rids
        assert result.testing.rid in child_rids
        assert len(child_rids) == 3

    def test_three_way_no_overlap(self, empty_ml):
        """Test that all three partitions have no overlapping members."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(
            ml,
            source_rid,
            test_size=2,
            val_size=2,
            seed=42,
        )

        train_rids = {
            r["RID"] for r in ml.lookup_dataset(result.training.rid).list_dataset_members().get("SplitTestItem", [])
        }
        val_rids = {
            r["RID"] for r in ml.lookup_dataset(result.validation.rid).list_dataset_members().get("SplitTestItem", [])
        }
        test_rids = {
            r["RID"] for r in ml.lookup_dataset(result.testing.rid).list_dataset_members().get("SplitTestItem", [])
        }

        assert len(train_rids & val_rids) == 0
        assert len(train_rids & test_rids) == 0
        assert len(val_rids & test_rids) == 0

    def test_three_way_types(self, empty_ml):
        """Test that three-way split applies correct dataset types."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(
            ml,
            source_rid,
            test_size=2,
            val_size=2,
            seed=42,
            training_types=["Labeled"],
            validation_types=["Labeled"],
            testing_types=["Labeled"],
        )

        training_ds = ml.lookup_dataset(result.training.rid)
        validation_ds = ml.lookup_dataset(result.validation.rid)
        testing_ds = ml.lookup_dataset(result.testing.rid)

        assert "Training" in training_ds.dataset_types
        assert "Labeled" in training_ds.dataset_types
        assert "Validation" in validation_ds.dataset_types
        assert "Labeled" in validation_ds.dataset_types
        assert "Testing" in testing_ds.dataset_types
        assert "Labeled" in testing_ds.dataset_types

    def test_three_way_dry_run(self, empty_ml):
        """Test three-way dry run includes validation info."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(
            ml,
            source_rid,
            test_size=2,
            val_size=2,
            seed=42,
            dry_run=True,
        )

        assert result.dry_run is True
        assert result.validation is not None
        assert result.validation.count == 2
        assert result.validation.rid == "(dry run)"

    def test_strategy_field_random(self, empty_ml):
        """Test that result.strategy is 'random' for default splits."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(ml, source_rid, test_size=4, seed=42)
        assert result.strategy == "random"

    def test_strategy_field_dry_run(self, empty_ml):
        """Test that dry run also reports strategy."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(ml, source_rid, test_size=4, seed=42, dry_run=True)
        assert result.strategy == "random"
        assert result.element_table == "SplitTestItem"
        assert result.seed == 42

    def test_explicit_element_table(self, empty_ml):
        """Test split with explicitly specified element_table."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(
            ml,
            source_rid,
            test_size=4,
            seed=42,
            element_table="SplitTestItem",
        )

        assert result.element_table == "SplitTestItem"
        assert result.training.count == 8
        assert result.testing.count == 4

    def test_split_description_passthrough(self, empty_ml):
        """Test that custom split_description is used."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        custom_desc = "My custom split for experiment X"
        result = self._split_in_execution(
            ml,
            source_rid,
            test_size=4,
            seed=42,
            split_description=custom_desc,
        )

        split_ds = ml.lookup_dataset(result.split.rid)
        assert split_ds.description == custom_desc

    def test_result_model_completeness(self, empty_ml):
        """Test that SplitResult has all expected fields populated."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(ml, source_rid, test_size=4, seed=42)

        # All fields should be populated
        assert result.source == source_rid
        assert result.split.rid
        assert result.split.version
        assert result.split.count == 0  # parent has no direct element members
        assert result.training.rid
        assert result.training.version
        assert result.training.count == 8
        assert result.testing.rid
        assert result.testing.version
        assert result.testing.count == 4
        assert result.validation is None
        assert result.strategy == "random"
        assert result.element_table == "SplitTestItem"
        assert result.seed == 42
        assert result.dry_run is False

    def test_wrong_element_table_raises(self, empty_ml):
        """Test that specifying a non-existent element table raises ValueError."""
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        with pytest.raises(ValueError, match="no members"):
            self._split_in_execution(
                ml,
                source_rid,
                test_size=4,
                element_table="NonExistentTable",
            )

    # ------------------------------------------------------------------
    # Regression tests for finding 05 — denormalize cache re-entry
    # ------------------------------------------------------------------
    #
    # Finding 05 (deriva-ml-model-template/findings/setup/05): the local
    # SQLite cache populated by the first live-catalog denormalize call
    # is not consulted by the second call's PagedFetcher, so the second
    # call's INSERT into Dataset crashes with UNIQUE constraint failed.
    # Manifests in two ways:
    #
    #   (a) Two split_dataset calls against the same source in one
    #       process — second call's denormalize crashes.
    #   (b) Any split_dataset call in a session where the local DB
    #       already has the source Dataset row from a prior session.
    #
    # Both shapes broke the model-template Phase 0 bootstrap (only
    # 10 of 13 expected datasets created). Both are covered here.

    def test_two_splits_same_source_in_one_process(self, empty_ml):
        """Two split_dataset calls against the same source must both succeed.

        Phase 0 of the multi-persona test calls split_dataset twice
        against the Training dataset (once for the full labeled split,
        once for the small labeled split). Before the finding-05 fix,
        the second call crashed inside the denormalizer with
        ``UNIQUE constraint failed: Dataset.RID`` because the local
        SQLite already held the source's Dataset row from the first
        call's _populate_from_catalog.
        """
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result_a = self._split_in_execution(ml, source_rid, test_size=3, seed=42)
        assert isinstance(result_a, SplitResult)

        # Second split from the same source — must not crash.
        result_b = self._split_in_execution(ml, source_rid, test_size=4, seed=99)
        assert isinstance(result_b, SplitResult)
        assert result_b.split.rid != result_a.split.rid

    def test_split_after_prior_denormalize_of_source(self, empty_ml, tmp_path):
        """A standalone get_denormalized_as_dataframe on the source must
        not poison a subsequent split_dataset against the same source.

        This exercises the cross-call path without involving two splits
        — exactly the shape an Analyst persona would hit when they
        inspect the source dataset before kicking off a curated split.
        """
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        # First: inspect the source as the Analyst would.
        src = ml.lookup_dataset(source_rid)
        df = src.get_denormalized_as_dataframe(include_tables=["SplitTestItem"])
        assert len(df) == 12

        # Then: a Curator-style split. Must not crash.
        result = self._split_in_execution(ml, source_rid, test_size=3, seed=42)
        assert isinstance(result, SplitResult)
        assert result.training.count == 9
        assert result.testing.count == 3

    def test_two_denormalize_calls_on_same_dataset(self, empty_ml):
        """Two get_denormalized_as_dataframe calls on the same live
        Dataset must both succeed.

        Minimal form of finding 05 — does not involve split_dataset.
        """
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)
        src = ml.lookup_dataset(source_rid)

        df_a = src.get_denormalized_as_dataframe(include_tables=["SplitTestItem"])
        df_b = src.get_denormalized_as_dataframe(include_tables=["SplitTestItem"])

        assert len(df_a) == len(df_b) == 12
        assert list(df_a.columns) == list(df_b.columns)

    # ------------------------------------------------------------------
    # Mandatory pins from spec 2026-06-01 §6
    # ------------------------------------------------------------------
    #
    # Each test here closes one of the coverage gaps that grilling
    # surfaced for the Split_Partition + role-types-don't-propagate
    # design. CONTEXT.md ``Datasets — types and partitions`` is the
    # canonical glossary for the vocabulary.

    def test_source_does_not_list_split_as_child(self, empty_ml):
        """Gap A: ``split_dataset`` does not nest the Split under its source.

        The Split is a standalone, self-contained hierarchy — the
        source is recorded as an *execution input*, not as a
        ``Dataset_Dataset`` parent of the Split. So the source's
        ``list_dataset_children()`` must not list the Split (or its
        partition children).
        """
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(ml, source_rid, test_size=4, seed=42)

        source_ds = ml.lookup_dataset(source_rid)
        children = source_ds.list_dataset_children()
        child_rids = {c.dataset_rid for c in children}

        assert result.split.rid not in child_rids, (
            "Split must not be a Dataset_Dataset child of its source — "
            "the derivation lives in execution provenance, not the "
            "dataset hierarchy"
        )
        assert result.training.rid not in child_rids
        assert result.testing.rid not in child_rids

    def test_split_children_carry_split_partition_tag(self, empty_ml):
        """Gap B: every child of split_dataset carries the Split_Partition tag.

        The Split_Partition origin-axis tag is the 1-hop discriminator
        between a partition-role ``Training`` dataset and a corpus-role
        ``Training`` dataset (see CONTEXT.md). The parent Split itself
        is NOT tagged Split_Partition — it is the container.
        """
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        result = self._split_in_execution(
            ml,
            source_rid,
            test_size=2,
            val_size=2,
            seed=42,
        )

        training_ds = ml.lookup_dataset(result.training.rid)
        validation_ds = ml.lookup_dataset(result.validation.rid)
        testing_ds = ml.lookup_dataset(result.testing.rid)
        split_ds = ml.lookup_dataset(result.split.rid)

        assert "Split_Partition" in training_ds.dataset_types
        assert "Split_Partition" in validation_ds.dataset_types
        assert "Split_Partition" in testing_ds.dataset_types

        # Parent Split is the container, not a partition.
        assert "Split_Partition" not in split_ds.dataset_types
        assert "Split" in split_ds.dataset_types

    def test_role_types_dont_inherit_from_source(self, empty_ml):
        """Gap C: role-axis types on partitions reflect partition role, not source role.

        A source tagged ``Testing`` (because it is a testing corpus)
        produces a Training partition tagged ``Training`` (because that
        partition is the training half of the split). The role tag
        describes the dataset's role in its *immediate context*, never
        the source's role. See CONTEXT.md "Role-axis Dataset_Type".
        """
        from deriva_ml import MLVocab

        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        # Tag the source as a testing corpus to set up the
        # "role-inheritance would be wrong" condition.
        ml.add_term(MLVocab.dataset_type, "Testing", description="Test role tag")
        source_ds = ml.lookup_dataset(source_rid)
        source_ds.add_dataset_type("Testing")
        assert "Testing" in ml.lookup_dataset(source_rid).dataset_types

        result = self._split_in_execution(ml, source_rid, test_size=4, seed=42)

        training_ds = ml.lookup_dataset(result.training.rid)
        testing_ds = ml.lookup_dataset(result.testing.rid)

        # The training partition carries Training (its role in the split),
        # not Testing (inherited from the source).
        assert "Training" in training_ds.dataset_types
        # The training partition is NOT tagged Testing just because the
        # source was tagged Testing. This is the load-bearing assertion
        # for the non-inheritance rule — without it, gap C is silent.
        assert "Testing" not in training_ds.dataset_types, (
            f"Role-axis types must not propagate from source to children. "
            f"Source was tagged Testing; the Training partition should NOT "
            f"inherit it. Got training_types={training_ds.dataset_types}"
        )
        # The testing partition carries Testing because of its role in
        # the split, not because the source did. (We can't directly test
        # the negative here — both would produce the same observable
        # output for this side of the split. The Training-partition
        # assertion above is the discriminator.)
        assert "Testing" in testing_ds.dataset_types

    def test_split_dataset_default_selector_is_random(self, empty_ml):
        """Gap D: the no-stratify, no-selection_fn default produces a random split.

        Pins the §3.5 dispatch refactor: ``random_split`` is now the
        load-bearing default selector. We assert observable behavior
        (deterministic-by-seed, full coverage of source members, no
        within-partition duplicates, two different seeds give different
        partitions) rather than introspecting the dispatch internals —
        the contract is "the default selector is random," not "the
        function literal called is ``random_split``."
        """
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        # Same-seed determinism.
        result1 = self._split_in_execution(ml, source_rid, test_size=4, seed=42)
        train1 = {
            r["RID"] for r in ml.lookup_dataset(result1.training.rid).list_dataset_members().get("SplitTestItem", [])
        }
        test1 = {
            r["RID"] for r in ml.lookup_dataset(result1.testing.rid).list_dataset_members().get("SplitTestItem", [])
        }

        result2 = self._split_in_execution(ml, source_rid, test_size=4, seed=42)
        train2 = {
            r["RID"] for r in ml.lookup_dataset(result2.training.rid).list_dataset_members().get("SplitTestItem", [])
        }
        test2 = {
            r["RID"] for r in ml.lookup_dataset(result2.testing.rid).list_dataset_members().get("SplitTestItem", [])
        }

        assert train1 == train2, "Same seed must produce the same training partition"
        assert test1 == test2

        # Different seed → different partition (probabilistically; with
        # 12 elements split 8/4 the collision rate is 1/C(12,4)=1/495).
        result3 = self._split_in_execution(ml, source_rid, test_size=4, seed=99)
        train3 = {
            r["RID"] for r in ml.lookup_dataset(result3.training.rid).list_dataset_members().get("SplitTestItem", [])
        }

        assert train1 != train3, (
            "Different seeds should produce different random partitions (only colliding with probability 1/495 here)"
        )

        # Full coverage + no leakage on result1.
        assert train1.isdisjoint(test1)
        assert len(train1) + len(test1) == 12
        # The strategy field reports random for the default selector.
        assert result1.strategy == "random"

    def test_split_does_not_mutate_source_dataset_types(self, empty_ml):
        """Gap G: split_dataset never adds tags to the source dataset.

        Defensive — ``split_dataset`` reads the source and creates new
        Split / Training / Testing datasets. The source is recorded as
        an *input* of the execution; its ``dataset_types`` are never
        modified. The Split_Partition tag goes on the *children*, not
        the source.
        """
        ml = empty_ml
        source_rid = self._setup_splittable_dataset(ml)

        before = set(ml.lookup_dataset(source_rid).dataset_types)

        self._split_in_execution(
            ml,
            source_rid,
            test_size=4,
            seed=42,
            training_types=["Labeled"],
            testing_types=["Labeled"],
        )

        after = set(ml.lookup_dataset(source_rid).dataset_types)
        assert before == after, (
            f"split_dataset must not mutate the source's dataset_types; before={before}, after={after}"
        )
        # In particular, neither the new origin-axis Split_Partition tag
        # nor caller-supplied content-axis types should leak onto the source.
        assert "Split_Partition" not in after
        assert "Training" not in after - before
        assert "Testing" not in after - before


# =============================================================================
