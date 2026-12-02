"""Tests for dataset creation, structure, membership and deletion.

Readers share one ``demo_catalog_ro``; every test that writes gets its own
``empty_ml`` (or ``demo_catalog``).
"""

import pytest

from deriva_ml import (
    BuiltinTypes,
    ColumnDefinition,
    MLVocab,
    TableDefinition,
)
from deriva_ml.core.exceptions import DerivaMLException
from deriva_ml.dataset.aux_classes import VersionPart
from deriva_ml.dataset.bag_builder import DatasetBagBuilder
from deriva_ml.demo_catalog import DatasetDescription
from deriva_ml.execution.execution import ExecutionConfiguration
from tests.helpers.datasets import collect_rids, list_datasets


class TestDataset:
    def test_dataset_elements(self, empty_ml):
        ml_instance = empty_ml
        _test_table = ml_instance.model.create_table(
            TableDefinition(
                name="TestTable",
                columns=[ColumnDefinition(name="Col1", type=BuiltinTypes.text)],
            )
        )
        ml_instance.add_dataset_element_type("TestTable")
        assert "TestTable" in [t.name for t in ml_instance.list_dataset_element_types()]
        # Check for repeat addition.
        ml_instance.add_dataset_element_type("TestTable")

    def test_create_untyped_dataset(self, empty_ml):
        """``dataset_types=None`` and ``[]`` both create a dataset with no types."""
        empty_ml.add_term(MLVocab.workflow_type, "Manual Workflow", description="A manual workflow")
        workflow = empty_ml.create_workflow(name="Untyped datasets", workflow_type="Manual Workflow")
        execution = empty_ml.create_execution(ExecutionConfiguration(description="Untyped", workflow=workflow))

        for dataset_types in (None, []):
            dataset = execution.create_dataset(dataset_types=dataset_types, description=f"untyped {dataset_types!r}")
            assert dataset.dataset_types == []
            assert empty_ml.lookup_dataset(dataset.dataset_rid).description == f"untyped {dataset_types!r}"

    def test_dataset_creation(self, empty_ml):
        """Test dataset creation and modification."""
        ml_instance = empty_ml

        # Find existing datasets for reference
        existing = list(ml_instance.find_datasets())
        initial_count = len(existing)
        ml_instance.add_term(MLVocab.dataset_type, "Testing", description="A test dataset")
        ml_instance.add_term(MLVocab.workflow_type, "Manual Workflow", description="A manual workflow")

        # Create a workflow and execution for dataset creation
        workflow = ml_instance.create_workflow(
            name="Test Workflow",
            workflow_type="Manual Workflow",
            description="Workflow for testing dataset creation",
        )
        execution = ml_instance.create_execution(
            ExecutionConfiguration(description="Test Execution", workflow=workflow)
        )

        # Create a new dataset via execution
        dataset = execution.create_dataset(description="Dataset for testing", dataset_types=["Testing"])
        assert dataset is not None

        # Verify dataset was created
        updated = list(ml_instance.find_datasets())
        assert len(updated) == initial_count + 1

        # Find the new dataset
        new_dataset = next(ds for ds in updated if ds.dataset_rid == dataset.dataset_rid)
        assert new_dataset.description == "Dataset for testing"
        assert new_dataset.dataset_types == ["Testing"]

    def test_dataset_description_setter_writes_to_catalog(self, empty_ml):
        """``dataset.description = "new"`` writes through to the catalog row.

        Pins the issue #70 contract: Asset and Dataset now have
        write-through description setters mirroring the
        Workflow + ExecutionRecord pattern. Pre-fix this would
        only update the in-memory attribute; the catalog row
        was unchanged.
        """
        ml_instance = empty_ml
        ml_instance.add_term(MLVocab.dataset_type, "Testing", description="A test dataset", exists_ok=True)
        ml_instance.add_term(MLVocab.workflow_type, "Manual Workflow", description="A manual workflow", exists_ok=True)
        workflow = ml_instance.create_workflow(
            name="Description Setter Test Workflow",
            workflow_type="Manual Workflow",
            description="Workflow for testing description setter",
        )
        execution = ml_instance.create_execution(
            ExecutionConfiguration(description="Test Execution", workflow=workflow)
        )
        dataset = execution.create_dataset(description="Initial description", dataset_types=["Testing"])

        # Write-through assignment.
        new_desc = "Updated via setter — issue #70"
        dataset.description = new_desc

        # In-memory side updated.
        assert dataset.description == new_desc

        # Catalog round-trip: a fresh lookup sees the new value.
        refreshed = ml_instance.lookup_dataset(dataset.dataset_rid)
        assert refreshed.description == new_desc

    def test_nested_datasets(self, demo_catalog_ro):
        """Parent/child links in the catalog match the demo dataset tree."""
        dset_description = demo_catalog_ro.dataset_description
        reference_datasets = {ds.dataset.dataset_rid for ds in list_datasets(dset_description)}
        # Now check top level nesting
        child_rids = set(ds.dataset_rid for ds in dset_description.dataset.list_dataset_children())
        assert set(dset_description.member_rids["Dataset"]) == child_rids
        # Now look two levels down

        for member_ds in dset_description.members["Dataset"]:
            child_rids = set(ds.dataset_rid for ds in member_ds.dataset.list_dataset_children())
            assert set(member_ds.member_rids["Dataset"]) == child_rids

        # Now check recursion
        nested_datasets = reference_datasets - {dset_description.dataset.dataset_rid}
        assert nested_datasets == set(
            ds.dataset_rid for ds in dset_description.dataset.list_dataset_children(recurse=True)
        )

        def check_relationships(description: DatasetDescription):
            """Check relationships between datasets."""
            dataset_children = description.dataset.list_dataset_children()
            assert set(description.member_rids.get("Dataset", [])) == set(ds.dataset_rid for ds in dataset_children)
            for child in dataset_children:
                assert child.list_dataset_parents()[0].dataset_rid == description.dataset.dataset_rid
            for nested_dataset in description.members.get("Dataset", []):
                check_relationships(nested_dataset)

        check_relationships(dset_description)

    def test_dataset_add_delete(self, empty_ml):
        ml_instance = empty_ml
        type_rid = ml_instance.add_term("Dataset_Type", "TestSet", description="A test")
        ml_instance.add_term(MLVocab.workflow_type, "Manual Workflow", description="A manual workflow")

        # Create a workflow and execution for dataset creation
        workflow = ml_instance.create_workflow(
            name="Test Workflow",
            workflow_type="Manual Workflow",
            description="Workflow for testing",
        )
        execution = ml_instance.create_execution(
            ExecutionConfiguration(description="Test Execution", workflow=workflow)
        )

        dataset = execution.create_dataset(dataset_types=type_rid.name, description="A Dataset")
        datasets = list(ml_instance.find_datasets())
        assert dataset.dataset_rid in [d.dataset_rid for d in datasets]

        ml_instance.delete_dataset(dataset)
        assert len(ml_instance.find_datasets()) == 0
        assert len(ml_instance.find_datasets(deleted=True)) == 1

    def test_dataset_members(self, demo_catalog_ro):
        ml_instance = demo_catalog_ro.ml
        dataset_description = demo_catalog_ro.dataset_description
        catalog_datasets = ml_instance.find_datasets()
        reference_datasets = list_datasets(dataset_description)
        assert len(list(catalog_datasets)) == len(reference_datasets)

        assert DatasetBagBuilder(ml_instance=ml_instance, s3_bucket=ml_instance.s3_bucket)._dataset_nesting_depth() == 2

        for dataset in reference_datasets:
            # See if the list of RIDs in the dataset matches up with what is expected.
            for member_type, dataset_members in dataset.dataset.list_dataset_members().items():
                if member_type == "File":
                    continue
                member_rids = {e["RID"] for e in dataset_members}
                assert set(dataset.member_rids.get(member_type, set())) == set(member_rids)

        for dataset in reference_datasets:
            reference_members = collect_rids(dataset)
            member_rids = {dataset.dataset.dataset_rid}
            for member_type, dataset_members in dataset.dataset.list_dataset_members(recurse=True).items():
                if member_type == "File":
                    continue
                member_rids |= {e["RID"] for e in dataset_members}
            assert reference_members == member_rids

    def test_dataset_execution(self, empty_ml):
        ml_instance = empty_ml
        ml_instance.model.create_table(
            TableDefinition(
                name="TestTableExecution",
                columns=[ColumnDefinition(name="Col1", type=BuiltinTypes.text)],
            )
        )
        ml_instance.add_dataset_element_type("TestTableExecution")
        table_path = (
            ml_instance.catalog.getPathBuilder().schemas[ml_instance.default_schema].tables["TestTableExecution"]
        )
        table_path.insert([{"Col1": f"Thing{t + 1}"} for t in range(4)])
        test_rids = [i["RID"] for i in table_path.entities().fetch()]

        ml_instance.add_term(
            MLVocab.workflow_type,
            "Manual Workflow",
            description="Initial setup of Model File",
        )
        ml_instance.add_term("Dataset_Type", "TestSet", description="A test")

        api_workflow = ml_instance.create_workflow(
            name="Manual Workflow",
            workflow_type="Manual Workflow",
            description="A manual operation",
        )
        manual_execution = ml_instance.create_execution(
            ExecutionConfiguration(description="Sample Execution", workflow=api_workflow)
        )

        dataset = manual_execution.create_dataset(dataset_types=["TestSet"], description="A dataset")
        dataset.add_dataset_members(test_rids)
        history = dataset.dataset_history()
        assert manual_execution.execution_rid == history[0].execution_rid

    def test_delete_dataset_members_lands_on_dev(self, empty_ml):
        """Test that delete_dataset_members flips the dataset to a dev version.

        Per ADR-0003 / PR 4: every mutation lands on dev; release is the
        only path to a released version. This test verifies:

        1. Version flips to a dev label (``.post1.dev1``) anchored at
           the previous released version after a successful delete
        2. The description is recorded on the dev row
        3. The members are actually removed
        """
        ml_instance = empty_ml

        # Create test table and add data
        ml_instance.model.create_table(
            TableDefinition(
                name="TestTableDelete",
                columns=[ColumnDefinition(name="Col1", type=BuiltinTypes.text)],
            )
        )
        ml_instance.add_dataset_element_type("TestTableDelete")
        table_path = ml_instance.catalog.getPathBuilder().schemas[ml_instance.default_schema].tables["TestTableDelete"]
        table_path.insert([{"Col1": f"Item{i}"} for i in range(5)])
        test_rids = [i["RID"] for i in table_path.entities().fetch()]

        # Create workflow and dataset
        ml_instance.add_term(MLVocab.workflow_type, "Test Workflow", description="For testing")
        ml_instance.add_term("Dataset_Type", "TestSet", description="Test dataset type")

        workflow = ml_instance.create_workflow(
            name="Test Workflow",
            workflow_type="Test Workflow",
            description="Testing delete_dataset_members",
        )
        execution = ml_instance.create_execution(
            ExecutionConfiguration(description="Test Execution", workflow=workflow)
        )

        dataset = execution.create_dataset(dataset_types=["TestSet"], description="Test dataset")
        dataset.add_dataset_members({"TestTableDelete": test_rids})
        # add_dataset_members above lands on a dev row; release so the
        # subsequent delete_dataset_members exercises the "starting from
        # a released version" path. Without this, the test would
        # observe dev2 (1 from add, 1 from delete) — see ADR-0003 on
        # per-call dev increments.
        dataset.release(bump=VersionPart.minor, description="Released after seed")

        # Get initial version (now a released label).
        initial_version = dataset.current_version
        assert not initial_version.is_devrelease
        initial_members = dataset.list_dataset_members()
        assert len(initial_members.get("TestTableDelete", [])) == 5

        # Delete some members from the dataset
        rids_to_delete = test_rids[:2]
        dataset.delete_dataset_members(members=rids_to_delete, description="Removed 2 test items")

        # Per ADR-0003 / PR 4: delete_dataset_members lands on dev.
        # The dev label is anchored at the previous released version.
        new_version = dataset.current_version
        assert new_version.is_devrelease, f"Expected dev version, got {new_version}"
        assert new_version.release == initial_version.release
        assert new_version.dev == 1

        # Verify members were removed
        remaining_members = dataset.list_dataset_members()
        remaining_rids = [m["RID"] for m in remaining_members.get("TestTableDelete", [])]
        assert len(remaining_rids) == 3
        for rid in rids_to_delete:
            assert rid not in remaining_rids

    def test_delete_dataset_with_nested_children(self, empty_ml):
        """Test that delete_dataset works correctly with nested datasets.

        This test verifies:
        1. delete_dataset with recurse=True deletes all nested children
        2. The parent and all children are marked as deleted
        3. RID extraction from Dataset objects works correctly
        """
        ml_instance = empty_ml

        # Create workflow types and dataset types
        ml_instance.add_term(MLVocab.workflow_type, "Test Workflow", description="For testing")
        ml_instance.add_term("Dataset_Type", "Parent", description="Parent dataset type")
        ml_instance.add_term("Dataset_Type", "Child", description="Child dataset type")

        workflow = ml_instance.create_workflow(
            name="Test Workflow",
            workflow_type="Test Workflow",
            description="Testing nested delete",
        )
        execution = ml_instance.create_execution(
            ExecutionConfiguration(description="Test Execution", workflow=workflow)
        )

        # Create parent dataset with children
        parent = execution.create_dataset(dataset_types=["Parent"], description="Parent dataset")
        child1 = execution.create_dataset(dataset_types=["Child"], description="Child 1")
        child2 = execution.create_dataset(dataset_types=["Child"], description="Child 2")

        # Add children to parent
        parent.add_dataset_members({"Dataset": [child1.dataset_rid, child2.dataset_rid]})

        # Verify nesting
        children = parent.list_dataset_children()
        assert len(children) == 2
        child_rids = {c.dataset_rid for c in children}
        assert child1.dataset_rid in child_rids
        assert child2.dataset_rid in child_rids

        # Verify all datasets exist before delete
        all_datasets = list(ml_instance.find_datasets())
        assert len(all_datasets) == 3

        # Delete parent with recurse=True (this should delete children too)
        ml_instance.delete_dataset(parent, recurse=True)

        # Verify all are deleted
        remaining = list(ml_instance.find_datasets())
        assert len(remaining) == 0

        # Verify they show up in deleted query
        deleted = list(ml_instance.find_datasets(deleted=True))
        assert len(deleted) == 3
        deleted_rids = {d.dataset_rid for d in deleted}
        assert parent.dataset_rid in deleted_rids
        assert child1.dataset_rid in deleted_rids
        assert child2.dataset_rid in deleted_rids

    def test_delete_dataset_cascade_preserves_non_children(self, empty_ml):
        """Test that delete_dataset with recurse=True only deletes actual children.

        This verifies that datasets that are not children of the target
        are not accidentally deleted.
        """
        ml_instance = empty_ml

        # Setup
        ml_instance.add_term(MLVocab.workflow_type, "Test Workflow", description="For testing")
        ml_instance.add_term("Dataset_Type", "TestSet", description="Test type")

        workflow = ml_instance.create_workflow(
            name="Test Workflow",
            workflow_type="Test Workflow",
            description="Testing",
        )
        execution = ml_instance.create_execution(ExecutionConfiguration(description="Test", workflow=workflow))

        # Create independent datasets
        ds1 = execution.create_dataset(dataset_types=["TestSet"], description="Dataset 1")
        ds2 = execution.create_dataset(dataset_types=["TestSet"], description="Dataset 2")
        ds3 = execution.create_dataset(dataset_types=["TestSet"], description="Dataset 3")

        # Make ds2 a child of ds1 (but ds3 is independent)
        ds1.add_dataset_members({"Dataset": [ds2.dataset_rid]})

        # Delete ds1 with recurse (should delete ds1 and ds2, not ds3)
        ml_instance.delete_dataset(ds1, recurse=True)

        # Verify ds3 still exists
        remaining = list(ml_instance.find_datasets())
        assert len(remaining) == 1
        assert remaining[0].dataset_rid == ds3.dataset_rid

    def test_dataset_list_executions(self, empty_ml):
        """``Dataset.list_executions`` returns input (consumer) executions only.

        Authorship-canonical model: ``Dataset.list_executions`` reads the
        ``Dataset_Execution`` association table, which is **input-only**.
        It returns executions that *consumed* the dataset as input and
        does NOT return the pure producer (whose output edge lives in
        ``Dataset_Version.Execution``).
        """
        ml_instance = empty_ml

        # Add required vocabulary terms
        ml_instance.add_term(MLVocab.workflow_type, "Test Workflow", description="Test workflow")
        ml_instance.add_term(MLVocab.dataset_type, "TestSet", description="A test dataset type")

        # Create a workflow
        workflow = ml_instance.create_workflow(
            name="Test Workflow",
            workflow_type="Test Workflow",
            description="Testing list_executions",
        )

        # Execution 1 PRODUCES a dataset (output edge -> Dataset_Version.Execution).
        execution1 = ml_instance.create_execution(ExecutionConfiguration(description="Execution 1", workflow=workflow))
        dataset = execution1.create_dataset(dataset_types=["TestSet"], description="Test dataset")

        # The pure producer is NOT an input -> list_executions is empty.
        assert dataset.list_executions() == []

        # Execution 2 CONSUMES the same dataset as input (input edge -> Dataset_Execution).
        execution2 = ml_instance.create_execution(ExecutionConfiguration(description="Execution 2", workflow=workflow))
        execution2.add_input_dataset(dataset.dataset_rid, version=dataset.current_version)

        # Now list_executions returns the consumer, and only the consumer.
        executions = dataset.list_executions()
        execution_rids = {exe.execution_rid for exe in executions}
        assert execution2.execution_rid in execution_rids
        assert execution1.execution_rid not in execution_rids

    def test_add_dataset_members_rejects_self_reference_cycle(self, demo_catalog_ro):
        """Adding a dataset as a member of itself raises a cycle exception.

        Regression test for ``add_dataset_members``'s
        ``check_dataset_cycle``. Pre-fix the check did
        ``set(self.dataset_rid)`` on a multi-character string,
        producing a character-set (e.g. ``{"4", "H", "M"}`` from
        ``"4HM"``). The check could never detect a real
        Dataset-RID cycle. Self-reference is the minimum-viable
        cycle case; this test exercises it.
        """
        dset_description = demo_catalog_ro.dataset_description
        parent = dset_description.dataset

        with pytest.raises(DerivaMLException, match=r"cycle"):
            parent.add_dataset_members(
                members=[parent.dataset_rid],
                description="self-reference must be refused",
            )

    def test_add_dataset_members_rejects_descendant_cycle(self, demo_catalog_ro):
        """Adding a transitive descendant (grandchild) as a nested member raises.

        Stricter than self-reference: the rebuilt cycle check
        walks ``list_dataset_children(recurse=True)`` to gather
        the full descendant set, so adding any RID already in
        the subtree — not just a direct child — forms a cycle.

        The demo fixture's outer dataset has grandchildren
        (``double_nested → [training, testing] → [dataset, dataset]``).
        We pick one of the grandchildren — not a direct member
        of the outer, so the existing-member guard doesn't fire
        first; the cycle guard is what catches the request.

        Pre-fix this scenario passed silently because the cycle
        check was the broken character-set match. Post-fix it
        raises ``DerivaMLException`` with a cycle message.
        """
        dset_description = demo_catalog_ro.dataset_description
        parent = dset_description.dataset

        # Direct children (not useful — they're already members,
        # so the existing-member guard would fire before the
        # cycle guard).
        direct_children_rids = {child.dataset_rid for child in parent.list_dataset_children()}
        # All descendants (recursive).
        all_descendants = parent.list_dataset_children(recurse=True)
        # Grandchildren = descendants minus direct children.
        grandchildren = [d for d in all_descendants if d.dataset_rid not in direct_children_rids]
        assert grandchildren, "demo datasets have grandchildren; the cycle path needs one"

        grandchild_rid = grandchildren[0].dataset_rid

        with pytest.raises(DerivaMLException, match=r"cycle"):
            parent.add_dataset_members(
                members=[grandchild_rid],
                description="grandchild descendant must be refused as cycle",
            )

    def test_dataset_find(self, demo_catalog_ro):
        """``find_datasets`` returns exactly the demo tree, and every type is a real term."""
        ml_instance = demo_catalog_ro.ml
        reference_datasets = {ds.dataset.dataset_rid for ds in list_datasets(demo_catalog_ro.dataset_description)}
        found = list(ml_instance.find_datasets())
        assert reference_datasets == {ds.dataset_rid for ds in found}

        for ds in found:
            for t in ds.dataset_types:
                assert ml_instance.lookup_term(MLVocab.dataset_type, t) is not None

    def test_dataset_repr_shows_rid_version_and_types(self, demo_catalog_ro):
        """``repr(dataset)`` names the RID, current version and types (used in logs and errors)."""
        dataset = demo_catalog_ro.dataset_description.dataset
        text = repr(dataset)
        assert f"rid='{dataset.dataset_rid}'" in text
        assert f"version='{dataset.current_version}'" in text
        assert f"types={dataset.dataset_types}" in text

    def test_dataset_type_manipulation(self, empty_ml):
        """Test adding and removing dataset types."""
        ml_instance = empty_ml
        ml_instance.add_term("Dataset_Type", "TypeA", description="Type A")
        ml_instance.add_term("Dataset_Type", "TypeB", description="Type B")
        ml_instance.add_term("Dataset_Type", "TypeC", description="Type C")
        ml_instance.add_term(MLVocab.workflow_type, "Manual Workflow", description="A manual workflow")

        workflow = ml_instance.create_workflow(
            name="Test Workflow",
            workflow_type="Manual Workflow",
            description="Workflow for testing",
        )
        execution = ml_instance.create_execution(
            ExecutionConfiguration(description="Test Execution", workflow=workflow)
        )

        dataset = execution.create_dataset(dataset_types=["TypeA"], description="Test dataset")
        assert dataset.dataset_types == ["TypeA"]

        dataset.add_dataset_type("TypeB")
        assert set(dataset.dataset_types) == {"TypeA", "TypeB"}

        # Adding the same type again is a no-op.
        dataset.add_dataset_type("TypeA")
        assert set(dataset.dataset_types) == {"TypeA", "TypeB"}

        # One new, one existing.
        dataset.add_dataset_types(["TypeB", "TypeC"])
        assert set(dataset.dataset_types) == {"TypeA", "TypeB", "TypeC"}

        dataset.remove_dataset_type("TypeB")
        assert set(dataset.dataset_types) == {"TypeA", "TypeC"}

        # Removing it again is a no-op.
        dataset.remove_dataset_type("TypeB")
        assert set(dataset.dataset_types) == {"TypeA", "TypeC"}

        # Changes persist across a fresh lookup.
        dataset2 = ml_instance.lookup_dataset(dataset.dataset_rid)
        assert set(dataset2.dataset_types) == {"TypeA", "TypeC"}
