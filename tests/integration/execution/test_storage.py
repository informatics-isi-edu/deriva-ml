"""Live tests of execution-directory management and the bag-cache round trip.

The server-free cache and directory tests are in
``tests/unit/execution/test_storage.py`` and ``tests/unit/core/test_storage_management.py``.
"""

import pytest

from deriva_ml.core.enums import MLVocab
from deriva_ml.dataset.bag_cache import CacheStatus
from deriva_ml.execution import ExecutionConfiguration


@pytest.fixture
def storage_workflow(empty_ml):
    """Create a test workflow for storage tests.

    Returns:
        A ``Workflow`` of a freshly added "Storage Test" type on ``empty_ml``.
    """
    empty_ml.add_term(MLVocab.workflow_type, "Storage Test", description="Workflow type for storage tests")
    return empty_ml.create_workflow(
        name="Storage Test Workflow",
        workflow_type="Storage Test",
        description="Workflow for testing storage management",
    )


class TestExecutionDirManagement:
    """Tests for execution directory management."""

    def test_list_and_clean_execution_dirs(self, empty_ml, storage_workflow):
        """list_execution_dirs reports each execution's directory; clean_execution_dirs honours exclude_rids."""
        ml = empty_ml

        exec1 = ml.create_execution(ExecutionConfiguration(description="Test exec 1"), workflow=storage_workflow)
        (exec1.working_dir / "file1.txt").write_text("content1")
        exec2 = ml.create_execution(ExecutionConfiguration(description="Test exec 2"), workflow=storage_workflow)
        (exec2.working_dir / "file2.txt").write_text("content2")

        # Both executions are listed, with size and file count.
        listed = {d["execution_rid"]: d for d in ml.list_execution_dirs()}
        for execution in (exec1, exec2):
            entry = listed[execution.execution_rid]
            assert entry["size_bytes"] > 0
            assert entry["file_count"] >= 1
            assert "modified" in entry

        # Clean everything except exec1.
        ml.clean_execution_dirs(exclude_rids=[exec1.execution_rid])

        # ``Execution.working_dir`` re-creates its directory on access, so check through the listing.
        remaining = {d["execution_rid"] for d in ml.list_execution_dirs()}
        assert exec1.execution_rid in remaining, "Excluded execution was incorrectly removed"
        assert exec2.execution_rid not in remaining, "Non-excluded execution directory was not removed"


class TestCleanExecutionDirConfig:
    """Tests for the clean_execution_dir configuration option."""

    def test_commit_cleans_working_dir_unless_overridden(self, empty_ml, storage_workflow):
        """commit_output_assets removes the working dir by default; clean_folder=False keeps it."""
        ml = empty_ml

        # clean_execution_dir=True (default): the directory is removed after upload.
        cleaned = ml.create_execution(
            ExecutionConfiguration(description="Test cleanup config"), workflow=storage_workflow
        )
        (cleaned.working_dir / "test_output.txt").write_text("test content")
        with cleaned.execute():
            pass
        cleaned.commit_output_assets()
        assert not cleaned.working_dir.exists() or not any(cleaned.working_dir.iterdir())

        # clean_folder=False overrides the config setting.
        kept = ml.create_execution(ExecutionConfiguration(description="Test override"), workflow=storage_workflow)
        keep_file = kept.working_dir / "keep_me.txt"
        keep_file.write_text("should be preserved")
        with kept.execute():
            pass
        kept.commit_output_assets(clean_folder=False)
        assert keep_file.exists(), "File was removed despite clean_folder=False"


class TestCacheIntrospectionIntegration:
    """Live-catalog round-trip: download → list → delete → verify."""

    def test_download_list_delete_roundtrip(self, demo_catalog):
        ml = demo_catalog.ml
        dataset = demo_catalog.dataset_description.dataset
        version = dataset.current_version

        # Not cached yet → listing has no entry for this RID
        before = [b for b in ml.list_cached_bags() if b.dataset_rid == dataset.dataset_rid]
        assert before == []

        dataset.download_dataset_bag(version=version, use_minid=False)

        listed = [b for b in ml.list_cached_bags() if b.dataset_rid == dataset.dataset_rid]
        assert len(listed) == 1
        assert listed[0].version == str(version)
        assert listed[0].status in (CacheStatus.cached_materialized, CacheStatus.cached_holey)
        assert listed[0].path.exists()

        # Summary sees it
        summary = ml.get_storage_summary()
        assert summary["bag_count"] >= 1

        # Delete and verify both the listing and bag_info agree
        stats = ml.delete_cached_bag(dataset.dataset_rid)
        assert stats["bags_removed"] >= 1
        assert [b for b in ml.list_cached_bags() if b.dataset_rid == dataset.dataset_rid] == []
        info = dataset.bag_info(version=version)
        assert info["status"] == CacheStatus.not_cached.value
