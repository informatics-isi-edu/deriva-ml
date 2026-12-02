"""Tests for the Asset class.

This module provides tests for DerivaML Asset functionality:

Test Classes:
    TestAssetLookup: Asset lookup and retrieval operations
    TestAssetTypes: Asset type management
    TestAssetExecutions: Asset-execution relationship tracking

Read-only tests share one module-scoped catalog (``scenario``) in which a single
execution has uploaded two assets; tests that change the catalog build their own
asset on a private ``empty_ml``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from deriva_ml import DerivaML, ExecAssetType, MLAsset
from deriva_ml import MLVocab as vc
from deriva_ml.asset.asset import Asset
from deriva_ml.core.exceptions import DerivaMLException
from deriva_ml.execution.execution import Execution, ExecutionConfiguration
from tests.integration.ground_states import GroundStates

# =============================================================================
# Helpers and fixtures
# =============================================================================


def create_test_asset(execution, filename="test_asset.txt", content="Test content"):
    """Write a file inside an execution so it is uploaded as an Execution_Asset.

    Args:
        execution: The running execution (inside ``with execution.execute()``).
        filename: Name of the asset file.
        content: Text written to the file.

    Returns:
        The path of the staged file.
    """
    asset_path = execution.asset_file_path(
        MLAsset.execution_asset,
        f"TestAsset/{filename}",
        asset_types=ExecAssetType.model_file,
    )
    with asset_path.open("w") as fp:
        fp.write(content)
    return asset_path


def _prepare_ml(ml: DerivaML):
    """Add the workflow type the tests need and return a new workflow.

    Args:
        ml: A DerivaML on an ``empty`` catalog.

    Returns:
        The created workflow.
    """
    ml.add_term(vc.workflow_type, "Test Workflow", description="A ML Workflow that uses Deriva ML API")
    return ml.create_workflow(
        name="Test Workflow",
        workflow_type="Test Workflow",
        description="A test workflow for asset testing",
    )


def upload_assets(ml: DerivaML, files: dict[str, str]) -> tuple[Execution, dict[str, str]]:
    """Run one execution that uploads the given files as Execution_Assets.

    Args:
        ml: A DerivaML on an ``empty`` catalog.
        files: Mapping of file name to content.

    Returns:
        The committed execution and a mapping of file name to the new asset RID.
    """
    workflow = _prepare_ml(ml)
    execution = ml.create_execution(ExecutionConfiguration(description="Test Execution", workflow=workflow))
    with execution.execute() as running:
        for name, content in files.items():
            create_test_asset(running, name, content)
    execution.commit_output_assets()
    rids = [report.asset_rid for report in execution.uploaded_assets["deriva-ml/Execution_Asset"]]
    by_name = {ml.lookup_asset(rid).filename: rid for rid in rids}
    assert set(by_name) == set(files)
    return execution, by_name


@dataclass
class UploadedAssets:
    """The shared read-only scenario: one execution that uploaded two assets."""

    ml: DerivaML
    execution: Execution
    rids: dict[str, str]  # file name -> asset RID

    @property
    def first(self) -> str:
        """RID of the first uploaded asset."""
        return self.rids["asset_one.txt"]


@pytest.fixture(scope="module")
def scenario(ground_states: GroundStates, tmp_path_factory: pytest.TempPathFactory) -> Iterator[UploadedAssets]:
    """One private ``empty`` catalog where an execution uploaded two assets.

    Read-only by contract: teardown fails the module if the catalog's snaptime
    moved after the scenario was built.

    Yields:
        The :class:`UploadedAssets` scenario.
    """
    lease = ground_states.lease("empty", tmp_path_factory.mktemp("assets-ro"))
    try:
        execution, rids = upload_assets(lease.ml, {"asset_one.txt": "Content 1", "asset_two.txt": "Content 2"})
        before = lease.snaptime()
        yield UploadedAssets(ml=lease.ml, execution=execution, rids=rids)
        after = lease.snaptime()
    finally:
        ground_states.release(lease)
    if after != before:
        pytest.fail(f"test_asset modified its shared scenario catalog (snaptime {before} -> {after})")


# =============================================================================
# TestAssetLookup - Asset lookup and retrieval
# =============================================================================


class TestAssetLookup:
    """Tests for asset lookup operations."""

    def test_lookup_asset(self, scenario):
        """Looking up an asset by RID returns its filename, table and types."""
        asset = scenario.ml.lookup_asset(scenario.first)

        assert isinstance(asset, Asset)
        assert asset.asset_rid == scenario.first
        assert asset.asset_table == "Execution_Asset"
        assert asset.filename == "asset_one.txt"
        assert "Model_File" in asset.asset_types

    def test_lookup_asset_not_found(self, scenario):
        """Looking up a non-existent asset raises an exception."""
        with pytest.raises(DerivaMLException):
            scenario.ml.lookup_asset("NONEXISTENT")

    def test_lookup_asset_not_asset_table(self, scenario):
        """Looking up the RID of a non-asset row (a vocabulary term) raises."""
        term = scenario.ml.lookup_term(vc.asset_type, "Model_File")

        with pytest.raises(DerivaMLException, match="not an asset"):
            scenario.ml.lookup_asset(term.rid)

    def test_find_assets(self, scenario):
        """find_assets lists exactly the assets the scenario uploaded."""
        assets = list(scenario.ml.find_assets(asset_table="Execution_Asset"))

        assert all(isinstance(a, Asset) for a in assets)
        assert {a.asset_rid for a in assets} == set(scenario.rids.values())
        assert all(a.asset_table == "Execution_Asset" for a in assets)

    def test_find_assets_by_type(self, scenario):
        """find_assets(asset_type=...) returns the assets carrying that type."""
        assets = list(scenario.ml.find_assets(asset_type="Model_File"))

        assert {a.asset_rid for a in assets} == set(scenario.rids.values())
        assert all("Model_File" in a.asset_types for a in assets)

    def test_find_assets_by_unused_type_is_empty(self, scenario):
        """A type no asset carries yields no assets (the type filter filters)."""
        assert list(scenario.ml.find_assets(asset_type="Metrics_File")) == []


# =============================================================================
# TestAssetTypes - Asset type management
# =============================================================================


class TestAssetTypes:
    """Tests for asset type management."""

    def test_asset_types_property(self, scenario):
        """Asset types are returned as a list that includes the upload type."""
        asset = scenario.ml.lookup_asset(scenario.first)

        assert isinstance(asset.asset_types, list)
        assert "Model_File" in asset.asset_types

    def test_add_asset_type(self, empty_ml):
        """Adding a type keeps the original type and persists."""
        ml = empty_ml
        _, rids = upload_assets(ml, {"add_type_test.txt": "Content"})
        asset_rid = rids["add_type_test.txt"]
        ml.add_term(vc.asset_type, "New_Type", description="A new asset type")

        ml.lookup_asset(asset_rid).add_asset_type("New_Type")

        refreshed = ml.lookup_asset(asset_rid)
        assert "New_Type" in refreshed.asset_types
        assert "Model_File" in refreshed.asset_types  # Original type still there

    def test_remove_asset_type(self, empty_ml):
        """Removing a type drops it and keeps the original type."""
        ml = empty_ml
        _, rids = upload_assets(ml, {"remove_type_test.txt": "Content"})
        asset_rid = rids["remove_type_test.txt"]
        ml.add_term(vc.asset_type, "Remove_Type", description="Type to remove")

        asset = ml.lookup_asset(asset_rid)
        asset.add_asset_type("Remove_Type")
        assert "Remove_Type" in ml.lookup_asset(asset_rid).asset_types

        asset.remove_asset_type("Remove_Type")

        refreshed = ml.lookup_asset(asset_rid)
        assert "Remove_Type" not in refreshed.asset_types
        assert "Model_File" in refreshed.asset_types


# =============================================================================
# TestAssetExecutions - Asset-execution relationship tracking
# =============================================================================


class TestAssetExecutions:
    """Tests for asset-execution relationship tracking."""

    def test_list_executions_output(self, scenario):
        """The creating execution is listed with the Output role."""
        asset = scenario.ml.lookup_asset(scenario.first)

        executions = asset.list_executions(asset_role="Output")

        assert len(executions) == 1
        assert executions[0].execution_rid == scenario.execution.execution_rid
        assert asset.list_executions(asset_role="Input") == []

    def test_list_executions_input(self, empty_ml):
        """An execution that takes the asset as input is listed with the Input role."""
        ml = empty_ml
        producer, rids = upload_assets(ml, {"input_test.txt": "Content"})
        asset_rid = rids["input_test.txt"]

        workflow = ml.create_workflow(name="Test Workflow", workflow_type="Test Workflow", description="d")
        input_execution = ml.create_execution(
            ExecutionConfiguration(description="Input Test Execution", workflow=workflow, assets=[asset_rid])
        )

        asset = ml.lookup_asset(asset_rid)

        all_executions = asset.list_executions()
        assert {e.execution_rid for e in all_executions} == {producer.execution_rid, input_execution.execution_rid}

        input_executions = asset.list_executions(asset_role="Input")
        assert [e.execution_rid for e in input_executions] == [input_execution.execution_rid]
        output_executions = asset.list_executions(asset_role="Output")
        assert [e.execution_rid for e in output_executions] == [producer.execution_rid]

    def test_execution_rid_property(self, scenario):
        """The execution_rid property returns the creating execution."""
        asset = scenario.ml.lookup_asset(scenario.first)

        assert asset.execution_rid == scenario.execution.execution_rid


# =============================================================================
# TestAssetMetadata - Asset metadata operations
# =============================================================================


class TestAssetMetadata:
    """Tests for asset metadata operations."""

    def test_get_metadata(self, scenario):
        """get_metadata returns the catalog row for the asset."""
        metadata = scenario.ml.lookup_asset(scenario.first).get_metadata()

        assert metadata["RID"] == scenario.first
        assert metadata["Filename"] == "asset_one.txt"
        assert "URL" in metadata

    def test_get_chaise_url(self, scenario):
        """The Chaise URL points at the asset record."""
        url = scenario.ml.lookup_asset(scenario.first).get_chaise_url()

        assert "chaise/record" in url
        assert scenario.first in url
        assert "Execution_Asset" in url


# =============================================================================
# TestAssetDescriptionSetter - write-through description (issue #70)
# =============================================================================


class TestAssetDescriptionSetter:
    """Pin the write-through description setter on Asset.

    Pre-issue-#70, ``asset.description = "new"`` only updated the
    in-memory attribute; the catalog row was unchanged. The
    setter now writes both, mirroring the pattern already in
    place on :class:`Workflow` and :class:`ExecutionRecord`.
    """

    def test_description_assignment_writes_to_catalog(self, empty_ml):
        """``asset.description = "new"`` persists to the catalog row."""
        ml = empty_ml
        _, rids = upload_assets(ml, {"desc_write.txt": "x"})
        asset_rid = rids["desc_write.txt"]

        asset = ml.lookup_asset(asset_rid)
        new_desc = "Updated via setter - issue #70"

        asset.description = new_desc

        # In-memory side updated.
        assert asset.description == new_desc

        # Catalog round-trip: a fresh lookup sees the new value.
        assert ml.lookup_asset(asset_rid).description == new_desc

    def test_description_read_returns_initial_value(self, scenario):
        """A freshly uploaded asset has no description (the catalog column is NULL)."""
        asset = scenario.ml.lookup_asset(scenario.first)

        assert not asset.description


# =============================================================================
# TestAssetDownload - bare-bytes download primitive (audit P1 A3)
# =============================================================================


class TestAssetDownload:
    """Tests for ``Asset.download`` - the bare-bytes download primitive.

    The method is documented as the no-catalog-side-effects
    alternative to :meth:`Execution.download_asset`; tests
    here pin the file-on-disk contract.
    """

    def test_download_writes_file_to_dest_dir(self, scenario, tmp_path):
        """``download(dest_dir)`` writes ``dest_dir/filename`` and returns its Path."""
        dest = tmp_path / "out"
        result = scenario.ml.lookup_asset(scenario.first).download(dest)

        assert result == dest / "asset_one.txt"
        assert result.read_text() == "Content 1"

    def test_download_creates_dest_dir_if_missing(self, scenario, tmp_path):
        """``dest_dir`` is created when it doesn't exist (mkdir parents=True)."""
        dest = tmp_path / "a" / "b" / "c"
        assert not dest.exists()

        result = scenario.ml.lookup_asset(scenario.rids["asset_two.txt"]).download(dest)

        assert dest.is_dir()
        assert result.read_text() == "Content 2"

    def test_download_accepts_string_dest_dir(self, scenario, tmp_path):
        """``dest_dir`` accepts ``str`` (not just ``Path``)."""
        dest = str(tmp_path / "str-out")
        result = scenario.ml.lookup_asset(scenario.first).download(dest)

        assert isinstance(result, Path)
        assert result.read_text() == "Content 1"


# =============================================================================
# TestAssetRepr - Asset representation
# =============================================================================


class TestAssetRepr:
    """Tests for asset string representation."""

    def test_repr(self, scenario):
        """Asset has a useful repr."""
        repr_str = repr(scenario.ml.lookup_asset(scenario.first))

        assert "deriva_ml.Asset" in repr_str
        assert scenario.first in repr_str
        assert "Execution_Asset" in repr_str
