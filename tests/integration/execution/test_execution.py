"""Live tests for the execution module (runs on private template-backed catalogs).

Test Classes:
    TestWorkflow: Workflow creation and management
    TestExecutionLifecycle: Context manager, start/stop, status tracking
    TestExecutionAssets: Asset upload/download operations
    TestAssetCaching: Per-asset checksum-based caching
    TestExecutionDatasets: Dataset operations within executions (demo catalog)
    TestExecutionFeatures: Feature record management (demo catalog)
    TestExecutionDryRun: Dry run mode (no catalog writes)
    TestExecutionErrors: Error handling and edge cases
    TestExecutionNesting: Parent/child executions, on one scenario built per module

The server-free ``Workflow`` Docker-environment tests are in
``tests/unit/execution/test_execution.py``. The metadata-description tests
that used to be here are covered by
``tests/unit/execution/test_asset_upload.py::TestGetMetadataDescription``.
"""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deriva_ml import DerivaML, ExecAssetType, MLAsset
from deriva_ml import MLVocab as vc  # noqa: N812
from deriva_ml.asset.aux_classes import AssetSpec
from deriva_ml.core.constants import SENTINEL_WORKFLOW_URL
from deriva_ml.core.definitions import BuiltinTypes, ColumnDefinition
from deriva_ml.core.exceptions import DerivaMLException
from deriva_ml.dataset.aux_classes import DatasetSpec
from deriva_ml.execution.execution import Execution, ExecutionConfiguration
from deriva_ml.execution.state_store import ExecutionStatus
from deriva_ml.execution.workflow import Workflow
from tests.helpers.jupyter import create_jupyter_kernel, destroy_jupyter_kernel

# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def workflow_terms(empty_ml):
    """Add the vocabulary terms workflow/execution tests need to a private ``empty`` catalog.

    Returns:
        The ``DerivaML`` on the catalog, with "Test Model" asset type and
        "Test Workflow" workflow type added.
    """
    empty_ml.add_term(vc.asset_type, "Test Model", description="Model for our Test workflow")
    empty_ml.add_term(vc.workflow_type, "Test Workflow", description="A ML Workflow that uses Deriva ML API")
    return empty_ml


@pytest.fixture
def test_workflow(workflow_terms):
    """Create a test workflow."""
    ml = workflow_terms
    return ml.create_workflow(
        name="Test Workflow",
        workflow_type="Test Workflow",
        description="A test workflow for execution testing",
    )


@pytest.fixture
def basic_execution(workflow_terms, test_workflow):
    """Create a basic execution without datasets."""
    ml = workflow_terms
    config = ExecutionConfiguration(
        description="Test Execution",
        workflow=test_workflow,
    )
    return ml.create_execution(config)


@pytest.fixture
def notebook_ml(empty_ml, tmp_path, monkeypatch):
    """A private ``empty`` catalog plus an installed Jupyter kernel ``test_kernel``.

    The kernel is installed under ``tmp_path`` and found through
    ``JUPYTER_PATH``, which ``monkeypatch`` restores at teardown.

    Yields:
        The ``DerivaML`` on the catalog.
    """
    monkeypatch.setenv("JUPYTER_PATH", f"{tmp_path}/share/jupyter")
    create_jupyter_kernel("test_kernel", tmp_path)
    yield empty_ml
    destroy_jupyter_kernel("test_kernel")


# =============================================================================
# Helper Functions
# =============================================================================


def create_test_asset(execution: Execution, filename: str = "test_model.txt", content: str = "Test model content"):
    """Helper to create a test asset file within an execution."""
    asset_path = execution.asset_file_path(
        MLAsset.execution_asset,
        f"TestAsset/{filename}",
        asset_types=ExecAssetType.model_file,
    )
    with asset_path.open("w") as fp:
        fp.write(content)
    return asset_path


def user_workflows(workflow_table) -> list[dict]:
    """Return Workflow rows, excluding the seeded unknown-provenance sentinel.

    Every catalog carries one sentinel Workflow from ``initialize_ml_schema``,
    so "no workflows yet" means "no workflows besides the sentinel".

    Args:
        workflow_table: Datapath table for ``deriva-ml.Workflow``.

    Returns:
        The Workflow rows whose ``URL`` is not the sentinel's ``tag:`` URI.

    Example:
        >>> wf = ml.pathBuilder().schemas[ml.ml_schema].Workflow  # doctest: +SKIP
        >>> user_workflows(wf)  # doctest: +SKIP
        []
    """
    return [w for w in workflow_table.entities().fetch() if w["URL"] != SENTINEL_WORKFLOW_URL]


def get_execution_status(ml: DerivaML, execution_rid: str) -> str:
    """Get the current status of an execution."""
    return ml._retrieve_rid(execution_rid)["Status"]


def get_execution_metadata_files(ml: DerivaML, execution_rid: str) -> list[str]:
    """Get list of metadata filenames for an execution."""
    pb = ml.pathBuilder().schemas[ml.ml_schema]
    execution_metadata_execution = pb.Execution_Metadata_Execution
    execution_metadata = pb.Execution_Metadata
    metadata_path = execution_metadata_execution.path
    metadata_path.filter(execution_metadata_execution.Execution == execution_rid)
    metadata_path.link(execution_metadata)
    return [a["Filename"] for a in metadata_path.entities().fetch()]


# =============================================================================
# TestWorkflow - Workflow Creation Tests
# =============================================================================


class TestWorkflow:
    """Tests for workflow creation and management."""

    def test_workflow_creation_script(self, empty_ml):
        """Test creating a workflow from a Python script."""
        ml_instance = empty_ml
        ml_instance.add_term(vc.asset_type, "Test Model", description="Model for our Test workflow")
        ml_instance.add_term(vc.workflow_type, "Test Workflow", description="A ML Workflow that uses Deriva ML API")

        workflow_script = Path(__file__).parent / "workflow-test.py"
        workflow_table = ml_instance.pathBuilder().schemas[ml_instance.ml_schema].Workflow

        # Verify no workflows exist initially (besides the seeded sentinel)
        assert user_workflows(workflow_table) == []

        # Run the workflow script
        env = os.environ.copy()
        env["SETUPTOOLS_USE_DISTUTILS"] = "local"
        result = subprocess.run(
            [
                sys.executable,
                workflow_script.as_posix(),
                ml_instance.catalog.deriva_server.server,
                ml_instance.catalog_id,
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        assert result.returncode == 0, f"workflow script failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"

        # Verify workflow was created
        workflows = user_workflows(workflow_table)
        assert len(workflows) == 1
        workflow_rid = workflows[0]["RID"]
        workflow_url = workflows[0]["URL"]
        assert workflow_url.endswith("workflow-test.py")

        # Verify lookup_workflow_by_url returns the workflow
        looked_up_workflow = ml_instance.lookup_workflow_by_url(workflow_url)
        assert looked_up_workflow.workflow_rid == workflow_rid
        assert looked_up_workflow.url == workflow_url

        # Verify lookup_workflow works with RID
        looked_up_workflow_by_rid = ml_instance.lookup_workflow(workflow_rid)
        assert looked_up_workflow_by_rid.workflow_rid == workflow_rid
        assert looked_up_workflow_by_rid.url == workflow_url

        # Verify running again doesn't duplicate
        result = subprocess.run(
            [
                sys.executable,
                workflow_script.as_posix(),
                ml_instance.catalog.deriva_server.server,
                ml_instance.catalog_id,
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        new_workflow = result.stdout.strip()
        assert new_workflow == workflow_rid

    def test_workflow_creation_notebook(self, notebook_ml, monkeypatch):
        """Test creating a workflow from a Jupyter notebook."""
        ml_instance = notebook_ml

        notebook_path = Path(__file__).parent / "workflow-test.ipynb"
        ml_instance.add_term(vc.asset_type, "Test Model", description="Model for our Test workflow")
        ml_instance.add_term(vc.workflow_type, "Test Workflow", description="A ML Workflow that uses Deriva ML API")

        workflow_table = ml_instance.pathBuilder().schemas[ml_instance.ml_schema].Workflow
        assert user_workflows(workflow_table) == []

        # Run the notebook
        monkeypatch.setenv("SETUPTOOLS_USE_DISTUTILS", "local")
        result = subprocess.run(
            [
                "deriva-ml-run-notebook",
                notebook_path.as_posix(),
                "--host",
                ml_instance.catalog.deriva_server.server,
                "--catalog",
                ml_instance.catalog_id,
                "--kernel",
                "test_kernel",
                "--log-output",
                "--allow-dirty",
            ],
            capture_output=True,
            text=True,
            env=os.environ.copy(),
        )
        assert result.returncode == 0, f"Notebook run failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"

        workflows = user_workflows(workflow_table)
        assert len(workflows) == 1
        workflow_url = workflows[0]["URL"]
        assert workflow_url.endswith("workflow-test.ipynb")

    def test_workflow_api_creation(self, empty_ml):
        """Test creating a workflow via the API."""
        ml = empty_ml
        ml.add_term(vc.asset_type, "Test Model", description="Model for test")
        ml.add_term(vc.workflow_type, "Test Workflow", description="Test workflow type")

        # create_workflow returns a Workflow object (not yet in catalog)
        workflow = ml.create_workflow(
            name="API Test Workflow",
            workflow_type="Test Workflow",
            description="Created via API",
        )

        assert workflow is not None
        assert workflow.name == "API Test Workflow"
        assert workflow.workflow_type == ["Test Workflow"]
        assert workflow.description == "Created via API"

        # _add_workflow adds it to the catalog (or returns existing if same URL/checksum)
        workflow_rid = ml._add_workflow(workflow)
        assert workflow_rid is not None

        # Verify it's in the catalog
        workflows = list(ml.find_workflows())
        assert len(workflows) >= 1
        # Verify our workflow RID is in the catalog
        assert workflow_rid in [w.workflow_rid for w in workflows]

    def test_workflow_multiple_types(self, empty_ml):
        """A workflow with several types round-trips through the catalog, and ``workflow_types`` is live."""
        ml = empty_ml
        ml.add_term(vc.workflow_type, "Training", description="Training workflow")
        ml.add_term(vc.workflow_type, "Embedding", description="Embedding workflow")

        workflow = ml.create_workflow(
            name="Multi-Type Workflow",
            workflow_type=["Training", "Embedding"],
            description="A workflow with multiple types",
        )

        assert workflow.workflow_type == ["Training", "Embedding"]

        # Add to catalog and verify
        workflow_rid = ml._add_workflow(workflow)
        looked_up = ml.lookup_workflow(workflow_rid)
        assert sorted(looked_up.workflow_type) == ["Embedding", "Training"]

        # workflow_types property should query the association table
        assert sorted(looked_up.workflow_types) == ["Embedding", "Training"]

    def test_workflow_add_remove_type(self, empty_ml):
        """Test add_workflow_type and remove_workflow_type on catalog-bound workflow.

        Also pins that a single string ``workflow_type`` is normalised to a list.
        """
        ml = empty_ml
        ml.add_term(vc.workflow_type, "Training", description="Training workflow")
        ml.add_term(vc.workflow_type, "Embedding", description="Embedding workflow")
        ml.add_term(vc.workflow_type, "Inference", description="Inference workflow")

        workflow = ml.create_workflow(
            name="Add Remove Type Test",
            workflow_type="Training",
        )
        # Pydantic validator normalizes a single string to a list
        assert workflow.workflow_type == ["Training"]
        workflow_rid = ml._add_workflow(workflow)
        looked_up = ml.lookup_workflow(workflow_rid)

        assert looked_up.workflow_types == ["Training"]
        assert looked_up.workflow_type == ["Training"]

        # Add a type
        looked_up.add_workflow_type("Embedding")
        assert sorted(looked_up.workflow_types) == ["Embedding", "Training"]

        # Add another
        looked_up.add_workflow_type("Inference")
        assert sorted(looked_up.workflow_types) == ["Embedding", "Inference", "Training"]

        # Remove a type
        looked_up.remove_workflow_type("Embedding")
        assert sorted(looked_up.workflow_types) == ["Inference", "Training"]

        # Idempotent add (already present)
        looked_up.add_workflow_type("Training")
        assert sorted(looked_up.workflow_types) == ["Inference", "Training"]

        # Idempotent remove (not present)
        looked_up.remove_workflow_type("Embedding")
        assert sorted(looked_up.workflow_types) == ["Inference", "Training"]

    def test_find_executions_by_workflow_type(self, empty_ml):
        """Test filtering executions by workflow type through association table."""
        ml = empty_ml
        ml.add_term(vc.workflow_type, "Training", description="Training workflow")
        ml.add_term(vc.workflow_type, "Embedding", description="Embedding workflow")

        # Create workflows with distinct URLs so add_workflow doesn't deduplicate
        wf_training = Workflow(
            name="Training WF",
            workflow_type="Training",
            url="https://example.com/training_wf.py",
            checksum="training_checksum_123",
        )
        wf_embedding = Workflow(
            name="Embedding WF",
            workflow_type="Embedding",
            url="https://example.com/embedding_wf.py",
            checksum="embedding_checksum_456",
        )

        config1 = ExecutionConfiguration(description="Train Run", workflow=wf_training)
        exec1 = ml.create_execution(config1)

        config2 = ExecutionConfiguration(description="Embed Run", workflow=wf_embedding)
        exec2 = ml.create_execution(config2)

        # Filter by workflow type
        training_execs = list(ml.find_executions(workflow_type="Training"))
        assert len(training_execs) >= 1
        assert any(e.execution_rid == exec1.execution_rid for e in training_execs)
        assert not any(e.execution_rid == exec2.execution_rid for e in training_execs)

        embedding_execs = list(ml.find_executions(workflow_type="Embedding"))
        assert len(embedding_execs) >= 1
        assert any(e.execution_rid == exec2.execution_rid for e in embedding_execs)


# =============================================================================
# TestExecutionLifecycle - Lifecycle and Status Tests
# =============================================================================


class TestExecutionLifecycle:
    """Tests for execution lifecycle management."""

    def test_execution_context_manager(self, basic_execution):
        """Test execution as a context manager.

        Post-S1a: `execute()` is a no-op returning self; __enter__ transitions
        the SQLite status Created → Running via state_machine.transition().
        __exit__ transitions Running → Stopped on clean exit. After S1a the
        catalog Status column and ExecutionStatus share a single title-case
        vocabulary (Created, Running, Stopped, Pending_Upload, Uploaded,
        Failed, Aborted) — SQLite remains authoritative; the catalog is a
        synced mirror.

        Regression guard (2026-05-19): __exit__'s clean-exit branch must
        delegate to execution_stop() so that duration is written alongside
        stop_time. Prior to the fix, __exit__ used an inline transition
        that wrote stop_time but not duration, leaving the catalog
        Duration column null for every with-block exit. See
        docs/bugs/2026-05-19-execution-exit-omits-duration.md.

        Companion PR 2 (same date) renamed catalog column Duration →
        Execution_Duration and added Download_Duration + Upload_Duration
        for init/download and upload phases respectively. Assertions
        below cover all three columns. See
        docs/bugs/2026-05-19-execution-phase-durations-design.md.

        Also covers the catalog-visible ``Status`` mirror inside and after the
        block, the working directory, and the metadata files uploaded by
        ``commit_output_assets``.
        """
        execution = basic_execution
        ml = execution._ml_object

        with execution.execute() as exe:
            assert exe.execution_rid is not None
            # New lifecycle: __enter__ transitions SQLite status to Running.
            assert exe.status is ExecutionStatus.Running
            # The catalog Status column mirrors it.
            assert ml._retrieve_rid(execution.execution_rid)["Status"] == "Running"
            assert execution.working_dir.exists()
            assert execution.working_dir.is_dir()

        # After context exit, the authoritative SQLite status is Stopped.
        assert execution.status is ExecutionStatus.Stopped

        # Execution_Duration (algorithm phase) is populated on the SQLite
        # registry row AND projected into the catalog row — both must be
        # set by the clean-exit path. Download_Duration is also set
        # because _initialize_execution ran during create_execution.
        assert execution.stop_time is not None, "stop_time must be set after __exit__"
        catalog_row = ml._retrieve_rid(execution.execution_rid)
        assert catalog_row["Status"] == "Stopped"
        assert catalog_row["Execution_Duration"] is not None, (
            "catalog Execution_Duration column must be populated after "
            "__exit__ (regression: previously stayed null because "
            "__exit__ wrote stop_time but not duration)"
        )
        assert catalog_row["Download_Duration"] is not None, (
            "catalog Download_Duration must be populated by _initialize_execution timing (PR 2 download phase)"
        )

        # Upload finalizes the catalog-visible lifecycle; after upload we
        # expect the SQLite status to have advanced (pending_upload or
        # uploaded depending on how the current upload pipeline is wired
        # relative to this task). We don't assert a specific terminal
        # state here — later tasks (E5/G-series) will refine.
        execution.commit_output_assets()

        # After upload, Upload_Duration is populated.
        catalog_row = ml._retrieve_rid(execution.execution_rid)
        assert catalog_row["Upload_Duration"] is not None, (
            "catalog Upload_Duration must be populated by commit_output_assets timing (PR 2 upload phase)"
        )

        # The execution's metadata files were uploaded.
        metadata_files = get_execution_metadata_files(ml, execution.execution_rid)
        assert "configuration.json" in metadata_files
        assert "uv.lock" in metadata_files

    def test_execution_manual_start_stop(self, basic_execution):
        """``execution_start()`` / ``execution_stop()`` cycle status correctly.

        Imperative counterpart of the context-manager flow used by
        ``with ml.create_execution(...) as exe:``. Required by code paths
        that can't use a ``with`` block (e.g., the multirun parent execution
        managed by an atexit handler in ``runner._complete_parent_execution``).
        Each call must drive the documented state-machine transition:

            execution_start()           → Created  → Running
            execution_stop()            → Running  → Stopped
            commit_output_assets()  → Stopped  → Pending_Upload → Uploaded

        Regression guard: prior to the fix in commit
        "fix(execution): execution_start/stop transition status",
        ``execution_start()`` only wrote ``start_time`` and left status at
        ``Created``, so ``execution_stop()``'s subsequent
        ``update_status(Stopped)`` raised ``InvalidTransitionError`` for
        ``Created → Stopped``. The multirun parent path crashed in
        production before this test was strengthened.
        """
        execution = basic_execution
        ml = execution._ml_object

        execution.execution_start()
        assert get_execution_status(ml, execution.execution_rid) == "Running"

        execution.execution_stop()
        assert get_execution_status(ml, execution.execution_rid) == "Stopped"

        execution.commit_output_assets()
        assert get_execution_status(ml, execution.execution_rid) == "Uploaded"

    def test_notebook_lifecycle_auto_stops_running(self, workflow_terms, test_workflow):
        """commit_output_assets() auto-stops a still-Running execution.

        Regression test for the notebook code path. ``run_notebook()``
        returns ``(ml, execution, config)`` to the user with the execution
        in status ``Running`` (it calls ``execution_start()`` internally).
        The user's notebook cells run, doing work, and the last cell calls
        ``execution.commit_output_assets()`` directly — no
        ``execution_stop()`` call between them, since notebooks have no
        natural ``__exit__`` hook for the kernel-managed cell flow.

        Before this fix, ``commit_output_assets()`` only handled
        Stopped → Pending_Upload, and a Running-status execution either
        crashed inside the upload (state machine rejected its terminal
        transitions) or the exception handler tried Created/Running →
        Failed which is illegal from Created. Now ``commit_output_assets()``
        auto-calls ``execution_stop()`` if the execution is still Running.

        Tested flow (mirrors ``run_notebook`` + last-cell ``upload``):

            create_execution         status=Created
            execution_start()        status=Running
            (user work in cells)
            commit_output_assets status=Uploaded   # auto-stops first
        """
        ml = workflow_terms

        notebook_config = ExecutionConfiguration(
            description="Notebook execution (regression test)",
            workflow=test_workflow,
        )
        execution = ml.create_execution(notebook_config)
        assert get_execution_status(ml, execution.execution_rid) == "Created"

        # run_notebook() does this internally before returning to the user.
        execution.execution_start()
        assert get_execution_status(ml, execution.execution_rid) == "Running"

        # Notebook user code runs in cells here. We simulate "user did
        # something but did not call execution_stop()" — the typical
        # notebook pattern.

        # Final cell: upload directly. Must succeed without a separate
        # execution_stop() call because notebooks have no __exit__ hook.
        execution.commit_output_assets()
        assert get_execution_status(ml, execution.execution_rid) == "Uploaded"

    def test_additive_upload_after_uploaded(self, basic_execution):
        """A second ``commit_output_assets()`` call ships newly-staged assets.

        Models the runner-harness pattern: a notebook kernel finishes its
        cells and runs ``commit_output_assets()`` (kernel-side, status
        moves to Uploaded). The runner then knows about additional assets
        only it could safely produce — typically Hydra's job log, which
        has a write-race when registered kernel-side because Hydra's
        FileHandler keeps appending to the file during the kernel's own
        upload pass. The runner registers those additional assets against
        the same execution and calls ``commit_output_assets()`` again.

        The state machine's documented Uploaded → Pending_Upload edge
        permits this; ``commit_output_assets()`` auto-takes the
        transition when there are pending manifest entries, and is a
        no-op when there aren't.

        Tested flow (mirrors ``run_notebook`` outer harness):

            kernel:   create_execution → ... → commit_output_assets()
                      status: Uploaded
            runner:   register more assets via asset_file_path()
                      commit_output_assets()
                      status: Uploaded (cycled through Pending_Upload)
        """
        # Phase 1: kernel-style upload. with-block handles
        # Created → Running → Stopped; commit_output_assets finalizes
        # the lifecycle to Uploaded.
        with basic_execution.execute() as execution:
            create_test_asset(execution, "kernel_output.txt", "kernel content")
        first_report = basic_execution.commit_output_assets()
        assert get_execution_status(basic_execution._ml_object, basic_execution.execution_rid) == "Uploaded"
        assert first_report.per_table["deriva-ml/Execution_Asset"]["uploaded"] == 1

        # Phase 2: runner-style additive upload. Stage another asset
        # against the same execution, call upload again. The state
        # machine takes Uploaded → Pending_Upload → Uploaded.
        create_test_asset(basic_execution, "runner_output.txt", "runner content")
        second_report = basic_execution.commit_output_assets()
        assert get_execution_status(basic_execution._ml_object, basic_execution.execution_rid) == "Uploaded"
        # Only the runner's newly-staged asset uploads on the second
        # call (the kernel's asset is already settled in the catalog).
        assert second_report.per_table["deriva-ml/Execution_Asset"]["uploaded"] == 1

        # Phase 3: a third call with nothing pending is a no-op — must
        # not cycle the state machine, must not raise. The per-call
        # report reflects the no-op view (the free-function path
        # short-circuits and returns the manifest's uploaded view);
        # the cumulative manifest reflects both prior uploads.
        third_report = basic_execution.commit_output_assets()
        assert get_execution_status(basic_execution._ml_object, basic_execution.execution_rid) == "Uploaded"
        # Both prior uploads (kernel + runner) surface in the manifest view.
        cumulative = basic_execution.uploaded_assets
        assert len(cumulative["deriva-ml/Execution_Asset"]) == 2
        assert third_report.per_table["deriva-ml/Execution_Asset"]["uploaded"] == 2


# =============================================================================
# TestExecutionAssets - Asset Upload/Download Tests
# =============================================================================


class TestExecutionAssets:
    """Tests for asset upload and download operations."""

    def test_stage_and_upload_assets(self, basic_execution):
        """Staged assets get file paths and manifest entries, then upload with progress callbacks."""
        from deriva_ml import UploadProgress

        progress_updates = []

        def progress_callback(progress: UploadProgress) -> None:
            progress_updates.append({"phase": progress.phase, "message": progress.message})

        with basic_execution.execute() as execution:
            asset_path = create_test_asset(execution, "model1.txt", "Model 1")
            assert asset_path.exists()
            assert asset_path.asset_name == "Execution_Asset"
            assert "Model_File" in asset_path.asset_types

            create_test_asset(execution, "model2.txt", "Model 2")

            # A description passed to asset_file_path is stored in the manifest.
            described = execution.asset_file_path(
                MLAsset.execution_asset,
                "predictions.csv",
                asset_types=ExecAssetType.model_file,
                description="Model predictions on test set",
            )
            described.write_text("pred1,pred2")
            entry = execution._get_manifest().assets["Execution_Asset/predictions.csv"]
            assert entry.description == "Model predictions on test set"

        basic_execution.commit_output_assets(progress_callback=progress_callback)
        uploaded = basic_execution.uploaded_assets
        assert len(uploaded["deriva-ml/Execution_Asset"]) == 3

        assert len(progress_updates) > 0, "Progress callback should have been invoked"
        for update in progress_updates:
            assert "phase" in update
            assert "message" in update

    def test_asset_roundtrip(self, basic_execution, tmp_path):
        """An uploaded asset downloads with its bytes and types, and its input/output roles are listed."""
        ml = basic_execution._ml_object

        with basic_execution.execute() as execution:
            create_test_asset(execution, "downloadable.txt", "Download me")

        basic_execution.commit_output_assets()
        uploaded = basic_execution.uploaded_assets
        asset_rid = uploaded["deriva-ml/Execution_Asset"][0].asset_rid

        # list_asset_executions: only the producing execution so far.
        executions = ml.list_asset_executions(asset_rid)
        assert len(executions) == 1
        assert executions[0].execution_rid == basic_execution.execution_rid
        assert len(ml.list_asset_executions(asset_rid, asset_role="Output")) == 1
        assert len(ml.list_asset_executions(asset_rid, asset_role="Input")) == 0

        # Download it in a new execution: bytes and asset types survive the round trip.
        download_execution = ml.create_execution(
            ExecutionConfiguration(description="Download Test", workflow=basic_execution.configuration.workflow)
        )
        download_dir = tmp_path / "download"
        download_dir.mkdir()
        downloaded = download_execution.download_asset(asset_rid, download_dir, update_catalog=False)
        assert downloaded.exists()
        assert downloaded.name == "downloadable.txt"
        assert downloaded.read_text() == "Download me"
        assert "Model_File" in downloaded.asset_types

        # An execution that takes the asset as input adds an Input association.
        input_execution = ml.create_execution(
            ExecutionConfiguration(
                description="Input Test",
                workflow=basic_execution.configuration.workflow,
                assets=[asset_rid],
            )
        )
        assert len(ml.list_asset_executions(asset_rid)) == 2
        output_only = ml.list_asset_executions(asset_rid, asset_role="Output")
        assert [e.execution_rid for e in output_only] == [basic_execution.execution_rid]
        input_only = ml.list_asset_executions(asset_rid, asset_role="Input")
        assert [e.execution_rid for e in input_only] == [input_execution.execution_rid]

    def test_asset_file_path_with_relative_path(self, basic_execution, tmp_path, monkeypatch):
        """Relative paths resolve to absolute ones, so the staged asset survives a cwd change.

        This is important when the current working directory changes (e.g., in
        Hydra workflows). Covers both the default symlink mode and ``copy_file=True``.
        """
        original_cwd = Path.cwd()
        source_dir = tmp_path / "source"
        (source_dir / "subdir").mkdir(parents=True)
        (source_dir / "subdir" / "relative_test.txt").write_text("Test content for relative path")
        (source_dir / "copy_test.txt").write_text("Content to copy")

        monkeypatch.chdir(source_dir)
        with basic_execution.execute() as execution:
            linked = execution.asset_file_path(
                MLAsset.execution_asset,
                Path("subdir/relative_test.txt"),
                asset_types=ExecAssetType.model_file,
            )
            assert linked.exists(), "Asset path should exist"
            assert linked.read_text() == "Test content for relative path"

            copied = execution.asset_file_path(
                MLAsset.execution_asset,
                Path("copy_test.txt"),
                asset_types=ExecAssetType.model_file,
                copy_file=True,
            )
            assert copied.exists()
            assert not copied.is_symlink(), "copy_file=True should produce a regular file"
            assert copied.read_text() == "Content to copy"

            # The symlink points to an absolute path, so it still works from another directory.
            monkeypatch.chdir(original_cwd)
            assert linked.exists(), "Asset path should still exist after cwd change"
            assert linked.read_text() == "Test content for relative path"


# =============================================================================
# TestAssetCaching - Asset Cache Tests
# =============================================================================


class TestAssetCaching:
    """Tests for per-asset checksum-based caching."""

    def test_download_asset_cache_modes(self, basic_execution, tmp_path):
        """``use_cache=False`` leaves no cache; the first cached download fills it and the second hits it."""
        ml = basic_execution._ml_object
        workflow = basic_execution.configuration.workflow

        with basic_execution.execute() as execution:
            create_test_asset(execution, "weights.bin", "large model weights")
        basic_execution.commit_output_assets()
        asset_rid = basic_execution.uploaded_assets["deriva-ml/Execution_Asset"][0].asset_rid

        def download(description: str, name: str, use_cache: bool) -> Path:
            exe = ml.create_execution(ExecutionConfiguration(description=description, workflow=workflow))
            dest = tmp_path / name
            dest.mkdir()
            return exe.download_asset(asset_rid, dest, update_catalog=False, use_cache=use_cache)

        cache_assets_dir = ml.cache_dir / "assets"

        # use_cache=False: a regular file, and no cache directory entries.
        plain = download("No Cache Download", "plain", use_cache=False)
        assert plain.exists()
        assert not plain.is_symlink(), "Without cache, file should be a regular file"
        assert plain.read_text() == "large model weights"
        assert not cache_assets_dir.exists() or list(cache_assets_dir.iterdir()) == []

        # First download with use_cache=True (cache miss — downloads and caches)
        miss = download("Cache Miss Download", "miss", use_cache=True)
        assert miss.exists()
        assert miss.is_symlink(), "After cache miss, file should be symlinked from cache"
        assert miss.read_text() == "large model weights"

        cache_entries = list(cache_assets_dir.iterdir())
        assert len(cache_entries) == 1
        assert cache_entries[0].name.startswith(asset_rid)
        cached_file = cache_entries[0] / "weights.bin"
        assert cached_file.exists()
        assert not cached_file.is_symlink(), "Cached file itself should not be a symlink"
        assert cached_file.read_text() == "large model weights"

        # Second download with use_cache=True (cache hit — symlinks without download)
        hit = download("Cache Hit Download", "hit", use_cache=True)
        assert hit.is_symlink(), "Cache hit should produce a symlink"
        assert hit.resolve() == cached_file.resolve()
        assert hit.read_text() == "large model weights"
        assert len(list(cache_assets_dir.iterdir())) == 1

    def test_asset_specs_in_configuration(self, basic_execution):
        """Plain RID strings in ``assets`` are not cached; ``AssetSpec(cache=True)`` is, alone or mixed."""
        ml = basic_execution._ml_object
        workflow = basic_execution.configuration.workflow

        with basic_execution.execute() as execution:
            create_test_asset(execution, "cached.txt", "I am cached")
            create_test_asset(execution, "uncached.txt", "I am not cached")
        basic_execution.commit_output_assets()
        rids = {
            ml._retrieve_rid(u.asset_rid)["Filename"]: u.asset_rid
            for u in basic_execution.uploaded_assets["deriva-ml/Execution_Asset"]
        }
        cached_rid, uncached_rid = rids["cached.txt"], rids["uncached.txt"]

        cache_assets_dir = ml.cache_dir / "assets"

        # A plain RID string does not cache.
        plain_execution = ml.create_execution(
            ExecutionConfiguration(description="Plain RID Test", workflow=workflow, assets=[uncached_rid])
        )
        asset_path = plain_execution.asset_paths["Execution_Asset"][0]
        assert asset_path.exists()
        assert not asset_path.is_symlink(), "Plain RID should not produce a symlink"
        assert not cache_assets_dir.exists() or list(cache_assets_dir.iterdir()) == []

        # AssetSpec(cache=True) is downloaded and cached during initialization.
        cache_execution = ml.create_execution(
            ExecutionConfiguration(
                description="Config Cache Test", workflow=workflow, assets=[AssetSpec(rid=cached_rid, cache=True)]
            )
        )
        asset_path = cache_execution.asset_paths["Execution_Asset"][0]
        assert asset_path.exists()
        assert asset_path.is_symlink(), "Asset from config with cache=True should be symlinked"
        assert asset_path.read_text() == "I am cached"
        assert len(list(cache_assets_dir.iterdir())) == 1

        # Mixed: only the cache=True asset is a symlink; no second cache entry appears.
        mixed_execution = ml.create_execution(
            ExecutionConfiguration(
                description="Mixed Cache Test",
                workflow=workflow,
                assets=[AssetSpec(rid=cached_rid, cache=True), uncached_rid],
            )
        )
        paths = mixed_execution.asset_paths["Execution_Asset"]
        assert len(paths) == 2
        assert next(p for p in paths if p.asset_rid == cached_rid).is_symlink(), "Cached asset should be a symlink"
        assert not next(p for p in paths if p.asset_rid == uncached_rid).is_symlink(), (
            "Uncached asset should be a regular file"
        )
        assert len(list(cache_assets_dir.iterdir())) == 1

    def test_two_inputs_same_filename_do_not_collide(self, workflow_terms, test_workflow):
        """Two input assets sharing a Filename land at disjoint RID-keyed paths.

        Regression test for the silent-overwrite bug where
        ``_initialize_execution`` keyed the per-asset download directory by
        ``asset_table`` only. Two assets in the same table with the same
        catalog ``Filename`` (a common case for ``predictions.csv`` from
        parallel multirun children) overwrote each other on disk while both
        ``AssetFilePath`` entries silently pointed at the same bytes.

        The fix keys the directory by ``asset_rid`` so the layout is
        ``<working_dir>/<exec_rid>/downloaded-assets/<asset_table>/<asset_rid>/<Filename>``
        — collision-free by construction.

        Proves: (1) both files exist with their original bytes, (2)
        ``execution.asset_paths`` reports two distinct paths, (3) the
        path layout is RID-keyed.
        """
        ml = workflow_terms

        # Create two distinct uploads that produce two Execution_Asset
        # rows whose Filename is identical. Two separate executions, both
        # writing a file named "predictions.csv" with different bytes —
        # mirrors the multirun-children-emit-prediction-CSV failure mode.
        upload_a = ml.create_execution(
            ExecutionConfiguration(
                description="Producer A",
                workflow=test_workflow,
            )
        )
        with upload_a.execute() as exe:
            asset_path = exe.asset_file_path(
                MLAsset.execution_asset,
                "ProducerA/predictions.csv",
                asset_types=ExecAssetType.model_file,
            )
            with asset_path.open("w") as f:
                f.write("producer-a-bytes")
        upload_a.commit_output_assets()
        uploaded_a = upload_a.uploaded_assets
        rid_a = uploaded_a["deriva-ml/Execution_Asset"][0].asset_rid

        upload_b = ml.create_execution(
            ExecutionConfiguration(
                description="Producer B",
                workflow=test_workflow,
            )
        )
        with upload_b.execute() as exe:
            asset_path = exe.asset_file_path(
                MLAsset.execution_asset,
                "ProducerB/predictions.csv",
                asset_types=ExecAssetType.model_file,
            )
            with asset_path.open("w") as f:
                f.write("producer-b-bytes")
        upload_b.commit_output_assets()
        uploaded_b = upload_b.uploaded_assets
        rid_b = uploaded_b["deriva-ml/Execution_Asset"][0].asset_rid

        # Sanity: two distinct RIDs sharing the same catalog Filename is
        # the precondition the bug needed to bite.
        assert rid_a != rid_b
        assert ml._retrieve_rid(rid_a)["Filename"] == "predictions.csv"
        assert ml._retrieve_rid(rid_b)["Filename"] == "predictions.csv"

        # Now configure a downstream execution that consumes BOTH assets.
        # Under the old code, the second download landed on the same path
        # as the first and silently overwrote it.
        consumer = ml.create_execution(
            ExecutionConfiguration(
                description="Consumer",
                workflow=test_workflow,
                assets=[rid_a, rid_b],
            )
        )

        paths = consumer.asset_paths["Execution_Asset"]
        assert len(paths) == 2, "Both input assets must be reported"

        path_a = next(p for p in paths if p.asset_rid == rid_a)
        path_b = next(p for p in paths if p.asset_rid == rid_b)

        # (1) The two AssetFilePath objects point at distinct files on disk.
        assert Path(path_a.file_name) != Path(path_b.file_name), (
            "Two input assets must not share a file_name path "
            "(this is the regression — old code keyed dest_dir by table only)"
        )

        # (2) Each file exists and contains the bytes its producer wrote;
        # the second download did not overwrite the first.
        assert path_a.exists()
        assert path_b.exists()
        with Path(path_a.file_name).open() as f:
            assert f.read() == "producer-a-bytes"
        with Path(path_b.file_name).open() as f:
            assert f.read() == "producer-b-bytes"

        # (3) The on-disk layout matches the documented contract:
        # <working_dir>/<exec_rid>/downloaded-assets/<asset_table>/<asset_rid>/<Filename>.
        # Assert against the structural shape — no hardcoded RIDs.
        for path, rid in [(path_a, rid_a), (path_b, rid_b)]:
            file_path = Path(path.file_name)
            assert file_path.name == "predictions.csv"
            assert file_path.parent.name == rid, (
                f"Expected per-asset directory keyed by asset_rid={rid}, got {file_path.parent.name}"
            )
            assert file_path.parent.parent.name == "Execution_Asset"
            assert file_path.parent.parent.parent.name == "downloaded-assets"
            assert file_path.parent.parent.parent.parent.name == consumer.execution_rid


# =============================================================================
# TestExecutionDatasets - Dataset Operations Tests
# =============================================================================


class TestExecutionDatasets:
    """Tests for dataset operations within executions."""

    def test_create_dataset_in_execution(self, basic_execution):
        """Test creating a dataset within an execution.

        Under the authorship-canonical provenance model, an output edge (this
        execution *produced* the dataset) is recorded solely via
        ``Dataset_Version.Execution`` — NOT in ``Dataset_Execution`` (which is
        the input-only edge table). So no ``Dataset_Execution`` row exists for
        the produced dataset, and the producing execution is resolved via
        ``_producer_of_dataset``.
        """
        with basic_execution.execute() as execution:
            # Use "File" which is a standard dataset type
            dataset = execution.create_dataset(
                dataset_types=["File"],
                description="Dataset created in execution",
            )
            assert dataset is not None
            assert dataset.dataset_rid is not None
            # No Dataset_Execution (input-edge) row is written for an output.
            ml = execution._ml_object
            pb = ml.pathBuilder().schemas[ml.ml_schema]
            ds_exec = pb.Dataset_Execution
            query = ds_exec.filter(ds_exec.Dataset == dataset.dataset_rid)
            links = list(query.entities().fetch())
            assert links == []
            # Producer is recorded via Dataset_Version.Execution.
            assert ml._producer_of_dataset(dataset.dataset_rid) == execution.execution_rid

    def test_execution_with_dataset_and_outputs(self, demo_catalog):
        """A complete execution: dataset input, output asset, output dataset, commit."""
        ml = demo_catalog.ml
        dataset = demo_catalog.dataset_description.dataset

        workflow = ml.create_workflow(
            name="Integration Test Workflow",
            workflow_type="Test Workflow",
            description="Full integration test",
        )
        config = ExecutionConfiguration(
            datasets=[DatasetSpec(rid=dataset.dataset_rid, version=dataset.current_version)],
            description="Integration Test Execution",
            workflow=workflow,
        )
        execution = ml.create_execution(config)

        with execution.execute() as exe:
            # The input dataset is available; DatasetCollection supports RID-keyed lookup.
            assert len(exe.datasets) == 1
            assert exe.datasets[dataset.dataset_rid].dataset_rid == dataset.dataset_rid

            create_test_asset(exe, "integration_output.txt", "Integration test output")

            new_dataset = exe.create_dataset(
                dataset_types=["File"],
                description="Output dataset from integration test",
            )
            assert new_dataset is not None

        execution.commit_output_assets()
        assert "deriva-ml/Execution_Asset" in execution.uploaded_assets

        # Phase 2 lifecycle: commit_output_assets → Uploaded (legacy Completed).
        assert get_execution_status(ml, execution.execution_rid) == "Uploaded"

    def test_execution_with_multiple_datasets(self, demo_catalog):
        """An execution can take several dataset specifications."""
        ml = demo_catalog.ml

        all_datasets = list(ml.find_datasets())
        assert len(all_datasets) >= 2

        workflow = ml.create_workflow(
            name="Multi-Dataset Test",
            workflow_type="Test Workflow",
            description="Test multiple datasets",
        )
        config = ExecutionConfiguration(
            datasets=[DatasetSpec(rid=ds.dataset_rid, version=ds.current_version) for ds in all_datasets[:2]],
            description="Multi-Dataset Execution",
            workflow=workflow,
        )

        execution = ml.create_execution(config)
        with execution.execute() as exe:
            assert len(exe.datasets) == 2


# =============================================================================
# TestExecutionFeatures - Feature Management Tests
# =============================================================================


class TestExecutionFeatures:
    """Tests for feature record management within executions."""

    def test_add_features(self, demo_catalog):
        """Feature records added in an execution are uploaded on commit."""
        ml = demo_catalog.ml
        ml.create_feature(
            "Subject",
            "TestScore",
            metadata=[ColumnDefinition(name="Score", type=BuiltinTypes.int2, nullok=False)],
        )

        # Feature record class - dynamically generated with Subject and Score fields.
        # Feature_Name has a default, so we only need Subject and Score.
        SubjectTestScoreFeature = ml.feature_record_class("Subject", "TestScore")

        subjects = list(ml.pathBuilder().schemas[ml.default_schema].Subject.entities().fetch())
        assert len(subjects) >= 3

        workflow = ml.create_workflow(
            name="Feature Test Workflow",
            workflow_type="Test Workflow",
            description="A test workflow for feature testing",
        )
        execution = ml.create_execution(ExecutionConfiguration(description="Feature Test", workflow=workflow))

        with execution.execute() as exe:
            features = [
                SubjectTestScoreFeature(Subject=s["RID"], Score=(i + 1) * 10)  # type: ignore[call-arg]
                for i, s in enumerate(subjects[:3])
            ]
            exe.add_features(features)

        execution.commit_output_assets()

        # Phase 2 lifecycle: commit_output_assets advances Stopped → Pending_Upload → Uploaded.
        assert get_execution_status(ml, execution.execution_rid) == "Uploaded"
        # The three values reached the catalog.
        values = list(ml.feature_values("Subject", "TestScore"))
        assert sorted(v.Score for v in values) == [10, 20, 30]


# =============================================================================
# TestExecutionDryRun - Dry Run Mode Tests
# =============================================================================


class TestExecutionDryRun:
    """Tests for dry run mode (no catalog writes)."""

    def test_dry_run_no_catalog_write(self, workflow_terms, test_workflow):
        """Test that dry run mode doesn't write to catalog."""
        ml = workflow_terms

        config = ExecutionConfiguration(
            description="Dry Run Test",
            workflow=test_workflow,
        )

        # Get execution count before
        pb = ml.pathBuilder().schemas[ml.ml_schema]
        executions_before = len(list(pb.Execution.entities().fetch()))

        # Create dry run execution
        execution = ml.create_execution(config, dry_run=True)

        with execution.execute() as exe:
            create_test_asset(exe, "dry_run.txt", "Should not upload")

        # In dry run, upload should not create catalog entries
        execution.commit_output_assets()

        # Execution count should be the same (dry run uses fake RID)
        executions_after = len(list(pb.Execution.entities().fetch()))
        # Verify execution count didn't increase (dry run doesn't create records)
        assert executions_after == executions_before


# =============================================================================
# TestExecutionErrors - Error Handling Tests
# =============================================================================


class TestExecutionErrors:
    """Tests for error handling in executions."""

    def test_execution_errors(self, basic_execution, test_workflow, tmp_path):
        """Invalid inputs raise: a bad asset RID, a missing table, no workflow, and a non-Dataset "dataset"."""
        ml = basic_execution._ml_object

        with basic_execution.execute() as execution:
            with pytest.raises(Exception):  # Could be DerivaMLException or HTTP error
                execution.download_asset("invalid-rid", tmp_path)

            with pytest.raises(DerivaMLException):
                execution.table_path("NonExistentTable")

        # An execution requires a workflow.
        with pytest.raises(DerivaMLException, match="Workflow must be specified"):
            ml.create_execution(ExecutionConfiguration(description="No Workflow"))

        # A configured dataset must be a Dataset row; the workflow's RID is not.
        with pytest.raises(DerivaMLException, match="not a dataset"):
            ml.create_execution(
                ExecutionConfiguration(
                    description="Not a dataset",
                    workflow=test_workflow,
                    datasets=[DatasetSpec(rid=basic_execution.workflow_rid, version="0.1.0")],
                )
            )


# =============================================================================
# TestExecutionNesting - Execution Nesting Tests
# =============================================================================


@pytest.fixture(scope="module")
def nesting(ground_states, tmp_path_factory, request):
    """One catalog with every parent/child shape the nesting tests read.

    The tests below only read these executions (and the dry-run test writes
    nothing), so the scenario is built once per module on a private lease;
    teardown fails the module if the catalog's snaptime moved.

    Yields:
        A namespace with ``ml``, ``workflow`` and the executions:
        ``pair`` (parent, child; sequence 0), ``by_rid`` (parent, child; added
        by RID, sequence 1), ``ordered`` (parent, children at sequences 0-2),
        ``chain`` (grandparent, parent, child), ``parallel`` (parent,
        children with null sequence) and ``solo`` (not nested).
    """
    lease = ground_states.lease("empty", tmp_path_factory.mktemp("nesting"))
    try:
        ml = lease.ml
        ml.add_term(vc.asset_type, "Test Model", description="Model for our Test workflow")
        ml.add_term(vc.workflow_type, "Test Workflow", description="A ML Workflow that uses Deriva ML API")
        workflow = ml.create_workflow(
            name="Test Workflow",
            workflow_type="Test Workflow",
            description="A test workflow for execution testing",
        )

        def new(description: str):
            return ml.create_execution(ExecutionConfiguration(description=description, workflow=workflow))

        pair = SimpleNamespace(parent=new("Parent Execution (Sweep)"), child=new("Child Execution (Run 1)"))
        pair.parent.add_nested_execution(pair.child, sequence=0)

        by_rid = SimpleNamespace(parent=new("Parent"), child=new("Child"))
        by_rid.parent.add_nested_execution(by_rid.child.execution_rid, sequence=1)

        ordered = SimpleNamespace(parent=new("Parent Sweep"), children=[new(f"Child Run {i}") for i in range(3)])
        for i, child in enumerate(ordered.children):
            ordered.parent.add_nested_execution(child, sequence=i)

        chain = SimpleNamespace(grandparent=new("Grandparent"), parent=new("Parent"), child=new("Child"))
        chain.grandparent.add_nested_execution(chain.parent, sequence=0)
        chain.parent.add_nested_execution(chain.child, sequence=0)

        parallel = SimpleNamespace(
            parent=new("Parallel Parent"), children=[new(f"Parallel Child {i}") for i in range(3)]
        )
        for child in parallel.children:
            parallel.parent.add_nested_execution(child, sequence=None)

        solo = new("Lookup Test")

        before = lease.snaptime()
        yield SimpleNamespace(
            ml=ml,
            workflow=workflow,
            pair=pair,
            by_rid=by_rid,
            ordered=ordered,
            chain=chain,
            parallel=parallel,
            solo=solo,
        )
        after = lease.snaptime()
    finally:
        ground_states.release(lease)
    if after != before:
        pytest.fail(f"{request.module.__name__} modified its shared nesting scenario (snaptime {before} -> {after})")


def nested_rows(ml: DerivaML, parent_rid: str) -> list[dict]:
    """Return the ``Execution_Execution`` rows whose parent is ``parent_rid``.

    Args:
        ml: The ``DerivaML`` bound to the catalog.
        parent_rid: RID of the parent execution.

    Returns:
        The association rows.

    Example:
        >>> rows = nested_rows(ml, parent.execution_rid)  # doctest: +SKIP
    """
    exec_exec = ml.pathBuilder().schemas[ml.ml_schema].Execution_Execution
    return list(exec_exec.filter(exec_exec.Execution == parent_rid).entities().fetch())


class TestExecutionNesting:
    """Tests for execution nesting (parent-child relationships), reading the ``nesting`` scenario."""

    def test_add_nested_execution(self, nesting):
        """Adding a nested execution records the association with its sequence."""
        pair = nesting.pair
        rows = nested_rows(nesting.ml, pair.parent.execution_rid)

        assert len(rows) == 1
        assert rows[0]["Nested_Execution"] == pair.child.execution_rid
        assert rows[0]["Sequence"] == 0

    def test_add_nested_execution_by_rid(self, nesting):
        """A nested execution can be added by RID instead of by object."""
        rows = nested_rows(nesting.ml, nesting.by_rid.parent.execution_rid)

        assert len(rows) == 1
        assert rows[0]["Nested_Execution"] == nesting.by_rid.child.execution_rid
        assert rows[0]["Sequence"] == 1

    def test_add_multiple_nested_executions(self, nesting):
        """Several nested executions keep their sequence numbers."""
        rows = nested_rows(nesting.ml, nesting.ordered.parent.execution_rid)

        assert len(rows) == 3
        assert sorted(r["Sequence"] for r in rows) == [0, 1, 2]

    def test_list_execution_children(self, nesting):
        """Children are listed in sequence order (hierarchy queries live on ExecutionRecord per R2.1)."""
        ordered = nesting.ordered
        children = list(ordered.parent.execution_record.list_execution_children())

        assert [c.execution_rid for c in children] == [c.execution_rid for c in ordered.children]

    def test_list_execution_parents(self, nesting):
        """Parents are listed from the child's perspective."""
        pair = nesting.pair
        parents = list(pair.child.execution_record.list_execution_parents())

        assert [p.execution_rid for p in parents] == [pair.parent.execution_rid]

    def test_list_execution_children_recurse(self, nesting):
        """Non-recursive listing returns direct children only; recursive returns all descendants."""
        chain = nesting.chain
        direct_children = list(chain.grandparent.execution_record.list_execution_children(recurse=False))
        assert [c.execution_rid for c in direct_children] == [chain.parent.execution_rid]

        all_descendants = list(chain.grandparent.execution_record.list_execution_children(recurse=True))
        assert sorted(d.execution_rid for d in all_descendants) == sorted(
            [chain.parent.execution_rid, chain.child.execution_rid]
        )

    def test_list_execution_parents_recurse(self, nesting):
        """Non-recursive listing returns the direct parent only; recursive returns all ancestors."""
        chain = nesting.chain
        direct_parents = list(chain.child.execution_record.list_execution_parents(recurse=False))
        assert [p.execution_rid for p in direct_parents] == [chain.parent.execution_rid]

        all_ancestors = list(chain.child.execution_record.list_execution_parents(recurse=True))
        assert sorted(a.execution_rid for a in all_ancestors) == sorted(
            [chain.parent.execution_rid, chain.grandparent.execution_rid]
        )

    def test_is_nested(self, nesting):
        """Only an execution with a parent is nested."""
        assert nesting.solo.is_nested() is False
        assert nesting.pair.parent.is_nested() is False  # Parent is not nested
        assert nesting.pair.child.is_nested() is True  # Child is nested

    def test_is_parent(self, nesting):
        """Only an execution with children is a parent."""
        assert nesting.solo.is_parent() is False
        assert nesting.pair.parent.is_parent() is True  # Parent has children
        assert nesting.pair.child.is_parent() is False  # Child has no children

    def test_lookup_execution(self, nesting):
        """lookup_execution returns a lightweight ExecutionRecord."""
        looked_up = nesting.ml.lookup_execution(nesting.solo.execution_rid)

        assert looked_up.execution_rid == nesting.solo.execution_rid
        assert looked_up.description == "Lookup Test"

    def test_nested_execution_null_sequence(self, nesting):
        """Nested executions added without a sequence (parallel) have a null sequence."""
        rows = nested_rows(nesting.ml, nesting.parallel.parent.execution_rid)

        assert len(rows) == 3
        assert all(r["Sequence"] is None for r in rows)

    def test_dry_run_add_nested_execution(self, nesting):
        """Dry run mode doesn't write nesting records."""
        ml = nesting.ml
        parent_exec = ml.create_execution(
            ExecutionConfiguration(description="Dry Run Parent", workflow=nesting.workflow), dry_run=True
        )
        child_exec = ml.create_execution(
            ExecutionConfiguration(description="Dry Run Child", workflow=nesting.workflow), dry_run=True
        )

        # This should not write to catalog
        parent_exec.add_nested_execution(child_exec, sequence=0)

        # Both executions use DRY_RUN_RID, so no association row can exist for it.
        assert nested_rows(ml, parent_exec.execution_rid) == []
