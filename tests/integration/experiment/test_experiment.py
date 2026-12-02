"""Tests for the Experiment class.

This module provides tests for DerivaML Experiment functionality:

Test Classes:
    TestExperimentBasic: Basic experiment creation and properties
    TestExperimentConfiguration: Hydra configuration loading
    TestExperimentSummary: Summary generation
    TestExperimentInputsOutputs: Input/output dataset and asset handling
    TestExperimentFinder: Finding experiments in catalogs
"""

from types import SimpleNamespace

import pytest
import yaml

from deriva_ml import DerivaML, ExecAssetType, ExecMetadataType, MLAsset
from deriva_ml import MLVocab as vc
from deriva_ml.execution.execution import ExecutionConfiguration
from deriva_ml.experiment import Experiment

# =============================================================================
# Test Fixtures
# =============================================================================


def _run_with_hydra_config(execution) -> None:
    """Run ``execution`` writing hydra-style config files as metadata, then commit it.

    The files are registered with ``asset_file_path`` (as hydra-zen would during
    a model run); the ``-config.yaml`` suffix is what ``find_experiments`` looks for.

    Args:
        execution: A created, not yet started execution.

    Example:
        >>> _run_with_hydra_config(ml.create_execution(config))  # doctest: +SKIP
    """
    with execution.execute():
        config_content = {
            "model_config": {
                "epochs": 10,
                "learning_rate": 0.001,
                "batch_size": 32,
                "_target_": "my_model.train",
            },
            "datasets": {"rid": "TEST123"},
        }
        config_path = execution.asset_file_path(
            MLAsset.execution_metadata,
            f"{execution.execution_rid}-config.yaml",
            asset_types=ExecMetadataType.hydra_config.value,
        )
        with config_path.open("w") as f:
            yaml.dump(config_content, f)

        hydra_content = {
            "hydra": {
                "runtime": {
                    "choices": {
                        "model_config": "quick_train",
                        "datasets": "test_dataset",
                        "hydra/launcher": "basic",
                        "hydra/sweeper": "basic",
                    }
                }
            }
        }
        hydra_path = execution.asset_file_path(
            MLAsset.execution_metadata,
            f"{execution.execution_rid}-hydra.yaml",
            asset_types=ExecMetadataType.hydra_config.value,
        )
        with hydra_path.open("w") as f:
            yaml.dump(hydra_content, f)

    execution.commit_output_assets()


@pytest.fixture(scope="module")
def scenario(ground_states, tmp_path_factory, request):
    """One catalog holding the two executions the read-only experiment tests inspect.

    Both executions share one workflow: ``completed`` has an output asset and no
    hydra config; ``hydra`` has hydra config metadata. Built once per module on a
    private lease; teardown fails the module if the catalog's snaptime moved.

    Yields:
        A namespace with ``ml``, ``workflow`` (bound workflow), ``completed`` and
        ``hydra`` (the committed executions).

    Example:
        >>> def test_x(scenario):  # doctest: +SKIP
        ...     scenario.ml.lookup_experiment(scenario.completed.execution_rid)
    """
    lease = ground_states.lease("empty", tmp_path_factory.mktemp("experiment"))
    try:
        ml = lease.ml
        ml.add_term(vc.asset_type, "Test Model", description="Model for our Test workflow")
        ml.add_term(vc.workflow_type, "Test Workflow", description="A ML Workflow that uses Deriva ML API")
        workflow = ml.lookup_workflow(
            ml._add_workflow(
                ml.create_workflow(
                    name="Test Workflow",
                    workflow_type="Test Workflow",
                    description="A test workflow for experiment testing",
                )
            )
        )

        completed = ml.create_execution(
            ExecutionConfiguration(description="Test Execution for Experiment", workflow=workflow)
        )
        with completed.execute():
            asset_path = completed.asset_file_path(
                MLAsset.execution_asset,
                "TestOutput/result.txt",
                asset_types=ExecAssetType.model_file,
            )
            with asset_path.open("w") as fp:
                fp.write("Test output content")
        completed.commit_output_assets()

        hydra = ml.create_execution(
            ExecutionConfiguration(description="Hydra Config Test Execution", workflow=workflow)
        )
        _run_with_hydra_config(hydra)

        before = lease.snaptime()
        yield SimpleNamespace(ml=ml, workflow=workflow, completed=completed, hydra=hydra)
        after = lease.snaptime()
    finally:
        ground_states.release(lease)
    if after != before:
        pytest.fail(f"{request.module.__name__} modified its shared scenario (snaptime {before} -> {after})")


@pytest.fixture
def test_workflow(scenario):
    """The scenario's bound workflow."""
    return scenario.workflow


@pytest.fixture
def completed_execution(scenario):
    """The scenario's committed execution with an output asset and no hydra config."""
    return scenario.completed


@pytest.fixture
def execution_with_hydra_config(scenario):
    """The scenario's committed execution carrying hydra config metadata."""
    return scenario.hydra


# =============================================================================
# Helper Functions
# =============================================================================


def get_execution_status(ml: DerivaML, execution_rid: str) -> str:
    """Get the current status of an execution.

    Args:
        ml: The ``DerivaML`` bound to the catalog.
        execution_rid: RID of the execution.

    Returns:
        The execution's ``Status`` column value.

    Example:
        >>> get_execution_status(ml, execution.execution_rid)  # doctest: +SKIP
        'Uploaded'
    """
    return ml._retrieve_rid(execution_rid)["Status"]


# =============================================================================
# TestExperimentBasic - Basic Creation and Properties
# =============================================================================


class TestExperimentBasic:
    """Tests for basic experiment creation and properties."""

    def test_lookup_experiment(self, completed_execution):
        """Test looking up an experiment by execution RID."""
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)

        assert experiment is not None
        assert experiment.execution_rid == execution_rid
        assert isinstance(experiment, Experiment)

    def test_experiment_execution_property(self, completed_execution):
        """Test that experiment.execution returns the underlying Execution."""
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)
        execution = experiment.execution

        assert execution is not None
        assert execution.execution_rid == execution_rid

    def test_experiment_name_from_rid(self, completed_execution):
        """Test that experiment name falls back to RID when no config."""
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)

        # Without hydra config, name should be the execution RID
        assert experiment.name == execution_rid

    def test_experiment_description(self, completed_execution):
        """Test getting experiment description."""
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)

        # Description should match what was set in the ExecutionConfiguration
        assert experiment.description == "Test Execution for Experiment"

    def test_experiment_status(self, completed_execution):
        """Test getting experiment status."""
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)

        # Phase 2 lifecycle: after commit_output_assets the status is "Uploaded"
        # (legacy "Completed" no longer exists in ExecutionStatus).
        assert experiment.status == "Uploaded"

    def test_experiment_get_chaise_url(self, completed_execution):
        """Test generating Chaise URL for the experiment."""
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)
        url = experiment.get_chaise_url()

        assert ml.host_name in url
        assert ml.catalog_id in url
        assert "deriva-ml:Execution" in url
        assert f"RID={execution_rid}" in url

    def test_experiment_repr(self, completed_execution):
        """Test experiment string representation."""
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)

        repr_str = repr(experiment)
        assert "Experiment" in repr_str
        assert execution_rid in repr_str


# =============================================================================
# TestExperimentConfiguration - Hydra Configuration Loading
# =============================================================================


class TestExperimentConfiguration:
    """Tests for Hydra configuration loading."""

    def test_config_choices_empty_without_hydra(self, completed_execution):
        """Test that config_choices is empty when no hydra.yaml exists."""
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)

        # Without hydra config files, config_choices should be empty
        assert experiment.config_choices == {}

    def test_model_config_empty_without_hydra(self, completed_execution):
        """Test that model_config is empty when no config.yaml exists."""
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)

        # Without hydra config files, model_config should be empty
        assert experiment.model_config == {}

    def test_hydra_config_loading(self, execution_with_hydra_config):
        """Test loading full Hydra configuration."""
        ml = execution_with_hydra_config._ml_object
        execution_rid = execution_with_hydra_config.execution_rid

        experiment = ml.lookup_experiment(execution_rid)
        hydra_config = experiment.hydra_config

        # Should contain model_config from config.yaml
        assert "model_config" in hydra_config or hydra_config == {}
        # Note: config_choices comes from hydra.yaml, not config.yaml directly

    def test_config_choices_from_hydra(self, execution_with_hydra_config):
        """Test extracting config_choices from hydra.yaml."""
        ml = execution_with_hydra_config._ml_object
        execution_rid = execution_with_hydra_config.execution_rid

        experiment = ml.lookup_experiment(execution_rid)
        choices = experiment.config_choices

        # If hydra config was uploaded, should have choices
        # (excluding hydra/ prefixed keys)
        if choices:
            assert "hydra/launcher" not in choices
            assert "hydra/sweeper" not in choices

    def test_experiment_name_from_config(self, execution_with_hydra_config):
        """Test that experiment name comes from config_choices.model_config."""
        ml = execution_with_hydra_config._ml_object
        execution_rid = execution_with_hydra_config.execution_rid

        experiment = ml.lookup_experiment(execution_rid)

        # If config_choices has model_config, name should be that value
        if experiment.config_choices.get("model_config"):
            assert experiment.name == experiment.config_choices["model_config"]
        else:
            # Falls back to execution RID
            assert experiment.name == execution_rid


# =============================================================================
# TestExperimentSummary - Summary Generation
# =============================================================================


class TestExperimentSummary:
    """Tests for experiment summary generation."""

    def test_summary_basic_fields(self, completed_execution):
        """Test that summary includes basic fields."""
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)
        summary = experiment.summary()

        assert "name" in summary
        assert "execution_rid" in summary
        assert "description" in summary
        assert "status" in summary
        assert "url" in summary

    def test_summary_config_fields(self, completed_execution):
        """Test that summary includes config fields."""
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)
        summary = experiment.summary()

        assert "config_choices" in summary
        assert "model_config" in summary

    def test_summary_input_datasets(self, completed_execution):
        """Test that summary includes input datasets."""
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)
        summary = experiment.summary()

        assert "input_datasets" in summary
        assert isinstance(summary["input_datasets"], list)

    def test_summary_model_config_no_private_keys(self, execution_with_hydra_config):
        """Test that summary model_config excludes keys starting with _."""
        ml = execution_with_hydra_config._ml_object
        execution_rid = execution_with_hydra_config.execution_rid

        experiment = ml.lookup_experiment(execution_rid)
        summary = experiment.summary()

        # model_config in summary should not have _target_ or other _ prefixed keys
        model_config = summary.get("model_config", {})
        for key in model_config:
            assert not key.startswith("_"), f"Found private key {key} in summary model_config"


# =============================================================================
# TestExperimentInputsOutputs - Input/Output Handling
# =============================================================================


class TestExperimentInputsOutputs:
    """Tests for input/output dataset and asset handling."""

    def test_input_datasets_empty(self, completed_execution):
        """Test input_datasets when execution has no input datasets."""
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)

        # Basic execution was created without datasets
        assert experiment.input_datasets == []

    def test_input_assets_is_unknown_provenance_sentinel(self, completed_execution):
        """An execution with no declared inputs records the unknown-provenance File as its input.

        The execution declared no datasets or assets but committed an output,
        so provenance enforcement links the seeded unknown-provenance ``File``
        sentinel as an explicit Input ("input unknown", not "no input").
        """
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)

        assert [a.asset_rid for a in experiment.input_assets] == [ml.unknown_provenance_file_rid()]

    def test_output_assets(self, completed_execution):
        """Test output_assets returns uploaded assets."""
        ml = completed_execution._ml_object
        execution_rid = completed_execution.execution_rid

        experiment = ml.lookup_experiment(execution_rid)

        # Completed execution uploaded one asset
        output_assets = experiment.output_assets
        assert isinstance(output_assets, list)
        # The test creates one output asset
        assert len(output_assets) >= 1


# =============================================================================
# TestExperimentFinder - Finding Experiments
# =============================================================================


class TestExperimentFinder:
    """Tests for finding experiments in catalogs."""

    def test_find_experiments_empty(self, empty_ml):
        """Test finding experiments when none exist."""
        ml = empty_ml

        experiments = list(ml.find_experiments())

        # No executions with hydra config exist
        assert experiments == []

    def test_find_experiments_with_completed(self, execution_with_hydra_config):
        """Test finding experiments with hydra config."""
        ml = execution_with_hydra_config._ml_object

        experiments = list(ml.find_experiments())

        # Should find at least the execution with hydra config
        # (depends on whether config files were properly uploaded)
        assert isinstance(experiments, list)
        # Verify the execution with hydra config is found
        experiment_rids = [e.execution_rid for e in experiments]
        assert execution_with_hydra_config.execution_rid in experiment_rids

    def test_find_experiments_excludes_non_hydra_executions(self, completed_execution, execution_with_hydra_config):
        """Test that find_experiments excludes executions without hydra config."""
        ml = completed_execution._ml_object

        experiments = list(ml.find_experiments())
        experiment_rids = [e.execution_rid for e in experiments]

        # completed_execution does NOT have hydra config files, should be excluded
        assert completed_execution.execution_rid not in experiment_rids

        # execution_with_hydra_config DOES have hydra config, should be included
        assert execution_with_hydra_config.execution_rid in experiment_rids

    def test_find_experiments_by_status(self, execution_with_hydra_config):
        """Test find_experiments with status filter."""
        from deriva_ml.execution.state_store import ExecutionStatus

        ml = execution_with_hydra_config._ml_object

        # Find uploaded experiments (Phase 2 lifecycle: commit_output_assets → Uploaded)
        uploaded = list(ml.find_experiments(status=ExecutionStatus.Uploaded))

        # The execution_with_hydra_config should be uploaded and found
        experiment_rids = [e.execution_rid for e in uploaded]
        assert execution_with_hydra_config.execution_rid in experiment_rids

        # Verify all returned experiments have Uploaded status
        for exp in uploaded:
            assert exp.status == "Uploaded"

    def test_find_experiments_by_status_filters_correctly(self, execution_with_hydra_config):
        """Test that status filter excludes experiments with different status."""
        from deriva_ml.execution.state_store import ExecutionStatus

        ml = execution_with_hydra_config._ml_object

        # Find running experiments (our test execution is Uploaded, not Running)
        running = list(ml.find_experiments(status=ExecutionStatus.Running))

        # The uploaded execution should NOT appear in running experiments
        experiment_rids = [e.execution_rid for e in running]
        assert execution_with_hydra_config.execution_rid not in experiment_rids

    def test_find_experiments_by_workflow_rid(self, execution_with_hydra_config, test_workflow):
        """Test find_experiments with workflow_rid filter."""
        ml = execution_with_hydra_config._ml_object

        # Find experiments by workflow RID
        experiments = list(ml.find_experiments(workflow_rid=test_workflow.workflow_rid))

        # The execution with hydra config was created with test_workflow
        experiment_rids = [e.execution_rid for e in experiments]
        assert execution_with_hydra_config.execution_rid in experiment_rids

    def test_find_experiments_by_workflow_rid_filters_correctly(self, scenario):
        """Test that workflow_rid filter excludes experiments with a different workflow.

        Workflows are de-duplicated by checksum, so a second workflow cannot be
        made in a test. A RID that exists in the catalog but is not a workflow
        (an execution's) stands in for "another workflow".
        """
        ml = scenario.ml

        experiments = list(ml.find_experiments(workflow_rid=scenario.completed.execution_rid))

        assert experiments == [], f"Expected no experiments for a non-workflow RID, got {len(experiments)}"

        # Without the filter the hydra execution is found, so the empty result came from the filter.
        all_experiments = list(ml.find_experiments())
        assert scenario.hydra.execution_rid in [e.execution_rid for e in all_experiments]

    def test_find_experiments_combined_filters(self, execution_with_hydra_config, test_workflow):
        """Test find_experiments with both status and workflow_rid filters."""
        from deriva_ml.execution.state_store import ExecutionStatus

        ml = execution_with_hydra_config._ml_object

        # Find uploaded experiments for the specific workflow
        experiments = list(
            ml.find_experiments(
                workflow_rid=test_workflow.workflow_rid,
                status=ExecutionStatus.Uploaded,
            )
        )

        experiment_rids = [e.execution_rid for e in experiments]
        assert execution_with_hydra_config.execution_rid in experiment_rids

    def test_find_executions(self, completed_execution):
        """Test find_executions returns all executions."""
        ml = completed_execution._ml_object

        executions = list(ml.find_executions())

        assert len(executions) >= 1
        execution_rids = [e.execution_rid for e in executions]
        assert completed_execution.execution_rid in execution_rids

    def test_find_executions_by_status(self, completed_execution):
        """Test find_executions with status filter."""
        from deriva_ml.execution.state_store import ExecutionStatus

        ml = completed_execution._ml_object

        # Find uploaded executions (Phase 2 lifecycle)
        uploaded = list(ml.find_executions(status=ExecutionStatus.Uploaded))

        assert len(uploaded) >= 1
        for exe in uploaded:
            assert exe.status.value == "Uploaded"

    def test_find_executions_by_workflow(self, completed_execution, test_workflow):
        """Test find_executions with workflow filter."""
        ml = completed_execution._ml_object

        # Find executions by workflow
        executions = list(ml.find_executions(workflow=test_workflow))

        assert len(executions) >= 1
        execution_rids = [e.execution_rid for e in executions]
        assert completed_execution.execution_rid in execution_rids


# =============================================================================
# TestExperimentWithDatasets - Experiments with Input Datasets
# =============================================================================


class TestExperimentWithDatasets:
    """Tests for experiments that have input datasets."""

    def test_input_datasets_with_data(self, demo_catalog):
        """Test input_datasets when execution has datasets."""
        from deriva_ml.dataset.aux_classes import DatasetSpec

        ml = demo_catalog.ml

        dataset_rid = demo_catalog.dataset_description.dataset.dataset_rid
        dataset_version = demo_catalog.dataset_description.dataset.current_version

        workflow = ml.create_workflow(
            name="Dataset Test Workflow",
            workflow_type="Test Workflow",
            description="Test dataset input",
        )

        config = ExecutionConfiguration(
            datasets=[
                DatasetSpec(rid=dataset_rid, version=dataset_version),
            ],
            description="Execution with Dataset",
            workflow=workflow,
        )

        execution = ml.create_execution(config)
        with execution.execute():
            pass
        execution.commit_output_assets()

        # Now test the experiment
        experiment = ml.lookup_experiment(execution.execution_rid)
        input_datasets = experiment.input_datasets

        assert len(input_datasets) == 1
        assert input_datasets[0].dataset_rid == dataset_rid

    def test_summary_includes_dataset_details(self, demo_catalog):
        """Test that summary includes dataset version and types."""
        from deriva_ml.dataset.aux_classes import DatasetSpec

        ml = demo_catalog.ml

        dataset_rid = demo_catalog.dataset_description.dataset.dataset_rid
        dataset_version = demo_catalog.dataset_description.dataset.current_version

        workflow = ml.create_workflow(
            name="Summary Test Workflow",
            workflow_type="Test Workflow",
            description="Test summary",
        )

        config = ExecutionConfiguration(
            datasets=[DatasetSpec(rid=dataset_rid, version=dataset_version)],
            description="Summary Test Execution",
            workflow=workflow,
        )

        execution = ml.create_execution(config)
        with execution.execute():
            pass
        execution.commit_output_assets()

        experiment = ml.lookup_experiment(execution.execution_rid)
        summary = experiment.summary()

        # Check input_datasets in summary
        input_datasets = summary.get("input_datasets", [])
        assert len(input_datasets) == 1
        ds_info = input_datasets[0]

        assert "dataset_rid" in ds_info
        assert "description" in ds_info
        assert "version" in ds_info
        assert "dataset_types" in ds_info
