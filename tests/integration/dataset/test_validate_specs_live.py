"""Live-catalog smoke tests for the validation methods.

Each test builds its own small dataset on a private ``empty_ml`` catalog and
exercises both ``validate_dataset_specs`` and
``validate_execution_configuration`` against real catalog state.
"""

from __future__ import annotations

from deriva_ml import MLVocab as vc
from deriva_ml.asset.aux_classes import AssetSpec
from deriva_ml.dataset.aux_classes import DatasetSpec, DatasetVersion
from deriva_ml.dataset.validation import (
    DatasetSpecValidationReport,
    ExecutionConfigurationValidationReport,
)
from deriva_ml.execution.execution_configuration import ExecutionConfiguration


def _make_dataset(empty_ml) -> tuple[str, str]:
    """Create a minimal dataset and return (rid, version_str)."""
    empty_ml.add_term(vc.dataset_type, "ValidateTest", description="Validate smoke")
    empty_ml.add_term(vc.workflow_type, "Validate Test", description="Validate smoke")

    wf = empty_ml.create_workflow(
        name="Validate smoke workflow",
        workflow_type="Validate Test",
        description="Validate smoke workflow",
    )
    exe = empty_ml.create_execution(
        ExecutionConfiguration(workflow=wf, description="validate smoke exe"),
    )
    ds = exe.create_dataset(
        dataset_types="ValidateTest",
        description="validate smoke dataset",
        version=DatasetVersion(1, 0, 0),
    )
    return ds.dataset_rid, "1.0.0"


def test_validate_dataset_specs_live_valid(empty_ml):
    rid, version = _make_dataset(empty_ml)
    report = empty_ml.validate_dataset_specs(
        specs=[
            DatasetSpec(rid=rid, version=version),
        ]
    )
    assert isinstance(report, DatasetSpecValidationReport)
    assert report.all_valid is True
    assert report.results[0].dataset_name == "validate smoke dataset"


def test_validate_dataset_specs_live_bad_version_lists_available(empty_ml):
    rid, _ = _make_dataset(empty_ml)
    report = empty_ml.validate_dataset_specs(
        specs=[
            DatasetSpec(rid=rid, version="9.9.9"),
        ]
    )
    assert report.all_valid is False
    r = report.results[0]
    assert r.reasons == ["version_not_found"]
    assert r.available_versions is not None
    assert "1.0.0" in r.available_versions


def test_validate_dataset_specs_live_unknown_rid(empty_ml, demo_catalog):
    """A RID that exists only in another catalog is not found here.

    The RID is a demo dataset's, taken from ``demo_catalog``; the ``empty``
    catalog is a smaller ground state that never issued it. (A RID deleted from
    this catalog is no good: the server keeps resolving it.)
    """
    foreign_rid = demo_catalog.dataset_description.dataset.dataset_rid
    report = empty_ml.validate_dataset_specs(
        specs=[
            DatasetSpec(rid=foreign_rid, version="1.0.0"),
        ]
    )
    assert report.all_valid is False
    assert "rid_not_found" in report.results[0].reasons


def test_validate_execution_configuration_live_full(empty_ml):
    rid, version = _make_dataset(empty_ml)
    # create_workflow is a pure constructor; persist via _add_workflow
    # so the Workflow has a real RID that the validator can resolve.
    wf = empty_ml.create_workflow(
        name="Validate composite workflow",
        workflow_type="Validate Test",
        description="composite smoke",
    )
    wf = wf.model_copy(update={"workflow_rid": empty_ml._add_workflow(wf)})
    config = ExecutionConfiguration(
        workflow=wf,
        datasets=[DatasetSpec(rid=rid, version=version)],
    )
    report = empty_ml.validate_execution_configuration(config)
    assert isinstance(report, ExecutionConfigurationValidationReport)
    assert report.all_valid is True
    assert report.workflow_result is not None
    assert report.workflow_result.valid is True


def test_validate_execution_configuration_live_workflow_rid_is_dataset(empty_ml):
    """Pointing the workflow at a dataset RID surfaces as not_a_workflow."""
    rid, version = _make_dataset(empty_ml)
    wf = empty_ml.create_workflow(
        name="Validate composite workflow",
        workflow_type="Validate Test",
        description="composite smoke",
    )
    # Mutate the wf object so its workflow_rid points at the dataset (no catalog
    # round-trip — composite validator only reads config.workflow.workflow_rid).
    wf_swapped = wf.model_copy(update={"workflow_rid": rid})
    config = ExecutionConfiguration(workflow=wf_swapped)
    report = empty_ml.validate_execution_configuration(config)
    assert report.all_valid is False
    assert report.workflow_result is not None
    assert report.workflow_result.reasons == ["not_a_workflow"]
    assert report.workflow_result.actual_table == "Dataset"


def test_validate_execution_configuration_live_cross_spec_duplicate(empty_ml):
    rid, version = _make_dataset(empty_ml)
    wf = empty_ml.create_workflow(
        name="Validate composite workflow",
        workflow_type="Validate Test",
        description="composite smoke",
    )
    config = ExecutionConfiguration(
        workflow=wf,
        datasets=[
            DatasetSpec(rid=rid, version=version),
            DatasetSpec(rid=rid, version=version),
        ],
    )
    report = empty_ml.validate_execution_configuration(config)
    assert any(i.issue == "duplicate_rid" for i in report.cross_spec_issues)
    assert report.all_valid is False


def test_validate_execution_configuration_live_assets(empty_ml):
    """An AssetSpec pointing at a non-asset RID surfaces as not_an_asset.

    The workflow's own RID is the "wrong-shape" target, so a known non-asset
    RID is always available. create_workflow is a pure constructor; persist
    via _add_workflow so the Workflow has a real RID the AssetSpec can reference.
    """
    empty_ml.add_term(vc.workflow_type, "Validate Test", description="Validate smoke")
    wf = empty_ml.create_workflow(
        name="Validate asset workflow",
        workflow_type="Validate Test",
        description="asset smoke",
    )
    wf = wf.model_copy(update={"workflow_rid": empty_ml._add_workflow(wf)})
    config = ExecutionConfiguration(
        workflow=wf,
        assets=[AssetSpec(rid=wf.workflow_rid)],
    )
    report = empty_ml.validate_execution_configuration(config)
    assert report.all_valid is False
    asset_r = report.asset_results[0]
    assert asset_r.valid is False
    assert "not_an_asset" in asset_r.reasons
    assert asset_r.actual_table == "Workflow"
