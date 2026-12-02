"""Live-catalog tests for forward lineage + multirun status summary (issue #76).

``find_executions_consuming`` is the forward complement of
``lookup_lineage`` (which walks backward): given a Dataset or asset
RID, which executions CONSUMED it? Needed for "is it safe to delete
this?" questions. ``multirun_status_summary`` aggregates execution
status counts for one workflow in a single query -- the "is the sweep
done?" question.

Builds a two-execution chain, exe1 produces ds1; exe2 consumes ds1 and
produces ds2, plus an Image asset produced by exe_img and consumed by
exe_asset. The scenario is built once per module on a private catalog;
every test only reads it.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from deriva_ml import DerivaML, DerivaMLException
from deriva_ml import MLVocab as vc
from deriva_ml.asset.aux_classes import AssetSpec
from deriva_ml.dataset.aux_classes import DatasetSpec, DatasetVersion
from deriva_ml.execution.execution_configuration import ExecutionConfiguration


@dataclass
class Chain:
    """The catalog and RIDs of the forward-lineage scenario."""

    ml: DerivaML
    wf_rid: str
    exe1_rid: str
    ds1_rid: str
    exe2_rid: str
    ds2_rid: str
    asset_rid: str
    exe_asset_rid: str
    exe_img_rid: str


@pytest.fixture(scope="module")
def chain(ground_states, tmp_path_factory, request) -> Chain:
    """Build exe1 -> ds1 -> exe2 -> ds2, and an Image asset consumed by one execution.

    Args:
        ground_states: Session ground-state manager.
        tmp_path_factory: Pytest temp-dir factory.
        request: Pytest request, for the module name in the failure message.

    Yields:
        The :class:`Chain`; the catalog is deleted at module teardown, and the
        module fails if a test wrote to it.
    """
    lease = ground_states.lease("empty", tmp_path_factory.mktemp("fwd-lineage"))
    try:
        ml = lease.ml
        ml.add_term(vc.dataset_type, "FwdLineageTest", description="Forward lineage smoke")
        ml.add_term(vc.workflow_type, "Fwd Lineage Test", description="Forward lineage smoke")

        wf = ml.create_workflow(
            name="Forward lineage smoke workflow",
            workflow_type="Fwd Lineage Test",
            description="Forward lineage smoke test workflow",
        )

        exe1 = ml.create_execution(ExecutionConfiguration(workflow=wf, description="fwd lineage exe1"))
        ds1 = exe1.create_dataset(
            dataset_types="FwdLineageTest",
            description="fwd lineage smoke ds1",
            version=DatasetVersion(1, 0, 0),
        )

        exe2 = ml.create_execution(
            ExecutionConfiguration(
                workflow=wf,
                description="fwd lineage exe2",
                datasets=[DatasetSpec(rid=ds1.dataset_rid, version=ds1.current_version)],
            ),
        )
        ds2 = exe2.create_dataset(
            dataset_types="FwdLineageTest",
            description="fwd lineage smoke ds2",
            version=DatasetVersion(1, 0, 0),
        )

        # An Image asset produced by exe_img and consumed by exe_asset.
        subject_rid = list(ml._domain_path().tables["Subject"].insert([{"Name": "fwd-lineage-subject"}]))[0]["RID"]
        image_file = tmp_path_factory.mktemp("fwd-lineage-stage") / "fwd_lineage_image.txt"
        image_file.write_text("forward lineage image asset")
        exe_img = ml.create_execution(ExecutionConfiguration(workflow=wf, description="fwd lineage exe_img"))
        with exe_img.execute():
            exe_img.asset_file_path("Image", image_file, Subject=subject_rid)
        exe_img.commit_output_assets()
        asset_rid = exe_img.uploaded_assets[f"{ml.default_schema}/Image"][0].asset_rid
        exe_asset = ml.create_execution(
            ExecutionConfiguration(workflow=wf, description="fwd lineage exe_asset", assets=[AssetSpec(rid=asset_rid)]),
        )

        before = lease.snaptime()
        yield Chain(
            ml=ml,
            # create_workflow returns a LOCAL spec object (no RID -- the catalog
            # row is registered lazily when an execution uses it). Read the
            # registered Workflow RID off the execution row.
            wf_rid=ml._retrieve_rid(exe1.execution_rid)["Workflow"],
            exe1_rid=exe1.execution_rid,
            ds1_rid=ds1.dataset_rid,
            exe2_rid=exe2.execution_rid,
            ds2_rid=ds2.dataset_rid,
            asset_rid=asset_rid,
            exe_asset_rid=exe_asset.execution_rid,
            exe_img_rid=exe_img.execution_rid,
        )
        after = lease.snaptime()
    finally:
        ground_states.release(lease)
    if after != before:
        pytest.fail(f"{request.module.__name__} modified its shared scenario catalog (snaptime {before} -> {after})")


class TestFindExecutionsConsuming:
    def test_consumer_found_producer_excluded(self, chain):
        """exe2 consumed ds1; exe1 (the producer) is not a consumer."""
        rids = {e.execution_rid for e in chain.ml.find_executions_consuming(chain.ds1_rid)}
        assert chain.exe2_rid in rids
        assert chain.exe1_rid not in rids

    def test_unconsumed_dataset_is_safe_to_delete(self, chain):
        """ds2 (leaf) has no consumers -- the 'safe to delete?' answer."""
        assert chain.ml.find_executions_consuming(chain.ds2_rid) == []

    def test_asset_rid_dispatches(self, chain):
        """An asset RID routes through the asset Input-edge path."""
        rids = {e.execution_rid for e in chain.ml.find_executions_consuming(chain.asset_rid)}
        assert chain.exe_asset_rid in rids
        assert chain.exe_img_rid not in rids

    def test_non_artifact_rid_raises(self, chain):
        """A Workflow RID is not lineage-shaped -> clear DerivaMLException."""
        with pytest.raises(DerivaMLException):
            chain.ml.find_executions_consuming(chain.wf_rid)


class TestMultirunStatusSummary:
    def test_counts_match_executions(self, chain):
        """Summary totals agree with find_executions for the workflow."""
        summary = chain.ml.multirun_status_summary(chain.wf_rid)
        assert summary.workflow_rid == chain.wf_rid
        assert summary.total == sum(summary.counts.values())
        listed = list(chain.ml.find_executions(workflow=chain.wf_rid))
        assert summary.total == len(listed) >= 2

    def test_non_workflow_rid_raises(self, chain):
        """A RID that is not a Workflow row raises (no RID literal: a Dataset RID stands in)."""
        with pytest.raises(DerivaMLException):
            chain.ml.multirun_status_summary(chain.ds1_rid)
