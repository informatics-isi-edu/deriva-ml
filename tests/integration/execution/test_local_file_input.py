"""Provenance Contract — live local-file input asset (LocalFile) test.

Section E4 of the test plan (docs/reference/provenance-contract-test-plan.md):
a LocalFile input is registered as a File and its dataset is recorded as the
execution's input (one Dataset_Execution edge, not a per-file File_Execution
row), and is not downloaded (a reference, not a Hatrac asset).

The server-free tests (bare string is always a RID, path routing, public
exports) are in ``tests/unit/execution/test_local_file_input.py``.
"""

from __future__ import annotations

from deriva_ml import MLVocab as vc  # noqa: N812
from deriva_ml.asset.aux_classes import LocalFile
from deriva_ml.execution.execution_configuration import ExecutionConfiguration
from deriva_ml.execution.provenance_enforcement import _execution_has_input


def test_E4_localfile_input_registered_and_linked_as_input(empty_ml, tmp_path):
    """E4 — A LocalFile in assets= is registered as a File dataset and recorded
    as a Dataset_Execution input edge for the execution.

    The file is referenced, not uploaded; provenance is recorded via a
    Dataset_Execution row (one edge per dataset) rather than a per-file
    File_Execution Input row.  The execution is input-complete via that edge.
    """
    ml = empty_ml
    ml.add_term(vc.workflow_type, "LocalFile Test Workflow", description="local-file input test")
    workflow = ml.create_workflow(name="localfile_test", workflow_type="LocalFile Test Workflow")

    # A real local file on disk.
    src = tmp_path / "labels.csv"
    src.write_text("subject,label\nsubject-a,0\n")

    config = ExecutionConfiguration(
        description="Consumes a local file",
        workflow=workflow,
        assets=[LocalFile(path=str(src))],
    )

    exe = ml.create_execution(config)
    exec_rid = exe.execution_rid

    # The LocalFile input is registered via add_files, which records ONE
    # Dataset_Execution input edge (the file's dataset) rather than a per-file
    # File_Execution Input row.  The execution must be input-complete via that edge.
    pb = ml.pathBuilder()

    # No per-file File_Execution Input row from the LocalFile registration.
    fe = pb.schemas[ml.ml_schema].File_Execution
    fe_inputs = [r for r in fe.filter(fe.Execution == exec_rid).entities().fetch() if r.get("Asset_Role") == "Input"]
    assert fe_inputs == [], "LocalFile input must not create a per-file File_Execution Input row"

    # A Dataset_Execution input edge exists (the LocalFile's dataset).
    de = pb.schemas[ml.ml_schema].Dataset_Execution
    de_rows = list(de.filter(de.Execution == exec_rid).entities().fetch())
    assert de_rows, "LocalFile input must be recorded as a Dataset_Execution input edge"

    # The execution is input-complete (no unknown-provenance sentinel needed).
    assert _execution_has_input(ml_instance=ml, execution_rid=exec_rid) is True
