"""Live-catalog tests for ``DerivaML.lookup_lineage``.

Builds several data-flow scenarios against a real catalog and walks the
lineage of a leaf dataset back to its root execution. All scenarios are built
once per module, on one private catalog, by the ``lineage_world`` fixture; every
test only reads it (the fixture's teardown fails the module if the catalog
changed).

The server-side member-producer join is pinned against the URL-length bug
class (tk-023) by
``tests/unit/execution/test_producers_of_dataset_members.py``; the live member
test here runs the same join on a real catalog.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from deriva_ml import FileSpec
from deriva_ml import MLVocab as vc
from deriva_ml.dataset.aux_classes import DatasetSpec, DatasetVersion, VersionPart
from deriva_ml.execution.execution_configuration import ExecutionConfiguration
from deriva_ml.execution.lineage import LineageResult


def _make_subject(ml, name: str) -> str:
    """Insert one Subject row so Image assets can satisfy its FK.

    Args:
        ml: DerivaML instance.
        name: Subject name.

    Returns:
        The new Subject's RID.
    """
    return list(ml._domain_path().tables["Subject"].insert([{"Name": name}]))[0]["RID"]


def _build_chain(ml) -> SimpleNamespace:
    """exe1 -> ds1 -> exe2 -> ds2 under one workflow.

    Args:
        ml: DerivaML instance on a private catalog.

    Returns:
        Namespace with ``exe1``, ``ds1``, ``exe2``, ``ds2`` RIDs.
    """
    ml.add_term(vc.dataset_type, "LineageTest", description="Lineage smoke")
    ml.add_term(vc.workflow_type, "Lineage Test", description="Lineage smoke")
    wf = ml.create_workflow(
        name="Lineage smoke workflow", workflow_type="Lineage Test", description="Lineage smoke test workflow"
    )

    exe1 = ml.create_execution(ExecutionConfiguration(workflow=wf, description="lineage exe1"))
    ds1 = exe1.create_dataset(
        dataset_types="LineageTest", description="lineage smoke ds1", version=DatasetVersion(1, 0, 0)
    )
    exe2 = ml.create_execution(
        ExecutionConfiguration(
            workflow=wf,
            description="lineage exe2",
            datasets=[DatasetSpec(rid=ds1.dataset_rid, version=ds1.current_version)],
        ),
    )
    ds2 = exe2.create_dataset(
        dataset_types="LineageTest", description="lineage smoke ds2", version=DatasetVersion(1, 0, 0)
    )
    return SimpleNamespace(exe1=exe1.execution_rid, ds1=ds1.dataset_rid, exe2=exe2.execution_rid, ds2=ds2.dataset_rid)


def _build_member_producers(ml, stage) -> SimpleNamespace:
    """tk-018: a dataset whose MEMBER assets were produced by a different execution than versioned it.

    Shape::

        exec_src  -> DS_SRC (source dataset)
        exec_up   consumes DS_SRC, produces an Image asset (member producer)
        DS_IM     version-produced by exec_ds, members = exec_up's Image asset

    Args:
        ml: DerivaML instance on a private catalog.
        stage: Directory for staging asset files.

    Returns:
        Namespace with ``ds_im``, ``exec_up``, ``exec_ds`` and ``ds_src`` RIDs.
    """
    ml.add_term(vc.dataset_type, "TK018Source", description="TK-018 source dataset type")
    ml.add_term(vc.dataset_type, "TK018Image", description="TK-018 image-like dataset type")
    ml.add_term(vc.workflow_type, "TK018 Lineage Test", description="TK-018 lineage smoke")
    wf = ml.create_workflow(
        name="TK018 member-asset lineage workflow",
        workflow_type="TK018 Lineage Test",
        description="TK-018 member-asset traversal smoke test",
    )

    exec_src = ml.create_execution(ExecutionConfiguration(workflow=wf, description="tk018 exec_src"))
    with exec_src.execute():
        ds_src = exec_src.create_dataset(
            dataset_types="TK018Source", description="tk018 source dataset", version=DatasetVersion(1, 0, 0)
        )
    exec_src.commit_output_assets()

    subject_rid = _make_subject(ml, "tk018-subject")
    exec_up = ml.create_execution(
        ExecutionConfiguration(
            workflow=wf,
            description="tk018 exec_up (image asset producer)",
            datasets=[DatasetSpec(rid=ds_src.dataset_rid, version=ds_src.current_version)],
        ),
    )
    image_file = stage / "tk018_image.txt"
    image_file.write_text("tk018 image asset content")
    with exec_up.execute():
        exec_up.asset_file_path("Image", image_file, Subject=subject_rid)
    exec_up.commit_output_assets()

    image_entries = exec_up.uploaded_assets.get(f"{ml.default_schema}/Image", [])
    assert image_entries, (
        f"exec_up did not produce any Image rows in {ml.default_schema}/Image; "
        f"uploaded keys: {list(exec_up.uploaded_assets.keys())}"
    )
    asset_rid = image_entries[0].asset_rid

    ml.add_dataset_element_type("Image")

    # DS_IM's Dataset_Version.Execution = exec_ds, while the Image's
    # Image_Execution Output producer = exec_up.
    exec_ds = ml.create_execution(ExecutionConfiguration(workflow=wf, description="tk018 exec_ds (dataset assembler)"))
    with exec_ds.execute():
        ds_im = exec_ds.create_dataset(
            dataset_types="TK018Image",
            description="tk018 image-like dataset versioned by exec_ds",
            version=DatasetVersion(1, 0, 0),
        )
        ds_im.add_dataset_members({"Image": [asset_rid]}, description="tk018: add exec_up's Image asset as member")
    exec_ds.commit_output_assets()
    assert exec_ds.execution_rid != exec_up.execution_rid
    return SimpleNamespace(
        ds_im=ds_im.dataset_rid,
        exec_up=exec_up.execution_rid,
        exec_ds=exec_ds.execution_rid,
        ds_src=ds_src.dataset_rid,
    )


def _build_consumed_version(ml) -> SimpleNamespace:
    """tk-020: a dataset consumed at v1 and later released to v2 by another execution.

    Shape::

        exec_v1  produces D@1.0.0
        exec_mid consumes D@1.0.0, produces DS_OUT
        exec_v2  later releases D to 2.0.0 via mark_dev + release

    Args:
        ml: DerivaML instance on a private catalog.

    Returns:
        Namespace with ``ds_out``, ``exec_v1`` and ``exec_v2`` RIDs.
    """
    ml.add_term(vc.dataset_type, "TK020Consumed", description="TK-020 consumed dataset type")
    ml.add_term(vc.dataset_type, "TK020Output", description="TK-020 output dataset type")
    ml.add_term(vc.workflow_type, "TK020 Lineage Test", description="TK-020 consumed-version smoke")
    wf = ml.create_workflow(
        name="TK020 consumed-version lineage workflow",
        workflow_type="TK020 Lineage Test",
        description="TK-020 consumed-version regression test",
    )

    exec_v1 = ml.create_execution(ExecutionConfiguration(workflow=wf, description="tk020 exec_v1 (D@1.0.0 producer)"))
    d = exec_v1.create_dataset(
        dataset_types="TK020Consumed", description="tk020 dataset D, v1", version=DatasetVersion(1, 0, 0)
    )
    # The DatasetSpec pins the CONSUMED version so Dataset_Execution.Dataset_Version
    # points at the 1.0.0 Dataset_Version row (exec_v1's row).
    exec_mid = ml.create_execution(
        ExecutionConfiguration(
            workflow=wf,
            description="tk020 exec_mid (consumer of D@v1, producer of DS_OUT)",
            datasets=[DatasetSpec(rid=d.dataset_rid, version=d.current_version)],
        ),
    )
    ds_out = exec_mid.create_dataset(
        dataset_types="TK020Output", description="tk020 DS_OUT produced by exec_mid", version=DatasetVersion(1, 0, 0)
    )

    # mark_dev opens a dev period; release promotes it and stamps
    # Dataset_Version.Execution = exec_v2 for the new version 2.0.0.
    exec_v2 = ml.create_execution(
        ExecutionConfiguration(workflow=wf, description="tk020 exec_v2 (D mutator, v2 producer)")
    )
    d.mark_dev(description="tk020: exec_v2 opens dev period on D", execution=exec_v2)
    d.release(bump=VersionPart.major, description="tk020: exec_v2 releases D@2.0.0", execution=exec_v2)
    assert exec_v1.execution_rid != exec_v2.execution_rid
    return SimpleNamespace(ds_out=ds_out.dataset_rid, exec_v1=exec_v1.execution_rid, exec_v2=exec_v2.execution_rid)


def _build_add_files(ml, stage) -> SimpleNamespace:
    """tk-024: a dataset registered by ``add_files`` over 60 local files.

    Args:
        ml: DerivaML instance on a private catalog.
        stage: Directory for staging the local files.

    Returns:
        Namespace with ``src_dataset`` and ``reg_exec`` RIDs.
    """
    n_files = 60  # enough that the OLD code would attach >=60 consumed_assets
    ml.add_term(vc.dataset_type, "TK024Source", description="TK-024 source dataset type")
    ml.add_term(vc.workflow_type, "TK024 AddFiles Test", description="TK-024 add_files lineage smoke")
    wf = ml.create_workflow(
        name="TK024 add_files lineage workflow",
        workflow_type="TK024 AddFiles Test",
        description="TK-024: add_files dataset has no per-file consumed_assets in lineage",
    )

    files_dir = stage / "tk024_source"
    files_dir.mkdir()
    for i in range(n_files):
        (files_dir / f"tk024_file_{i:04d}.txt").write_text(f"tk024 source file {i}\n")

    exe_reg = ml.create_execution(
        ExecutionConfiguration(workflow=wf, description="tk024 exe_reg (add_files registration)")
    )
    specs = list(FileSpec.create_filespecs(files_dir, description="tk024 source file"))
    assert len(specs) == n_files, f"Expected {n_files} FileSpecs, got {len(specs)}"
    root_dataset = exe_reg.add_files(specs, dataset_types="TK024Source")
    return SimpleNamespace(src_dataset=root_dataset.dataset_rid, reg_exec=exe_reg.execution_rid)


def _insert_versionless_dataset(ml) -> str:
    """Insert a bare ``Dataset`` row with no ``Dataset_Version`` row, through the path builder.

    Args:
        ml: DerivaML instance on a private catalog.

    Returns:
        The new Dataset's RID.
    """
    rows = ml.pathBuilder().schemas["deriva-ml"].tables["Dataset"].insert([{"Description": "lineage orphan smoke"}])
    return list(rows)[0]["RID"]


@pytest.fixture(scope="module")
def lineage_world(ground_states, tmp_path_factory, request) -> SimpleNamespace:
    """Build every lineage scenario once on a private ``empty`` catalog.

    Args:
        ground_states: Session ground-state manager.
        tmp_path_factory: Pytest temp-dir factory.
        request: Pytest request, for the module name in the failure message.

    Yields:
        Namespace with ``ml`` and one sub-namespace per scenario (``chain``,
        ``members``, ``consumed``, ``add_files``) plus ``orphan`` (a dataset
        RID). The catalog is deleted at module teardown, and the module fails
        if a test wrote to it.
    """
    lease = ground_states.lease("empty", tmp_path_factory.mktemp("lineage-live"))
    try:
        ml = lease.ml
        stage = tmp_path_factory.mktemp("lineage-stage")
        world = SimpleNamespace(
            ml=ml,
            chain=_build_chain(ml),
            members=_build_member_producers(ml, stage),
            consumed=_build_consumed_version(ml),
            add_files=_build_add_files(ml, stage),
            orphan=_insert_versionless_dataset(ml),
        )
        before = lease.snaptime()
        yield world
        after = lease.snaptime()
    finally:
        ground_states.release(lease)
    if after != before:
        pytest.fail(f"{request.module.__name__} modified its shared catalog (snaptime {before} -> {after})")


def _executions_in(node) -> set[str]:
    """Every execution RID anywhere in a lineage tree.

    Args:
        node: A ``LineageNode`` (or ``None``).

    Returns:
        The set of execution RIDs under ``node``.
    """
    if node is None:
        return set()
    seen = {node.execution.rid}
    for parent in node.parents:
        seen |= _executions_in(parent)
    return seen


def test_lookup_lineage_two_execution_chain(lineage_world):
    """exe1 -> ds1 -> exe2 -> ds2; walk from ds2 back to exe1."""
    chain = lineage_world.chain
    result = lineage_world.ml.lookup_lineage(chain.ds2)

    assert isinstance(result, LineageResult)
    assert result.walked_complete is True
    assert result.cycle_detected is False
    assert result.root.type == "Dataset"
    assert result.root.rid == chain.ds2

    # Producing execution of ds2 is exe2.
    assert result.root.producing_execution is not None
    assert result.root.producing_execution.rid == chain.exe2
    assert result.lineage is not None
    assert result.lineage.execution.rid == chain.exe2

    # exe2 consumed ds1.
    assert chain.ds1 in {ds.rid for ds in result.lineage.consumed_datasets}

    # exe1 should appear as a parent of exe2.
    assert chain.exe1 in {p.execution.rid for p in result.lineage.parents}
    assert result.executions_visited >= 2


def test_lookup_lineage_descends_into_member_asset_producers(lineage_world):
    """tk-018: lookup_lineage(dataset) reaches the source the dataset's MEMBER
    assets were produced from, even when a different execution versioned the
    dataset.

    Assert: lookup_lineage(DS_IM) surfaces exec_up as a parent (reached via the
    member assets), and exec_up's consumed DS_SRC appears under it.
    """
    members = lineage_world.members
    result = lineage_world.ml.lookup_lineage(members.ds_im)

    assert isinstance(result, LineageResult)
    assert result.root.type == "Dataset"
    assert result.root.rid == members.ds_im

    # The member-producer (exec_up) is reachable as a parent directly under the
    # root version-producer node.
    assert result.lineage is not None
    parent_rids = {p.execution.rid for p in result.lineage.parents}
    assert members.exec_up in parent_rids, f"member-producer {members.exec_up} not surfaced; parents were {parent_rids}"

    # And from exec_up the walk reaches the source dataset DS_SRC it consumed.
    up_node = next(p for p in result.lineage.parents if p.execution.rid == members.exec_up)
    consumed_src = {d.rid for d in up_node.consumed_datasets}
    assert members.ds_src in consumed_src, (
        f"source dataset {members.ds_src} not reached via member-producer; consumed were {consumed_src}"
    )


def test_lookup_lineage_dataset_with_no_producer(lineage_world):
    """A Dataset with no Dataset_Version row at all has no producer."""
    result = lineage_world.ml.lookup_lineage(lineage_world.orphan)
    assert result.root.type == "Dataset"
    assert result.root.producing_execution is None
    assert result.lineage is None
    assert result.walked_complete is True


def test_lookup_lineage_reflects_consumed_version_not_latest(lineage_world):
    """A dataset consumed at v1 must contribute v1's producers to lineage even
    after it is mutated to v2 by a different execution (tk-020 Gap 1).

    Assert: lookup_lineage(DS_OUT) surfaces exec_v1 (the consumed-version
    producer of D) and does NOT surface exec_v2 (the later producer stamped on
    D@2.0.0).
    """
    consumed = lineage_world.consumed
    result = lineage_world.ml.lookup_lineage(consumed.ds_out)
    seen = _executions_in(result.lineage)

    assert consumed.exec_v1 in seen, f"consumed-version producer {consumed.exec_v1} missing; saw {seen}"
    assert consumed.exec_v2 not in seen, f"latest-version producer {consumed.exec_v2} leaked into lineage; saw {seen}"
    assert result.cycle_detected is False


def test_add_files_lineage_has_no_per_file_asset_bloat(lineage_world):
    """tk-024: lookup_lineage of an add_files-registered dataset shows the
    registration execution with ZERO consumed_assets (no per-file File Inputs)
    and the source dataset as its single consumed dataset; the self-loop
    (dataset is both produced and consumed) does not flag a cycle.
    """
    add_files = lineage_world.add_files
    result = lineage_world.ml.lookup_lineage(add_files.src_dataset)

    assert result.cycle_detected is False
    assert result.lineage is not None
    # The registration execution is the producer of the source dataset.
    assert result.root.producing_execution is not None
    reg_node = result.lineage
    assert reg_node.execution.rid == add_files.reg_exec

    # No per-file File Inputs on the registration execution.
    assert reg_node.consumed_assets == [], f"expected zero consumed_assets, got {len(reg_node.consumed_assets)}"
    # The source dataset is recorded as the one consumed dataset (the input edge).
    consumed = {d.rid for d in reg_node.consumed_datasets}
    assert add_files.src_dataset in consumed, (
        f"source dataset {add_files.src_dataset} not in consumed_datasets {consumed}"
    )
