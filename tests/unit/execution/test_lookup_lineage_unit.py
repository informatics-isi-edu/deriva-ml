"""Unit tests for ``DerivaML.lookup_lineage``.

These tests mock the catalog-touching primitives (``resolve_rid``,
``_retrieve_rid``, ``lookup_execution``, ``_producer_of_dataset``,
``_producers_of_asset``) and exercise the walk shape, RID-type
detection, depth/cycle/cap behavior, and Pydantic round-tripping. The
``FakeML`` harness lives in ``tests/helpers/provenance.py``.

A live-catalog smoke test lives in
``tests/integration/execution/test_lookup_lineage_live.py`` and is gated on
``DERIVA_HOST``.

Test RIDs come from ``tests.helpers.rids.rid``: the ``RID`` Pydantic type
validates against ERMrest's RID pattern, which its output satisfies.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from deriva_ml.core.exceptions import DerivaMLException
from deriva_ml.core.mixins.execution import ExecutionMixin
from deriva_ml.execution.lineage import LineageNode, LineageResult
from deriva_ml.execution.state_store import ExecutionStatus
from tests.helpers.provenance import (
    FakeML,
    StubAsset,
    StubDataset,
    StubResolved,
    StubTable,
    StubWorkflow,
)
from tests.helpers.rids import rid

# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------


def test_lineage_workflow_rid_raises():
    ml = FakeML()
    ml.add_workflow(rid(1065))
    with pytest.raises(DerivaMLException, match="Workflow"):
        ml.lookup_lineage(rid(1065))


def test_lineage_unknown_rid_raises():
    ml = FakeML()
    with pytest.raises(DerivaMLException, match="Invalid RID"):
        ml.lookup_lineage("NOPE")


def test_lineage_dataset_with_no_producer_returns_empty_walk():
    ml = FakeML()
    ml.add_dataset(rid(1032), description="orphan dataset", producer=None)

    result = ml.lookup_lineage(rid(1032))

    assert isinstance(result, LineageResult)
    assert result.root.type == "Dataset"
    assert result.root.rid == rid(1032)
    assert result.root.producing_execution is None
    assert result.lineage is None
    assert result.executions_visited == 0
    assert result.walked_complete is True


def test_lineage_dataset_one_level_chain():
    """Dataset DS-1 produced by EXE-A which consumed Dataset DS-0 (no producer)."""
    ml = FakeML()
    ml.add_dataset(rid(1031), description="root data", producer=None)
    ml.add_execution(
        rid(1045),
        description="train",
        workflow=StubWorkflow(workflow_rid=rid(1066), name="trainer"),
        input_datasets=[StubDataset(rid(1031), "root data", "0.1.0")],
    )
    ml.add_dataset(rid(1032), description="trained set", producer=rid(1045))

    result = ml.lookup_lineage(rid(1032))

    assert result.root.producing_execution is not None
    assert result.root.producing_execution.rid == rid(1045)
    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1045)
    assert result.lineage.execution.workflow is not None
    assert result.lineage.execution.workflow.name == "trainer"
    assert len(result.lineage.consumed_datasets) == 1
    assert result.lineage.consumed_datasets[0].rid == rid(1031)
    assert result.lineage.parents == []  # DS-0 has no producer
    assert result.executions_visited == 1
    assert result.walked_complete is True


def test_lineage_walk_populates_workflow_checksum():
    """The per-node walk path (_walk_node -> record.workflow) threads checksum (#383).

    Pins the path Codex flagged: _walk_node builds WorkflowSummary from
    record.workflow (a StubWorkflow / Workflow object), not from a raw row
    dict, so checksum must be read off that object's attribute.
    """
    ml = FakeML()
    ml.add_dataset(rid(1031), description="root data", producer=None)
    ml.add_execution(
        rid(1045),
        description="train",
        workflow=StubWorkflow(workflow_rid=rid(1066), name="trainer", checksum="sha256:deadbeef"),
        input_datasets=[StubDataset(rid(1031), "root data", "0.1.0")],
    )
    ml.add_dataset(rid(1032), description="trained set", producer=rid(1045))

    result = ml.lookup_lineage(rid(1032))

    assert result.lineage is not None
    assert result.lineage.execution.workflow is not None
    assert result.lineage.execution.workflow.checksum == "sha256:deadbeef"


def test_lineage_two_level_chain():
    """DS-2 <- EXE-B <- DS-1 <- EXE-A <- DS-0."""
    ml = FakeML()
    ml.add_dataset(rid(1031), producer=None)
    ml.add_execution(
        rid(1045),
        input_datasets=[StubDataset(rid(1031))],
    )
    ml.add_dataset(rid(1032), producer=rid(1045))
    ml.add_execution(
        rid(1046),
        input_datasets=[StubDataset(rid(1032))],
    )
    ml.add_dataset(rid(1033), producer=rid(1046))

    result = ml.lookup_lineage(rid(1033))

    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1046)
    assert len(result.lineage.parents) == 1
    parent = result.lineage.parents[0]
    assert parent.execution.rid == rid(1045)
    assert parent.consumed_datasets[0].rid == rid(1031)
    assert parent.parents == []
    assert result.executions_visited == 2


def test_lineage_depth_zero_returns_only_immediate_producer():
    ml = FakeML()
    ml.add_dataset(rid(1031), producer=None)
    ml.add_execution(rid(1045), input_datasets=[StubDataset(rid(1031))])
    ml.add_dataset(rid(1032), producer=rid(1045))
    ml.add_execution(rid(1046), input_datasets=[StubDataset(rid(1032))])
    ml.add_dataset(rid(1033), producer=rid(1046))

    result = ml.lookup_lineage(rid(1033), depth=0)

    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1046)
    assert result.lineage.parents == []
    assert result.depth_capped is True
    assert result.executions_visited == 1


def test_lineage_depth_one_walks_one_layer():
    ml = FakeML()
    ml.add_dataset(rid(1031), producer=None)
    ml.add_execution(rid(1045), input_datasets=[StubDataset(rid(1031))])
    ml.add_dataset(rid(1032), producer=rid(1045))
    ml.add_execution(rid(1046), input_datasets=[StubDataset(rid(1032))])
    ml.add_dataset(rid(1033), producer=rid(1046))

    result = ml.lookup_lineage(rid(1033), depth=1)

    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1046)
    assert len(result.lineage.parents) == 1
    grandparent = result.lineage.parents[0]
    assert grandparent.execution.rid == rid(1045)
    # depth=1 means: walk one level. EXE-A's parents would be next layer
    # but only if EXE-A had data-flow parents. DS-0 has no producer, so
    # nothing more to walk. Hence depth_capped stays False.
    assert grandparent.parents == []
    assert result.depth_capped is False


def test_lineage_diamond_dag_marks_already_shown():
    """EXE-C consumed two datasets (DS-A, DS-B) both produced by EXE-X."""
    ml = FakeML()
    ml.add_dataset(rid(1042), producer=None)
    ml.add_execution(rid(1049), input_datasets=[StubDataset(rid(1042))])
    ml.add_dataset(rid(1036), producer=rid(1049))
    ml.add_dataset(rid(1037), producer=rid(1049))
    ml.add_execution(
        rid(1047),
        input_datasets=[StubDataset(rid(1036)), StubDataset(rid(1037))],
    )
    ml.add_dataset(rid(1040), producer=rid(1047))

    result = ml.lookup_lineage(rid(1040))

    # Only one EXE-X expansion (the second branch is collapsed).
    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1047)
    assert len(result.lineage.parents) == 1, "diamond should dedupe to one parent edge by RID"
    # EXE-X visited once.
    assert result.executions_visited == 2  # EXE-C, EXE-X
    assert result.cycle_detected is False


def test_lineage_max_executions_cap():
    """Build a 4-deep chain and cap at 2 executions."""
    ml = FakeML()
    ml.add_dataset(rid(1031), producer=None)
    ml.add_execution(rid(1045), input_datasets=[StubDataset(rid(1031))])
    ml.add_dataset(rid(1032), producer=rid(1045))
    ml.add_execution(rid(1046), input_datasets=[StubDataset(rid(1032))])
    ml.add_dataset(rid(1033), producer=rid(1046))
    ml.add_execution(rid(1047), input_datasets=[StubDataset(rid(1033))])
    ml.add_dataset(rid(1034), producer=rid(1047))
    ml.add_execution(rid(1048), input_datasets=[StubDataset(rid(1034))])
    ml.add_dataset(rid(1035), producer=rid(1048))

    result = ml.lookup_lineage(rid(1035), max_executions=2)

    assert result.walked_complete is False
    assert result.executions_visited == 2


def test_lineage_cycle_is_detected_and_marked_already_shown():
    """EXE-A consumes what EXE-B made and EXE-B consumes what EXE-A made.

    The walk must flag ``cycle_detected`` and close the loop with an
    ``already_shown`` node instead of recursing forever. (Ported from the
    retired golden-capture gate, which was the only cover for this path.)
    """
    ml = FakeML()
    ds_a, ds_b, ds_root = rid(0x800), rid(0x801), rid(0x802)
    exe_a, exe_b = rid(0x810), rid(0x811)
    ml.add_dataset(ds_a, producer=exe_b)
    ml.add_execution(exe_a, input_datasets=[StubDataset(ds_a)])
    ml.add_dataset(ds_b, producer=exe_a)
    ml.add_execution(exe_b, input_datasets=[StubDataset(ds_b)])
    ml.add_dataset(ds_root, producer=exe_a)

    result = ml.lookup_lineage(ds_root)

    assert result.cycle_detected is True
    assert result.executions_visited == 2
    assert result.lineage is not None and result.lineage.execution.rid == exe_a
    assert [p.execution.rid for p in result.lineage.parents] == [exe_b]
    closing = result.lineage.parents[0].parents
    assert [(n.execution.rid, n.already_shown) for n in closing] == [(exe_a, True)]


def test_lineage_unresolvable_parent_is_dropped_not_fatal():
    """A parent execution that cannot be looked up is left out of ``parents``.

    ``lookup_execution`` raises for the unregistered producer; the walk
    drops that node and still completes. (Ported from the retired golden-
    capture gate, which was the only cover for this path.)
    """
    ml = FakeML()
    ds_mid, ds_out = rid(0x820), rid(0x821)
    exe_top, unregistered = rid(0x830), rid(0x831)
    ml.add_dataset(ds_mid, producer=unregistered)
    ml.add_execution(exe_top, input_datasets=[StubDataset(ds_mid)])
    ml.add_dataset(ds_out, producer=exe_top)

    result = ml.lookup_lineage(ds_out)

    assert result.lineage is not None and result.lineage.execution.rid == exe_top
    assert result.lineage.parents == []
    assert result.executions_visited == 1
    assert result.walked_complete is True
    assert result.cycle_detected is False


def test_lineage_execution_rid_is_self_root():
    ml = FakeML()
    ml.add_dataset(rid(1031), producer=None)
    ml.add_execution(
        rid(1045),
        description="root execution",
        input_datasets=[StubDataset(rid(1031))],
    )

    result = ml.lookup_lineage(rid(1045))

    assert result.root.type == "Execution"
    assert result.root.rid == rid(1045)
    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1045)
    assert result.executions_visited == 1


def test_lineage_asset_root_walks_via_producer():
    ml = FakeML()
    ml.add_dataset(rid(1031), producer=None)
    ml.add_execution(rid(1045), input_datasets=[StubDataset(rid(1031))])
    ml.add_asset(rid(1067), asset_table="Image", filename="cat.png", producer=rid(1045))

    result = ml.lookup_lineage(rid(1067))

    assert result.root.type == "Asset"
    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1045)


def test_lineage_feature_value_root_walks_via_execution_column():
    ml = FakeML()
    ml.add_dataset(rid(1031), producer=None)
    ml.add_execution(rid(1045), input_datasets=[StubDataset(rid(1031))])
    ml.add_feature_value(rid(1069), producer_execution=rid(1045))

    result = ml.lookup_lineage(rid(1069))

    assert result.root.type == "Feature"
    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1045)


def test_lineage_consumes_both_datasets_and_assets():
    ml = FakeML()
    ml.add_dataset(rid(1031), producer=None)
    ml.add_asset(rid(1068), asset_table="Image", filename="in.png", producer=None)
    ml.add_execution(
        rid(1045),
        input_datasets=[StubDataset(rid(1031), description="d", version="0.1.0")],
        input_assets=[StubAsset(rid(1068), "in.png", "Image")],
    )
    ml.add_dataset(rid(1032), producer=rid(1045))

    result = ml.lookup_lineage(rid(1032))

    assert result.lineage is not None
    assert len(result.lineage.consumed_datasets) == 1
    assert len(result.lineage.consumed_assets) == 1
    assert result.lineage.consumed_assets[0].asset_table == "Image"
    assert result.lineage.consumed_assets[0].filename == "in.png"


def test_lineage_result_round_trips_via_pydantic():
    """Models serialize and reload cleanly."""
    ml = FakeML()
    ml.add_dataset(rid(1031), producer=None)
    ml.add_execution(rid(1045), input_datasets=[StubDataset(rid(1031))])
    ml.add_dataset(rid(1032), producer=rid(1045))

    result = ml.lookup_lineage(rid(1032))

    dumped = result.model_dump()
    reloaded = LineageResult.model_validate(dumped)
    assert reloaded == result


def test_lineage_node_recursive_validation_works():
    """Smoke test the recursive parents field on LineageNode."""
    leaf = LineageNode(
        execution={"rid": rid(1051), "status": "Uploaded"},
    )
    parent = LineageNode(
        execution={"rid": rid(1056), "status": "Uploaded"},
        parents=[leaf],
    )
    assert parent.parents[0].execution.rid == rid(1051)


def test_walk_node_extra_parent_rids_attaches_as_parents():
    """extra_parent_rids passed to the root walk become parents of the root node."""
    ml = FakeML()
    # EXE-UP produced some members; it consumed DS-SRC (no producer).
    ml.add_dataset(rid(1043), producer=None)
    ml.add_execution(rid(1059), input_datasets=[StubDataset(rid(1043))])
    # The dataset whose root walk we drive: produced by EXE-DS (version producer),
    # but its members were produced by EXE-UP.
    ml.add_dataset(rid(1038), producer=rid(1050))
    ml.add_execution(rid(1050), input_datasets=[])
    ml.set_member_producers(rid(1038), {rid(1059)})

    result = ml.lookup_lineage(rid(1038))

    # Root node is the version-producer EXE-DS.
    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1050)
    # EXE-UP (the member-producer) appears as a parent of the root.
    parent_rids = {p.execution.rid for p in result.lineage.parents}
    assert rid(1059) in parent_rids
    # And the walk continued into EXE-UP's consumed source dataset.
    up_node = next(p for p in result.lineage.parents if p.execution.rid == rid(1059))
    assert {d.rid for d in up_node.consumed_datasets} == {rid(1043)}


def test_mid_walk_consumed_dataset_member_producers_become_parents():
    """When an execution consumes a dataset whose members have a distinct
    producer, that producer is walked as a parent."""
    ml = FakeML()
    # Source dataset consumed by the upload exec.
    ml.add_dataset(rid(1043), producer=None)
    ml.add_execution(rid(1059), input_datasets=[StubDataset(rid(1043))])
    # An intermediate image dataset: version-producer EXE-DS, members by EXE-UP.
    ml.add_dataset(rid(1038), producer=rid(1050))
    ml.set_member_producers(rid(1038), {rid(1059)})
    ml.add_execution(rid(1050), input_datasets=[])
    # A downstream execution that CONSUMES the image dataset as input.
    ml.add_execution(rid(1058), input_datasets=[StubDataset(rid(1038))])
    ml.add_dataset(rid(1039), producer=rid(1058))

    result = ml.lookup_lineage(rid(1039))

    # Root = EXE-TR; it consumed DS-IM. DS-IM's version producer EXE-DS AND its
    # member producer EXE-UP both appear among EXE-TR's parents.
    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1058)
    parent_rids = {p.execution.rid for p in result.lineage.parents}
    assert rid(1050) in parent_rids  # version producer
    assert rid(1059) in parent_rids  # member producer (the new edge)


def test_root_dataset_surfaces_member_producer_when_both_exist():
    """lookup_lineage(image_dataset): version-producer is root, member-producer
    is a parent reaching the source — the tk-018 case."""
    ml = FakeML()
    ml.add_dataset(rid(1043), producer=None)  # source dataset
    ml.add_execution(rid(1059), input_datasets=[StubDataset(rid(1043))])  # upload
    ml.add_execution(rid(1050), input_datasets=[])  # datasets-phase (version producer)
    ml.add_dataset(rid(1038), producer=rid(1050))  # image dataset
    ml.set_member_producers(rid(1038), {rid(1059)})

    result = ml.lookup_lineage(rid(1038))

    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1050)  # root = version producer
    up = next((p for p in result.lineage.parents if p.execution.rid == rid(1059)), None)
    assert up is not None, "member-producer must appear as a parent of the root"
    assert {d.rid for d in up.consumed_datasets} == {rid(1043)}  # reaches the source
    assert result.root.producing_execution is not None
    assert result.root.producing_execution.rid == rid(1050)  # contract preserved


def test_root_dataset_no_version_producer_walks_from_member_producers():
    """A dataset with NO version producer but WITH member producers yields a
    non-empty walk (previously this returned an empty LineageResult).

    #367: the walk root is seeded from the member producer, but with no
    recorded origin the root's ``producing_execution`` stays unset — origin
    attribution and walk seeding are separate concerns (tk-018/#367). This
    assertion used to expect the walk root to overwrite
    ``producing_execution`` (the old last-writer contract); that overwrite
    no longer applies to Dataset roots.
    """
    ml = FakeML()
    ml.add_dataset(rid(1043), producer=None)
    ml.add_execution(rid(1059), input_datasets=[StubDataset(rid(1043))])
    ml.add_dataset(rid(1038), producer=None)  # no version producer
    ml.set_member_producers(rid(1038), {rid(1059)})

    result = ml.lookup_lineage(rid(1038))

    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1059)  # representative root
    assert {d.rid for d in result.lineage.consumed_datasets} == {rid(1043)}
    assert result.root.producing_execution is None  # no recorded origin (#367)
    assert result.root.origin_recorded is False


def test_root_dataset_member_producer_equals_version_producer_no_dup():
    """If the version producer also produced the members, it is not listed as
    its own parent."""
    ml = FakeML()
    ml.add_dataset(rid(1043), producer=None)
    ml.add_execution(rid(1062), input_datasets=[StubDataset(rid(1043))])
    ml.add_dataset(rid(1038), producer=rid(1062))
    ml.set_member_producers(rid(1038), {rid(1062)})  # same exec

    result = ml.lookup_lineage(rid(1038))

    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1062)
    # 2-EXVP must NOT appear as its own parent.
    assert all(p.execution.rid != rid(1062) for p in result.lineage.parents)


def test_root_dataset_no_producers_at_all_returns_empty_walk():
    """Neither version nor member producers -> empty walk (unchanged)."""
    ml = FakeML()
    ml.add_dataset(rid(1038), producer=None)
    # no member producers scripted -> empty set

    result = ml.lookup_lineage(rid(1038))

    assert result.lineage is None
    assert result.root.producing_execution is None
    assert result.walked_complete is True


# ---------------------------------------------------------------------------
# Behavioral tests: consumed-version + self-parent guard (CV-fix Task 3).
# ---------------------------------------------------------------------------


def test_mid_walk_self_parent_guard_no_false_cycle():
    """An execution that consumed D and also produced one of D's members must
    not become its own parent (no false cycle)."""
    ml = FakeML()
    ml.add_dataset(rid(1031), producer=None)
    # EXSC consumes D-CON and also produced a member of D-CON.
    ml.add_dataset(rid(1024), producer=rid(1053))
    ml.add_execution(rid(1057), input_datasets=[StubDataset(rid(1024))])
    ml.add_dataset(rid(1028), producer=rid(1057))
    ml.set_member_producers(rid(1024), {rid(1057)})  # self-produced member
    ml.add_execution(rid(1053), input_datasets=[])

    result = ml.lookup_lineage(rid(1028))

    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1057)
    # 2-EXSC must NOT appear among its own parents, and no false cycle.
    assert all(p.execution.rid != rid(1057) for p in result.lineage.parents)
    assert result.cycle_detected is False


def test_mid_walk_uses_consumed_version_producer():
    """When E consumed D@1.0.0 (produced by X) but D@2.0.0 (latest) is by Y,
    walking through E surfaces X, not Y."""
    ml = FakeML()
    ml.add_dataset(rid(1041), producer=None)
    ml.add_execution(rid(1063), input_datasets=[StubDataset(rid(1041))])  # produced D@1.0.0
    ml.add_execution(rid(1064), input_datasets=[])  # produced D@2.0.0
    # D consumed at 1.0.0 by EXMID:
    ml.add_dataset(rid(1044), producer=rid(1064))  # latest producer = Y
    ml.set_versioned_producer(rid(1044), "1.0.0", rid(1063))  # consumed-version producer = X
    ml.add_execution(rid(1052), input_datasets=[StubDataset(rid(1044), consumed_version="1.0.0")])
    ml.add_dataset(rid(1027), producer=rid(1052))

    result = ml.lookup_lineage(rid(1027))

    parent_rids = {p.execution.rid for p in result.lineage.parents}
    assert rid(1063) in parent_rids  # consumed-version producer
    assert rid(1064) not in parent_rids  # latest-version producer must NOT appear


def test_mid_walk_uses_consumed_version_member_producers():
    """D@1.0.0 members by P1; D@2.0.0 adds members by P2. Walking E (consumed
    1.0.0) surfaces P1, not P2."""
    ml = FakeML()
    ml.add_dataset(rid(1041), producer=None)
    ml.add_execution(rid(1054), input_datasets=[StubDataset(rid(1041))])
    ml.add_execution(rid(1055), input_datasets=[])
    ml.add_dataset(rid(1044), producer=None)
    ml.set_versioned_member_producers(rid(1044), "1.0.0", {rid(1054)})
    ml.set_versioned_member_producers(rid(1044), "2.0.0", {rid(1054), rid(1055)})
    ml.add_execution(rid(1052), input_datasets=[StubDataset(rid(1044), consumed_version="1.0.0")])
    ml.add_dataset(rid(1027), producer=rid(1052))

    result = ml.lookup_lineage(rid(1027))

    parent_rids = {p.execution.rid for p in result.lineage.parents}
    assert rid(1054) in parent_rids
    assert rid(1055) not in parent_rids


def test_mid_walk_consumed_dataset_summary_reports_consumed_version():
    """consumed_datasets[].version reflects the consumed version, not current."""
    ml = FakeML()
    ml.add_dataset(rid(1041), producer=None)
    ml.add_dataset(rid(1044), producer=None)
    ml.add_execution(
        rid(1052),
        input_datasets=[StubDataset(rid(1044), version="9.9.9", consumed_version="1.0.0")],
    )
    ml.add_dataset(rid(1027), producer=rid(1052))

    result = ml.lookup_lineage(rid(1027))

    consumed = result.lineage.consumed_datasets
    assert len(consumed) == 1
    assert consumed[0].version == "1.0.0"  # consumed, not current 9.9.9


def test_self_parent_via_version_producer_no_false_cycle():
    """An execution that consumed D AND produced D's consumed version must not
    be its own parent (no false cycle). Guards execution.py:1631."""
    ml = FakeML()
    ml.add_dataset(rid(1041), producer=None)
    # EXSC consumes D-VER, and is ALSO the producer of D-VER's consumed version.
    ml.add_dataset(rid(1044), producer=rid(1057))
    ml.set_versioned_producer(rid(1044), "1.0.0", rid(1057))  # consumed-version producer == consumer
    ml.add_execution(rid(1057), input_datasets=[StubDataset(rid(1044), consumed_version="1.0.0")])
    ml.add_dataset(rid(1028), producer=rid(1057))

    result = ml.lookup_lineage(rid(1028))

    assert result.lineage is not None
    assert result.lineage.execution.rid == rid(1057)
    # 2-EXSC must NOT be its own parent, and no false cycle.
    assert all(p.execution.rid != rid(1057) for p in result.lineage.parents)
    assert result.cycle_detected is False


def test_multiple_consumed_datasets_different_versions():
    """An execution consuming D1@1.0.0 (producer EXV1) and D2@2.0.0 (producer
    EXV2) surfaces BOTH version-specific producers and BOTH summary versions."""
    ml = FakeML()
    ml.add_dataset(rid(1029), producer=None)
    ml.add_dataset(rid(1030), producer=None)
    ml.add_execution(rid(1060), input_datasets=[StubDataset(rid(1029))])
    ml.add_execution(rid(1061), input_datasets=[StubDataset(rid(1030))])
    ml.add_dataset(rid(1025), producer=None)
    ml.add_dataset(rid(1026), producer=None)
    ml.set_versioned_producer(rid(1025), "1.0.0", rid(1060))
    ml.set_versioned_producer(rid(1026), "2.0.0", rid(1061))
    ml.add_execution(
        rid(1052),
        input_datasets=[
            StubDataset(rid(1025), consumed_version="1.0.0"),
            StubDataset(rid(1026), consumed_version="2.0.0"),
        ],
    )
    ml.add_dataset(rid(1027), producer=rid(1052))

    result = ml.lookup_lineage(rid(1027))

    parent_rids = {p.execution.rid for p in result.lineage.parents}
    assert {rid(1060), rid(1061)} <= parent_rids
    summary_versions = {s.rid: s.version for s in result.lineage.consumed_datasets}
    assert summary_versions[rid(1025)] == "1.0.0"
    assert summary_versions[rid(1026)] == "2.0.0"


# ---------------------------------------------------------------------------
# #367: origin resolution (first-recorded, not last-writer)
# ---------------------------------------------------------------------------


_version_row_ids = iter(range(0x100, 0xFFF))


def _version_row(rct: str, version: str, exec_rid: str | None) -> dict:
    return {
        "RID": rid(next(_version_row_ids)),
        "RCT": rct,
        "Version": version,
        "Execution": exec_rid,
        "Description": None,
    }


def _origin_ml(version_rows, sentinel_rid=None, summaries=None):
    """ExecutionMixin stub wired for the dataset branch of _classify_rid."""
    ml = ExecutionMixin.__new__(ExecutionMixin)
    ml.ml_schema = "deriva-ml"
    ml.resolve_rid = lambda rid: StubResolved(table=StubTable(name="Dataset", columns=[]))
    ml._retrieve_rid = lambda rid: {"RID": rid, "Description": "a dataset"}
    ml._dataset_version_rows = lambda rid: list(version_rows)
    ml._sentinel_execution_rid_or_none = lambda: sentinel_rid
    ml._execution_summaries = lambda rids: dict(summaries or {})
    return ml


def test_unversioned_producer_is_first_recorded_not_latest():
    origin_exec, migration_exec = rid(10), rid(11)
    rows = [
        _version_row("2025-01-01T00:00:00Z", "0.1.0", origin_exec),
        _version_row("2026-01-01T00:00:00Z", "4.13.0", migration_exec),
    ]
    ml = _origin_ml(rows)
    descriptor, walk_seed = ml._classify_rid(rid(1))
    assert walk_seed == origin_exec
    assert descriptor.origin_recorded is True
    assert descriptor.version_history[0].execution_rid == origin_exec
    assert descriptor.version_history[-1].execution_rid == migration_exec


def test_sentinel_origin_reported_but_never_walk_seed():
    sentinel = rid(66)
    rows = [_version_row("2025-01-01T00:00:00Z", "0.1.0", sentinel)]
    ml = _origin_ml(rows, sentinel_rid=sentinel)
    descriptor, walk_seed = ml._classify_rid(rid(1))
    assert walk_seed is None  # sentinel never seeds the walk
    assert descriptor.origin_recorded is False


def test_no_execution_on_first_row():
    rows = [_version_row("2025-01-01T00:00:00Z", "0.1.0", None)]
    ml = _origin_ml(rows)
    descriptor, walk_seed = ml._classify_rid(rid(1))
    assert walk_seed is None
    assert descriptor.origin_recorded is False
    assert descriptor.producing_execution is None
    assert descriptor.version_history[0].execution_rid is None


def test_no_version_rows():
    ml = _origin_ml([])
    descriptor, walk_seed = ml._classify_rid(rid(1))
    assert walk_seed is None
    assert descriptor.origin_recorded is False
    assert descriptor.version_history == []


def test_recorded_but_unresolvable_origin_keeps_recorded_true():
    origin_exec = rid(10)
    rows = [_version_row("2025-01-01T00:00:00Z", "0.1.0", origin_exec)]
    ml = _origin_ml(rows, summaries={})  # summary resolution came back empty
    descriptor, walk_seed = ml._classify_rid(rid(1))
    assert descriptor.origin_recorded is True
    assert descriptor.producing_execution is None
    assert descriptor.version_history[0].execution_rid == origin_exec
    assert walk_seed == origin_exec


def test_sentinel_origin_producing_execution_carries_sentinel_summary():
    """Sentinel origin is never a walk seed, but its RootDescriptor still
    carries the sentinel's own ExecutionSummary when one is resolvable —
    ``origin_recorded`` is what signals "not a real author", not a missing
    ``producing_execution``."""
    from deriva_ml.execution.lineage import ExecutionSummary

    sentinel = rid(66)
    rows = [_version_row("2025-01-01T00:00:00Z", "0.1.0", sentinel)]
    sentinel_summary = ExecutionSummary(rid=sentinel, description="sentinel", workflow=None, status="Uploaded")
    ml = _origin_ml(rows, sentinel_rid=sentinel, summaries={sentinel: sentinel_summary})
    descriptor, walk_seed = ml._classify_rid(rid(1))
    assert walk_seed is None
    assert descriptor.origin_recorded is False
    assert descriptor.producing_execution is not None
    assert descriptor.producing_execution.rid == sentinel


def test_version_history_entries_carry_resolved_summaries():
    """Each version_history entry's ``execution`` is the resolved summary for
    that row's own ``execution_rid`` — not the origin's, not shared."""
    from deriva_ml.execution.lineage import ExecutionSummary

    author_a, author_b = rid(10), rid(11)
    rows = [
        _version_row("2025-01-01T00:00:00Z", "0.1.0", author_a),
        _version_row("2026-01-01T00:00:00Z", "2.0.0", author_b),
    ]
    summary_a = ExecutionSummary(rid=author_a, description="first", workflow=None, status="Uploaded")
    summary_b = ExecutionSummary(rid=author_b, description="second", workflow=None, status="Uploaded")
    ml = _origin_ml(rows, summaries={author_a: summary_a, author_b: summary_b})
    descriptor, _ = ml._classify_rid(rid(1))
    assert len(descriptor.version_history) == 2
    for entry in descriptor.version_history:
        assert entry.execution is not None
        assert entry.execution.rid == entry.execution_rid


# ---------------------------------------------------------------------------
# #367: walk seeding — sentinel exclusion, no overwrite, degradation
# ---------------------------------------------------------------------------


def _walkable_ml(version_rows, member_producers, known_execs, sentinel_rid=None, summaries=None):
    """Full lookup_lineage stub: dataset root + walkable executions."""
    ml = _origin_ml(version_rows, sentinel_rid=sentinel_rid, summaries=summaries)
    ml._producers_of_dataset_members = lambda rid, version=None: set(member_producers)
    ml._input_dataset_pairs = lambda rid: []

    def fake_lookup_execution(rid):
        if rid not in known_execs:
            raise DerivaMLException(f"no execution {rid}")
        rec = MagicMock()
        rec.description = f"exec {rid}"
        rec.workflow = None
        rec.status = ExecutionStatus.Uploaded
        rec.list_assets = lambda **kw: []  # consumed-asset iteration is on the record
        return rec

    ml.lookup_execution = fake_lookup_execution
    return ml


def test_member_fallback_seeds_walk_but_is_not_origin():
    member = rid(30)
    rows = [_version_row("2025-01-01T00:00:00Z", "0.1.0", None)]  # no origin
    ml = _walkable_ml(rows, {member}, {member})
    result = ml.lookup_lineage(rid(1))
    assert result.lineage is not None
    assert result.lineage.execution.rid == member  # walk seeded
    assert result.root.producing_execution is None  # origin NOT overwritten
    assert result.root.origin_recorded is False


def test_sentinel_origin_walk_seeds_from_member_producers():
    sentinel, member = rid(66), rid(30)
    rows = [_version_row("2025-01-01T00:00:00Z", "0.1.0", sentinel)]
    ml = _walkable_ml(rows, {member}, {member}, sentinel_rid=sentinel)
    result = ml.lookup_lineage(rid(1))
    assert result.lineage is not None
    assert result.lineage.execution.rid == member  # not the sentinel
    assert result.root.origin_recorded is False


def test_unexpandable_origin_degrades_to_member_seeding():
    origin, member = rid(10), rid(30)
    rows = [_version_row("2025-01-01T00:00:00Z", "0.1.0", origin)]
    ml = _walkable_ml(rows, {member}, known_execs={member})  # origin not expandable
    result = ml.lookup_lineage(rid(1))
    assert result.lineage is not None
    assert result.lineage.execution.rid == member
    assert result.root.origin_recorded is True  # origin still recorded


def test_normal_recorded_origin_walks_from_origin():
    origin, member = rid(10), rid(30)
    rows = [_version_row("2025-01-01T00:00:00Z", "0.1.0", origin)]
    ml = _walkable_ml(rows, {member}, {origin, member})
    result = ml.lookup_lineage(rid(1))
    assert result.lineage.execution.rid == origin


def test_unexpandable_origin_in_member_set_still_degrades():
    """Origin is ALSO a member producer, but unexpandable; a distinct member
    producer IS expandable. The degradation retry must not be skipped just
    because ``producer_rid in member_producers`` — it must seed from the
    other expandable member (spec: walk seed vs. origin attribution)."""
    origin, other_member = rid(10), rid(31)
    rows = [_version_row("2025-01-01T00:00:00Z", "0.1.0", origin)]
    # origin is itself one of the member producers, but not expandable.
    ml = _walkable_ml(rows, {origin, other_member}, known_execs={other_member})
    result = ml.lookup_lineage(rid(1))
    assert result.lineage is not None
    assert result.lineage.execution.rid == other_member
    assert result.root.origin_recorded is True  # origin still recorded


def _collect_execution_rids(node) -> set[str]:
    """All execution RIDs anywhere in a LineageNode tree (self + parents, recursive)."""
    if node is None:
        return set()
    rids = {node.execution.rid}
    for parent in node.parents:
        rids |= _collect_execution_rids(parent)
    return rids


def test_sentinel_member_producer_never_seeds_or_parents():
    """The sentinel can show up in member_producers (provenance backfill
    attributes producerless member assets to it via Output edges), but it
    must NEVER become the walk root or an extra parent — lineage terminates
    at the sentinel (design rule). Both the sentinel and the real producer
    are resolvable here, and the sentinel RID is chosen to sort BEFORE the
    real producer's, so ``sorted(member_producers)[0]`` would pick the
    sentinel absent the fix — proving exclusion by filtering, not by the
    sentinel failing to expand."""
    sentinel, real_producer = rid(20), rid(30)
    assert sentinel < real_producer  # sentinel must sort first
    rows = [_version_row("2025-01-01T00:00:00Z", "0.1.0", None)]  # no origin
    ml = _walkable_ml(
        rows,
        {sentinel, real_producer},
        known_execs={sentinel, real_producer},
        sentinel_rid=sentinel,
    )
    result = ml.lookup_lineage(rid(1))
    assert result.lineage is not None
    assert result.lineage.execution.rid == real_producer
    assert sentinel not in _collect_execution_rids(result.lineage)


def test_all_stale_but_last_member_producer_still_walks():
    """Three member producers, no origin; only the LAST in sorted order is
    resolvable. The walk must iterate through candidates until one expands,
    not give up after a single retry."""
    p1, p2, p3 = rid(40), rid(41), rid(42)
    assert sorted([p1, p2, p3]) == [p1, p2, p3]
    rows = [_version_row("2025-01-01T00:00:00Z", "0.1.0", None)]  # no origin
    ml = _walkable_ml(rows, {p1, p2, p3}, known_execs={p3})
    result = ml.lookup_lineage(rid(1))
    assert result.lineage is not None
    assert result.lineage.execution.rid == p3


# ---------------------------------------------------------------------------
# Root version + asset-root shape (post-#367 follow-up)
# ---------------------------------------------------------------------------


def test_dataset_root_carries_current_version():
    """root.version = the label of the row the Dataset.Version FK points at.

    The FK targets the MIDDLE row here, so a pass proves FK-resolution,
    not a newest-row shortcut.
    """
    rows = [
        _version_row("2025-01-01T00:00:00Z", "0.1.0", None),
        _version_row("2025-06-01T00:00:00Z", "0.2.0", None),
        _version_row("2026-01-01T00:00:00Z", "0.3.0", None),
    ]
    ml = _origin_ml(rows)
    current_rid = rows[1]["RID"]
    ml._retrieve_rid = lambda rid: {"RID": rid, "Description": "d", "Version": current_rid}
    descriptor, _ = ml._classify_rid(rid(1))
    assert descriptor.version == "0.2.0"


def test_dataset_root_version_falls_back_to_latest_ordered():
    """No resolvable Version FK -> latest ordered row's label."""
    rows = [
        _version_row("2025-01-01T00:00:00Z", "0.1.0", None),
        _version_row("2026-01-01T00:00:00Z", "0.2.0", None),
    ]
    ml = _origin_ml(rows)  # _origin_ml's _retrieve_rid has no Version key
    descriptor, _ = ml._classify_rid(rid(1))
    assert descriptor.version == "0.2.0"


def test_dataset_root_version_none_when_no_rows():
    ml = _origin_ml([])
    descriptor, _ = ml._classify_rid(rid(1))
    assert descriptor.version is None


def test_asset_root_shape_carries_no_dataset_fields():
    """Asset-RID lineage end-to-end: walk works and the dataset-only
    fields stay in their not-applicable states."""
    producer = rid(70)
    ml = FakeML()
    ml.add_execution(producer, input_datasets=[])
    ml.add_asset(rid(71), asset_table="Image", filename="x.png", producer=producer)

    result = ml.lookup_lineage(rid(71))

    assert result.root.type == "Asset"
    assert result.root.version is None
    assert result.root.origin_recorded is None
    assert result.root.version_history == []
    assert result.lineage is not None
    assert result.lineage.execution.rid == producer
    assert result.root.producing_execution.rid == producer  # non-Dataset overwrite kept


def test_walk_node_workflow_summary_carries_url_and_version():
    """Lineage nodes expose workflow code identity with no extra lookups (#372)."""
    producer = rid(80)
    ml = FakeML()
    ml.add_dataset(rid(81), producer=None)
    ml.add_execution(
        producer,
        input_datasets=[],
        workflow=StubWorkflow(
            workflow_rid=rid(82),
            name="trainer",
            url="https://github.com/org/model-repo",
            version="0.3.4",
        ),
    )
    ml.add_asset(rid(83), asset_table="Image", filename="m.keras", producer=producer)

    result = ml.lookup_lineage(rid(83))

    wf = result.lineage.execution.workflow
    assert wf.url == "https://github.com/org/model-repo"
    assert wf.version == "0.3.4"


# ---------------------------------------------------------------------------
# Call-log pins: the seams an ordinary walk does and does not touch.
# ---------------------------------------------------------------------------


def test_call_recording_captures_seam_invocations_during_a_real_walk():
    """A full lookup_lineage walk populates ml.calls with the seams it hit —
    proves the recording wiring holds for the composed walk, not just direct
    unit calls to individual overrides."""
    ml = FakeML()
    ml.add_dataset(rid(300), producer=None)
    ml.add_execution(rid(301), input_datasets=[StubDataset(rid(300))])
    ml.add_dataset(rid(302), producer=rid(301))

    ml.lookup_lineage(rid(302))

    recorded_methods = {name for name, _ in ml.calls}
    assert "_dataset_version_rows" in recorded_methods
    assert "_input_dataset_pairs" in recorded_methods


def test_quarantine_snapshot_seams_untouched_by_ordinary_lineage_walk():
    """An ordinary (non-snapshot-scoped) lookup_lineage walk must NEVER touch
    the strict-snapshot seams (lookup_dataset /
    strict_version_snapshot_catalog) — those are reserved for the
    version-anchored closure walk. This is the quarantine assertion the
    call log exists to support."""
    ml = FakeML()
    ml.add_dataset(rid(310), producer=None)
    ml.add_execution(rid(311), input_datasets=[StubDataset(rid(310))])
    ml.add_dataset(rid(312), producer=rid(311))

    ml.lookup_lineage(rid(312))

    recorded_methods = {name for name, _ in ml.calls}
    assert "lookup_dataset" not in recorded_methods
    assert "Dataset.strict_version_snapshot_catalog" not in recorded_methods
    assert "_find_feature_producers_impl" not in recorded_methods
    # Structural containment is never a walk seam, in either mode
    # (ruling 8, #389).
    assert "Dataset.list_dataset_parents" not in recorded_methods
