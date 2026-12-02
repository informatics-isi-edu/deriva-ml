"""Tests for the unified ``feature_values`` read surface.

Covers online reads on ``DerivaML``, dataset-scoped reads, offline reads on a
``DatasetBag``, the three-container symmetry suite, and the offline-to-online
write cycle.

Most tests only read. They share the session-wide ``scored_catalog`` scenario
(``conftest.py``), the module-shared ``demo_catalog_ro`` / ``demo_bag_ro`` pair,
or the module-built ``symmetry`` scenario below. Only the offline-to-online
write test gets its own ``demo_catalog``.
"""

from __future__ import annotations

import collections.abc
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pytest

from deriva_ml.core.exceptions import DerivaMLException
from deriva_ml.dataset.dataset_bag import DatasetBag
from deriva_ml.execution import ExecutionConfiguration
from deriva_ml.feature import FeatureRecord

# ---------------------------------------------------------------------------
# Online reads on DerivaML
# ---------------------------------------------------------------------------


def test_feature_values_yields_feature_records(scored_catalog) -> None:
    """feature_values yields FeatureRecord instances, as a stream, with the expected attrs."""
    result = scored_catalog.ml.feature_values("Image", "Score")
    assert isinstance(result, collections.abc.Iterator), "feature_values must stream, not build a list"
    records = list(result)
    assert len(records) == 2 * len(scored_catalog.image_rids)
    rec = records[0]
    assert isinstance(rec, FeatureRecord)
    assert getattr(rec, "Image", None)
    assert rec.Feature_Name == "Score"


def test_feature_values_unknown_feature_raises(demo_catalog_ro) -> None:
    """An undefined feature name raises DerivaMLException."""
    with pytest.raises(DerivaMLException):
        list(demo_catalog_ro.ml.feature_values("Image", "no_such_feature_xyz"))


def test_feature_values_with_select_newest(scored_catalog) -> None:
    """Selector reduces multi-value groups to one record per target RID."""
    ml = scored_catalog.ml
    assert len(list(ml.feature_values("Image", "Score"))) > len(scored_catalog.image_rids), (
        "scenario must give every Image more than one value"
    )
    records = list(ml.feature_values("Image", "Score", selector=FeatureRecord.select_newest))
    rids = [r.Image for r in records]
    assert len(rids) == len(set(rids))
    assert set(rids) == set(scored_catalog.image_rids)


def test_feature_values_selector_returning_none_omits_target(scored_catalog) -> None:
    """Selector returning None removes that target from the iterator."""
    records = list(scored_catalog.ml.feature_values("Image", "Score", selector=lambda records: None))
    assert records == []


# ---------------------------------------------------------------------------
# Dataset-scoped reads
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def quality_workflow_rid(scored_catalog) -> str:
    """RID of the workflow whose execution wrote the demo ``Image.Quality`` values.

    Args:
        scored_catalog: Session scenario (a demo copy).

    Returns:
        The workflow RID.
    """
    ml = scored_catalog.ml
    execution_rid = next(ml.feature_values("Image", "Quality")).Execution
    return ml.lookup_execution(execution_rid).workflow_rid


def test_dataset_feature_values_filters_to_members(scored_catalog) -> None:
    """Dataset.feature_values yields only records whose target RID is in dataset members.

    Every Image has Quality values but only half are members, so the filter must
    actively exclude the rest.
    """
    sc = scored_catalog
    assert sc.half_non_member_rids, "scenario must have Images with values that are not dataset members"

    yielded = {r.Image for r in sc.half_dataset.feature_values("Image", "Quality")}

    assert yielded, "no records for the dataset's members"
    assert yielded <= sc.half_member_rids, f"non-member RIDs leaked through: {yielded - sc.half_member_rids}"


def test_dataset_lookup_feature_delegates_to_ml(scored_catalog) -> None:
    """Dataset.lookup_feature returns a Feature object identical to ml.lookup_feature."""
    ds_feat = scored_catalog.half_dataset.lookup_feature("Image", "Quality")
    ml_feat = scored_catalog.ml.lookup_feature("Image", "Quality")
    assert ds_feat.feature_name == ml_feat.feature_name
    assert ds_feat.target_table.name == ml_feat.target_table.name


def test_dataset_list_workflow_executions_scopes_to_dataset(scored_catalog, quality_workflow_rid) -> None:
    """Dataset.list_workflow_executions is a pass-through to the catalog-wide list.

    The current implementation returns the full catalog-wide list of executions for
    the workflow.  The two sets are therefore equal (not merely a subset).  If strict
    dataset scoping is added later this test will fail and signal that the contract
    needs to be re-evaluated.
    """
    ml_rids = set(scored_catalog.ml.list_workflow_executions(quality_workflow_rid))
    ds_rids = set(scored_catalog.half_dataset.list_workflow_executions(quality_workflow_rid))
    assert ml_rids, "the workflow must have executions"
    assert ds_rids == ml_rids


# ---------------------------------------------------------------------------
# DatasetBag.feature_values / lookup_feature (offline)
# ---------------------------------------------------------------------------


def test_bag_feature_values_matches_online(demo_catalog_ro, demo_bag_ro) -> None:
    """bag.feature_values yields records whose content matches ml.feature_values.

    Compares sorted-by-target-RID model_dump() dicts, excluding RCT/RMT
    which may differ slightly between catalog and bag representations.

    The bag may include feature records for images reachable through any FK
    path in the dataset (e.g., via Subject to Image), so it can contain MORE
    records than just the direct Image members.  We therefore filter both
    sides to the Image RIDs that are explicit dataset members so the
    comparison is symmetric.
    """
    member_rids = {r["RID"] for r in demo_bag_ro.list_dataset_members(recurse=True).get("Image", [])}
    assert member_rids, "demo top dataset must have Image members"

    def dumps(records) -> list[dict]:
        return sorted(
            (r.model_dump(exclude={"RCT", "RMT"}) for r in records if r.Image in member_rids),
            key=lambda d: d["Image"],
        )

    online = dumps(demo_catalog_ro.ml.feature_values("Image", "Quality"))
    offline = dumps(demo_bag_ro.feature_values("Image", "Quality"))
    assert len(offline) > 0, "Bag should have at least one feature record for a dataset member"
    assert online == offline


def test_bag_lookup_feature_works_offline(demo_bag_ro) -> None:
    """bag.lookup_feature works without a live catalog connection."""
    feat = demo_bag_ro.lookup_feature("Image", "Quality")
    assert feat.feature_name == "Quality"
    # feature_record_class() must be usable offline
    image_rid = next(iter(demo_bag_ro.feature_values("Image", "Quality"))).Image
    instance = feat.feature_record_class()(Image=image_rid, Feature_Name="Quality")
    assert instance.Image == image_rid


# ---------------------------------------------------------------------------
# Three-container symmetry suite
# ---------------------------------------------------------------------------


@dataclass
class SymmetryContainer:
    """One container (DerivaML, Dataset, or DatasetBag) with the shared expectations.

    Attributes:
        container: The ``DerivaML``, ``Dataset`` or ``DatasetBag``.
        target_table: Feature target table.
        feature_name: Feature under test.
        workflow: RID of the workflow that wrote the feature values.
        expected_records_sorted: Every feature record, as dumps sorted by target RID.
        expected_workflow_executions: Executions the catalog reports for ``workflow``.
    """

    container: Any
    target_table: str
    feature_name: str
    workflow: str
    expected_records_sorted: list[dict]
    expected_workflow_executions: set[str]


@pytest.fixture(scope="module")
def symmetry_containers(scored_catalog, quality_workflow_rid) -> Iterator[dict[str, SymmetryContainer]]:
    """The catalog, an all-Image dataset and its materialized bag, with shared expectations.

    The dataset contains every Image, so ``ml``, ``dataset`` and ``bag`` all
    return the same ``Image.Quality`` records. Read-only.

    Args:
        scored_catalog: Session scenario that holds the all-Image dataset.
        quality_workflow_rid: Workflow that wrote the Quality values.

    Yields:
        Mapping of ``"ml"`` / ``"dataset"`` / ``"bag"`` to its :class:`SymmetryContainer`.
    """
    ml = scored_catalog.ml
    dataset = scored_catalog.all_dataset
    bag = dataset.download_dataset_bag(version=dataset.current_version, use_minid=False)

    records = sorted(
        (r.model_dump(exclude={"RCT", "RMT"}) for r in ml.feature_values("Image", "Quality")),
        key=lambda d: d["Image"],
    )
    assert records, "demo catalog must have Image.Quality records"
    executions = set(ml.list_workflow_executions(quality_workflow_rid))
    assert executions, "the Quality workflow must have executions"

    def container(obj: Any) -> SymmetryContainer:
        return SymmetryContainer(obj, "Image", "Quality", quality_workflow_rid, records, executions)

    yield {"ml": container(ml), "dataset": container(dataset), "bag": container(bag)}


@pytest.fixture(params=["ml", "dataset", "bag"])
def feature_container(request, symmetry_containers) -> SymmetryContainer:
    """Parametrize across DerivaML, Dataset, DatasetBag for symmetry tests."""
    return symmetry_containers[request.param]


class TestFeatureValuesSymmetry:
    """Same assertions, three containers. The symmetry contract.

    Any future container claiming feature capability must pass this suite as
    its acceptance test.  The ``symmetry_containers`` fixture makes all three
    containers see the same underlying data so comparisons are exact.
    """

    def test_find_features_returns_matching_definitions(self, feature_container):
        """find_features includes the seeded feature definition on all containers."""
        features = list(feature_container.container.find_features(feature_container.target_table))
        names = {f.feature_name for f in features}
        assert feature_container.feature_name in names

    def test_feature_values_yields_expected_records(self, feature_container):
        """feature_values yields records that match the expected sorted list."""
        records = sorted(
            [
                r.model_dump(exclude={"RCT", "RMT"})
                for r in feature_container.container.feature_values(
                    feature_container.target_table, feature_container.feature_name
                )
            ],
            key=lambda d: d[feature_container.target_table],
        )
        assert records == feature_container.expected_records_sorted

    def test_feature_values_with_selector_matches(self, feature_container):
        """select_newest selector reduces multi-value groups to one record per target."""
        records = list(
            feature_container.container.feature_values(
                feature_container.target_table,
                feature_container.feature_name,
                selector=FeatureRecord.select_newest,
            )
        )
        assert records, "Selector returned no records"
        rids = [getattr(r, feature_container.target_table) for r in records]
        assert len(rids) == len(set(rids))  # one per target RID

    def test_lookup_feature_returns_usable_record_class(self, feature_container):
        """lookup_feature returns a Feature whose feature_record_class() is constructible."""
        feat = feature_container.container.lookup_feature(
            feature_container.target_table, feature_container.feature_name
        )
        target_rid = feature_container.expected_records_sorted[0][feature_container.target_table]
        instance = feat.feature_record_class()(
            **{feature_container.target_table: target_rid},
            Feature_Name=feature_container.feature_name,
        )
        assert getattr(instance, feature_container.target_table) == target_rid

    def test_list_workflow_executions_matches(self, feature_container):
        """list_workflow_executions returns the expected set of execution RIDs.

        For DerivaML and Dataset containers, the catalog-side answer
        is authoritative: every execution that ran the workflow must
        be reported.

        For DatasetBag, the bag is a *slice* of the catalog. An
        execution that ran the workflow but produced/consumed no rows
        within the dataset slice is correctly absent from the bag.
        The bag-side answer is therefore a non-empty subset of the
        catalog's, not an equality: no fabricated RIDs.
        """
        rids = set(feature_container.container.list_workflow_executions(feature_container.workflow))
        expected = feature_container.expected_workflow_executions
        if isinstance(feature_container.container, DatasetBag):
            assert rids, "bag returned an empty execution list"
            assert rids <= expected, f"Bag has executions not in catalog's set: {rids - expected}"
        else:
            assert rids == expected


# ---------------------------------------------------------------------------
# Offline-to-online write cycle round-trip
# ---------------------------------------------------------------------------


def test_offline_construct_records_online_stage(demo_catalog) -> None:
    """Construct FeatureRecord from bag offline; stage + flush via live execution.

    This closes the offline-to-online loop: a user working with a downloaded
    bag on a laptop can build new feature records (e.g., model predictions)
    and commit them back to the live catalog via exe.add_features when
    reconnected.

    The OFFLINE section uses the bag only, to prove record construction works
    without a catalog connection. It writes to the catalog, so it has its own
    ``demo_catalog`` and bag.
    """
    ml = demo_catalog.ml
    top = demo_catalog.dataset_description.dataset
    bag = top.download_dataset_bag(top.current_version, use_minid=False)

    # OFFLINE: construct records using bag metadata only.
    feat = bag.lookup_feature("Image", "Quality")
    RecordClass = feat.feature_record_class()

    target_rids = list({r.Image for r in bag.feature_values("Image", "Quality")})[:3]
    assert target_rids, "Bag should have at least one feature target RID"

    # ImageQuality is the vocab column name; "Good" is a valid ImageQuality term in the demo catalog.
    records = [RecordClass(Image=rid, ImageQuality="Good") for rid in target_rids]
    # Confirm Execution is not set: exe.add_features must auto-fill it
    assert all(r.Execution is None for r in records), "Execution should be None before staging"

    # ONLINE: stage + flush via a fresh execution.
    workflow = ml.find_workflows()[0]
    execution = ml.create_execution(ExecutionConfiguration(description="offline-to-online test", workflow=workflow))
    with execution.execute() as exe:
        count = exe.add_features(records)
        assert count == len(target_rids), (
            f"add_features should return the number of staged records; got {count}, expected {len(target_rids)}"
        )
    # __exit__ does NOT auto-upload: explicit call required
    execution.commit_output_assets()

    # VERIFY: records from this execution appear in the live catalog.
    ours = [r for r in ml.feature_values("Image", "Quality") if r.Execution == execution.execution_rid]
    assert len(ours) == len(target_rids), (
        f"Expected {len(target_rids)} new records from execution {execution.execution_rid}; found {len(ours)}"
    )
    assert all(r.ImageQuality == "Good" for r in ours), "All written records should have ImageQuality='Good'"
