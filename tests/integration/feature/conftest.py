"""Shared scenario for the read-only feature tests.

One session-wide private ``demo`` catalog carries everything the read-only
feature-value tests need beyond the demo data: a multi-valued ``Score`` feature
and two datasets over the demo Images. It is built once; tests only read it, and
teardown fails the session if the catalog changed.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pytest

from deriva_ml import BuiltinTypes, ColumnDefinition, DerivaML
from deriva_ml.dataset.aux_classes import VersionPart
from deriva_ml.dataset.dataset import Dataset
from deriva_ml.execution import ExecutionConfiguration


@dataclass
class ScoredCatalog:
    """A private ``demo`` catalog with a multi-valued feature and two Image datasets.

    Attributes:
        ml: ``DerivaML`` bound to the catalog.
        image_rids: RIDs of every Image row.
        score_executions: RIDs of the two executions that wrote ``Image.Score``
            (every Image has one value from each).
        half_dataset: Released dataset whose Image members are the first half of ``image_rids``.
        half_member_rids: Image RIDs that are members of ``half_dataset``.
        half_non_member_rids: Image RIDs with feature values that are not members.
        all_dataset: Released dataset whose Image members are every Image.
    """

    ml: DerivaML
    image_rids: list[str]
    score_executions: list[str]
    half_dataset: Dataset
    half_member_rids: set[str]
    half_non_member_rids: set[str]
    all_dataset: Dataset


@pytest.fixture(scope="session")
def scored_catalog(ground_states, tmp_path_factory: pytest.TempPathFactory) -> Iterator[ScoredCatalog]:
    """Build the :class:`ScoredCatalog` once per session on a private ``demo`` lease.

    Args:
        ground_states: Session fixture that leases catalog copies.
        tmp_path_factory: Pytest factory for the lease's working directory.

    Yields:
        The scenario. Tests must only read it; the lease is deleted at session
        end and the session fails if its snaptime moved.

    Example:
        >>> def test_it(scored_catalog):  # doctest: +SKIP
        ...     records = list(scored_catalog.ml.feature_values("Image", "Score"))
    """
    lease = ground_states.lease("demo", tmp_path_factory.mktemp("scored-catalog"))
    try:
        ml = lease.ml
        image_rids = [r["RID"] for r in ml._domain_path().tables["Image"].entities().fetch()]
        assert len(image_rids) >= 2, "demo catalog must have at least two Image rows"

        ml.create_feature(
            target_table="Image",
            feature_name="Score",
            metadata=[ColumnDefinition(name="Score", type=BuiltinTypes.text)],
        )
        score_class = ml.feature_record_class("Image", "Score")
        score_executions = []
        for label in ("high", "low"):
            workflow = ml.create_workflow(name=f"Score seeder {label}", workflow_type="Test Workflow")
            execution = ml.create_execution(
                ExecutionConfiguration(description=f"Seed Score values {label}", workflow=workflow)
            )
            with execution.execute() as exe:
                exe.add_features([score_class(Image=rid, Score=label) for rid in image_rids])
            execution.commit_output_assets()
            score_executions.append(execution.execution_rid)

        half_images = image_rids[: len(image_rids) // 2]
        half_member_rids = set(half_images)
        workflow = ml.create_workflow(name="Image dataset builder", workflow_type="Test Workflow")
        execution = ml.create_execution(ExecutionConfiguration(description="Build Image datasets", workflow=workflow))
        datasets = []
        with execution.execute() as exe:
            for description, members in (
                ("Half of the images", half_images),
                ("All of the images", image_rids),
            ):
                dataset = exe.create_dataset(dataset_types=[], description=description)
                dataset.add_dataset_members(members={"Image": members})
                datasets.append(dataset)
        execution.commit_output_assets()
        for dataset in datasets:
            dataset.release(bump=VersionPart.minor, description="v1")

        before = lease.snaptime()
        yield ScoredCatalog(
            ml=ml,
            image_rids=image_rids,
            score_executions=score_executions,
            half_dataset=datasets[0],
            half_member_rids=half_member_rids,
            half_non_member_rids=set(image_rids) - half_member_rids,
            all_dataset=datasets[1],
        )
        after = lease.snaptime()
    finally:
        ground_states.release(lease)
    if after != before:
        pytest.fail(f"a test modified the shared scored_catalog (snaptime {before} -> {after})")
