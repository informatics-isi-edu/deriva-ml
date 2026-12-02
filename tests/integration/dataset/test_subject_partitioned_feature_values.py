"""Subject-partitioned feature reads: members are Subjects, Image is FK-reachable.
Regression for feature_values returning 0 (denormalize-fk-reachable-paths).

The module builds one subject-partitioned dataset on a private ``demo`` copy and
only reads it afterwards, so the copy and the dataset are shared by every test.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator

import pytest

from deriva_ml import DerivaML, ExecutionConfiguration
from deriva_ml.dataset.dataset import Dataset
from deriva_ml.dataset.target_resolution import resolve_element_rids


@pytest.fixture(scope="module")
def subject_partitioned_dataset(
    ground_states, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[DerivaML, Dataset]]:
    """A dataset whose members are Subjects ONLY, on a module-private ``demo`` catalog.

    Image is FK-reachable via ``Image.Subject`` and never a direct member, which
    exercises the FK-reachable feature-read path the denormalize union fixes.
    The catalog is only read after this fixture builds the dataset.

    Args:
        ground_states: Session fixture that leases catalog copies.
        tmp_path_factory: Pytest factory for the lease's working directory.

    Yields:
        Tuple of (DerivaML instance, Dataset).

    Example:
        >>> def test_it(subject_partitioned_dataset):  # doctest: +SKIP
        ...     ml, ds = subject_partitioned_dataset
    """
    lease = ground_states.lease("demo", tmp_path_factory.mktemp("subject-partitioned"))
    try:
        ml = lease.ml

        # Choose Subjects that actually HAVE Images, so the FK-reachable Image set is
        # non-empty. RIDs come from the live catalog, never literals.
        image_rows = ml._domain_path().tables["Image"].entities().fetch()
        subjects_with_images = {row["Subject"] for row in image_rows if row["Subject"] is not None}
        assert len(subjects_with_images) >= 2, (
            f"Demo catalog should have >=2 Subjects with Images, got {len(subjects_with_images)}"
        )
        subject_rids = list(subjects_with_images)[:2]

        # Create the dataset via an execution and add ONLY Subject members (no Image
        # members: Images become FK-reachable, not direct members).
        workflow = ml.create_workflow(name="Subject Partitioned Dataset", workflow_type="Test Workflow")
        execution = ml.create_execution(workflow=workflow, configuration=ExecutionConfiguration())
        with execution.execute() as exe:
            ds = exe.create_dataset(
                dataset_types=[],
                description="Subject-partitioned dataset (Subjects only; Image FK-reachable)",
            )
            ds.add_dataset_members({"Subject": subject_rids}, description="Subjects only")
        execution.commit_output_assets()

        yield ml, ds
    finally:
        ground_states.release(lease)


def test_feature_values_resolve_via_fk_reachable_path(subject_partitioned_dataset):
    """feature_values('Image', 'Quality') reads FK-reachable Images of a Subject-only dataset.

    Covers three things on one bag: the fixture really is subject-partitioned
    (no direct Image members, some FK-reachable); ``feature_values`` returns rows
    for those Images (pre-fix it returned 0) and only for them; and its row count
    equals the estimate's reachable feature-association count (two independent
    code paths, planner UNION vs reachability BFS, must agree: catches a
    non-empty-but-wrong-count regression).
    """
    ml, ds = subject_partitioned_dataset
    bag = ds.download_dataset_bag(version=ds.current_version)

    assert len(resolve_element_rids(bag, "Image", reachable=False)) == 0  # no direct Image members
    reachable_images = set(resolve_element_rids(bag, "Image", reachable=True))
    assert reachable_images, "fixture must have FK-reachable Images"

    fv = list(bag.feature_values("Image", "Quality"))
    assert fv, "feature_values returned 0: FK-reachable feature read is broken"
    # Every returned feature row targets a reachable Image (no leakage).
    assert {rec.Image for rec in fv} <= reachable_images

    # feature_table.name is the feature-association table backing "Quality"
    # (NOT "Image"): one feature_values row == one feature-assoc row.
    feat_assoc = bag.lookup_feature("Image", "Quality").feature_table.name
    est = ds.estimate_bag_size(ds.current_version)
    expected = est["tables"].get(feat_assoc, {}).get("row_count", 0)
    assert expected, f"estimate has no reachable rows for {feat_assoc}"
    assert len(fv) == expected, f"feature_values={len(fv)} estimate={expected} for {feat_assoc}"


@pytest.mark.skipif(importlib.util.find_spec("tensorflow") is None, reason="needs tensorflow")
def test_as_tf_dataset_labels_resolve_subject_partitioned(subject_partitioned_dataset):
    """as_tf_dataset with targets= must yield labeled (sample, target, rid) for
    FK-reachable images on a subject-partitioned dataset (was an empty generator)."""
    import tensorflow as tf

    ml, ds = subject_partitioned_dataset
    bag = ds.download_dataset_bag(version=ds.current_version)
    reachable = set(resolve_element_rids(bag, "Image", reachable=True))

    dataset = bag.as_tf_dataset(
        element_type="Image",
        sample_loader=lambda p, row: tf.constant([0.0]),
        targets=["Quality"],
        target_transform=lambda rec: 0,  # any int; we assert count/shape, not value
        missing="skip",
    )
    rids = {r.decode() if isinstance(r, bytes) else r for *_rest, r in dataset.as_numpy_iterator()}
    assert rids, "empty generator: labels did not resolve (the reported bug)"
    assert rids <= reachable
