"""Live tests of staging feature records in an execution and committing them.

``Execution.add_features`` stages ``FeatureRecord`` rows in the manifest store
(SQLite); ``commit_output_assets`` flushes them to ermrest through the bag-commit
path. The manifest store's own behaviour is unit-tested in
``tests/unit/execution/test_staged_features.py``.

Flush contract: ``Execution.__exit__`` does NOT upload staged features or
assets. It only transitions the execution state, so the caller must call
``commit_output_assets()`` after the ``with`` block.

The three features (a text label, an integer score, and one whose value is an
asset reference) are created on each test's private ``demo`` catalog
(:func:`features`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from unittest import mock

import pytest

from deriva_ml import BuiltinTypes, ColumnDefinition, DerivaML
from deriva_ml.core.exceptions import DerivaMLException, DerivaMLValidationError
from deriva_ml.execution import ExecutionConfiguration


@dataclass
class FeatureSpec:
    """A feature created on the module catalog.

    Attributes:
        record_class: ``FeatureRecord`` subclass for the feature.
        schema: Schema of the feature table.
        table: Feature table name.
    """

    record_class: type
    schema: str
    table: str


@dataclass
class FeatureCatalog:
    """The module catalog with its features, a workflow and target Image RIDs.

    Attributes:
        ml: ``DerivaML`` bound to the catalog.
        workflow: Workflow every test's execution uses.
        image_rids: RIDs of the demo Image rows (the feature targets).
        label: Text feature ``Image_Label``.
        score: Integer feature ``Quality_Score``.
        patch: Feature ``Patch`` whose value is an asset reference.
    """

    ml: DerivaML
    workflow: object
    image_rids: list[str]
    label: FeatureSpec
    score: FeatureSpec
    patch: FeatureSpec

    def execution(self, description: str):
        """Create an execution on the module workflow.

        Args:
            description: Execution description.

        Returns:
            The new execution.

        Example:
            >>> exe = features.execution("stage test")  # doctest: +SKIP
        """
        return self.ml.create_execution(ExecutionConfiguration(description=description, workflow=self.workflow))

    def rows_of(self, spec: FeatureSpec, exe) -> list[dict]:
        """Return the feature-table rows written by ``exe``.

        Args:
            spec: The feature to read.
            exe: The execution whose rows are wanted.

        Returns:
            Rows of the feature table whose ``Execution`` is ``exe``.

        Example:
            >>> rows = features.rows_of(features.label, exe)  # doctest: +SKIP
        """
        table = self.ml.pathBuilder().schemas[spec.schema].tables[spec.table]
        return [r for r in table.entities().fetch() if r.get("Execution") == exe.execution_rid]


def _spec(record_class: type) -> FeatureSpec:
    feature = record_class.feature
    return FeatureSpec(record_class, feature.feature_table.schema.name, feature.feature_table.name)


@pytest.fixture
def features(demo_catalog) -> FeatureCatalog:
    """Create the three test features on this test's private ``demo`` catalog.

    Every test writes (stages, commits, injects a load failure), so each gets
    its own catalog. All features are created through the same ``DerivaML``
    instance the test executes on: two instances have independent model
    caches, so a feature created through one is not visible to
    ``lookup_feature`` on the other.

    Returns:
        The :class:`FeatureCatalog` on the test's catalog.
    """
    ml = demo_catalog.ml
    label = ml.create_feature(
        target_table="Image",
        feature_name="Image_Label",
        metadata=[ColumnDefinition(name="Image_Label", type=BuiltinTypes.text)],
    )
    score = ml.create_feature(
        target_table="Image",
        feature_name="Quality_Score",
        metadata=[ColumnDefinition(name="Quality", type=BuiltinTypes.int4)],
    )
    patch_table = ml.create_asset("Patch", comment="Test patch asset", update_navbar=False)
    patch = ml.create_feature(target_table="Image", feature_name="Patch", assets=[patch_table], update_navbar=False)
    image_rids = [r["RID"] for r in ml._domain_path().tables["Image"].entities().fetch()]
    assert len(image_rids) >= 2, "the demo catalog should have at least two Image rows"
    workflow = ml.create_workflow(name="staged-features", workflow_type="Test Workflow")
    return FeatureCatalog(ml, workflow, image_rids, _spec(label), _spec(score), _spec(patch))


def test_staged_features_commit_once(features) -> None:
    """Staged records are pending in SQLite until the caller commits, and a repeat commit adds nothing.

    Covers: staging writes pending rows (``Execution`` auto-filled) and nothing
    to ermrest; leaving the ``with`` block does not flush; ``commit_output_assets``
    writes exactly one row per record; committing again does not duplicate.
    """
    f = features
    exe = f.execution("stage and commit")
    record = f.label.record_class
    with exe:
        exe.add_features(
            [record(Image=f.image_rids[0], Image_Label="A"), record(Image=f.image_rids[1], Image_Label="B")]
        )
        pending = exe._manifest_store.list_pending_feature_records(exe.execution_rid)
        assert len(pending) == 2
        # No Execution was set on the records: it is filled in from the execution context.
        assert {json.loads(p.record_json)["Execution"] for p in pending} == {exe.execution_rid}
        assert f.rows_of(f.label, exe) == []

    # __exit__ stopped the execution but did not flush (the "crash before flush" state).
    assert len(exe._manifest_store.list_pending_feature_records(exe.execution_rid)) == 2
    assert f.rows_of(f.label, exe) == []

    exe.commit_output_assets()
    assert sorted(r["Image_Label"] for r in f.rows_of(f.label, exe)) == ["A", "B"]

    exe.commit_output_assets()
    assert len(f.rows_of(f.label, exe)) == 2, "a second commit duplicated feature rows"


def test_add_features_rejects_invalid_batches(features) -> None:
    """An empty batch raises ``ValueError`` and a mixed-feature batch ``DerivaMLValidationError``; nothing is staged."""
    f = features
    exe = f.execution("invalid batches")
    with exe:
        with pytest.raises(ValueError):
            exe.add_features([])

        mixed = [
            f.label.record_class(Image=f.image_rids[0], Image_Label="A"),
            f.score.record_class(Image=f.image_rids[0], Quality=5),
        ]
        with pytest.raises(DerivaMLValidationError):
            exe.add_features(mixed)

        assert exe._manifest_store.list_feature_records(exe.execution_rid) == []


def test_commit_rewrites_asset_column_to_uploaded_asset_rid(features) -> None:
    """A feature value holding a local asset path is committed as the RID of the uploaded asset.

    The staged JSON holds the file name; after commit the ermrest row's asset
    column equals the RID the commit assigned to that file. That proves the
    flush order: assets are uploaded first, then features with the path rewritten.
    """
    f = features
    exe = f.execution("asset ordering")
    with exe:
        asset_path = exe.asset_file_path("Patch", "test_patch.bin")
        with asset_path.open("w") as fp:
            fp.write("patch data")
        exe.add_features([f.patch.record_class(Image=f.image_rids[0], Patch=asset_path)])

        (pending,) = exe._manifest_store.list_pending_feature_records(exe.execution_rid)
        assert "test_patch.bin" in json.loads(pending.record_json)["Patch"]
        assert f.rows_of(f.patch, exe) == []

    exe.commit_output_assets()

    (uploaded,) = exe.uploaded_assets[f"{f.ml.default_schema}/Patch"]
    (row,) = f.rows_of(f.patch, exe)
    assert row["Patch"] == uploaded.asset_rid


def test_bag_load_failure_marks_pending_features_failed(features) -> None:
    """A bag-load failure marks every pending feature record failed, with the loader's error.

    The bag-based commit is atomic at load time, so when the load raises, both
    staged feature groups get ``status="failed"`` and the error text, and the
    user can retry from a known state instead of finding records stuck pending.
    ``load_execution_bag`` is patched where it is defined (``execution.py``
    imports it inside the method); the bag-build step still runs.
    """
    f = features
    exe = f.execution("bag-load failure")
    with exe:
        exe.add_features([f.label.record_class(Image=f.image_rids[0], Image_Label="ok")])
        exe.add_features([f.score.record_class(Image=f.image_rids[0], Quality=42)])
        assert len(exe._manifest_store.list_pending_feature_records(exe.execution_rid)) == 2

    injected = RuntimeError("injected bag-load failure for test")
    with mock.patch("deriva_ml.execution.bag_commit.load_execution_bag", side_effect=injected):
        with pytest.raises(DerivaMLException) as exc_info:
            exe.commit_output_assets()

    records = exe._manifest_store.list_feature_records(exe.execution_rid)
    assert [r.status for r in records] == ["failed", "failed"]
    assert all("injected bag-load failure" in (r.error or "") for r in records)
    assert "injected bag-load failure" in str(exc_info.value)
