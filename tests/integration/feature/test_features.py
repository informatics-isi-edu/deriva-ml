"""Live tests for feature definitions: creation, discovery, deletion, and bag parity.

The read-only tests share one ``demo_catalog_ro`` (and its ``demo_bag_ro``): the
demo catalog's three features are ``Subject.Health``, ``Image.BoundingBox`` and
``Image.Quality``. Tests that create or delete features or workflows get a
private ``empty_ml``. Adding feature values and committing them is covered in
``tests/integration/execution/test_staged_features.py`` (text, integer and
asset-valued features) and ``test_feature_values.py`` (term-valued features).
"""

import pytest
from pydantic import ValidationError

from deriva_ml import (
    BuiltinTypes,
    ColumnDefinition,
    DerivaML,
    DerivaMLException,
)
from deriva_ml import MLVocab as vc
from deriva_ml.execution import ExecutionConfiguration
from deriva_ml.execution.workflow import Workflow


class TestFeatures:
    def test_feature_record_class_columns(self, demo_catalog_ro):
        """feature_record_class buckets each feature's columns by kind, by name and by count.

        Pins the classification by name, not just bucket sizes: a regression that
        swapped two columns between buckets (e.g. put the structural ``Execution``
        FK in ``value_columns``) would keep the sizes right while breaking
        selectors and asset upload. The three structural FKs (``Execution``,
        ``Feature_Name``, the target-table FK) must be in no bucket; see
        ``Feature.__init__``'s ``assoc_fkeys`` subtraction.
        """
        ml = demo_catalog_ro.ml

        subject_health_feature = ml.feature_record_class("Subject", "Health")
        assert len(subject_health_feature.asset_columns()) == 0
        assert len(subject_health_feature.term_columns()) == 1
        assert len(subject_health_feature.feature_columns()) == 2
        assert len(subject_health_feature.value_columns()) == 1

        bounding_box_feature = ml.feature_record_class("Image", "BoundingBox")
        assert len(bounding_box_feature.asset_columns()) == 1
        assert len(bounding_box_feature.term_columns()) == 0
        assert len(bounding_box_feature.feature_columns()) == 1
        assert len(bounding_box_feature.value_columns()) == 0

        image_quality_feature = ml.feature_record_class("Image", "Quality")
        assert len(image_quality_feature.asset_columns()) == 0
        assert len(image_quality_feature.term_columns()) == 1
        assert len(image_quality_feature.feature_columns()) == 1

        # Subject.Health: one term column (the SubjectHealth vocab FK), one value
        # column (the int2 Scale metadata column), no asset columns.
        health = next(f for f in ml.model.find_features("Subject") if f.feature_name == "Health")
        assert {c.name for c in health.term_columns} == {"SubjectHealth"}
        assert {c.name for c in health.value_columns} == {"Scale"}
        assert {c.name for c in health.asset_columns} == set()

        # Image.BoundingBox: one asset column, no terms, no plain values.
        bbox = next(f for f in ml.model.find_features("Image") if f.feature_name == "BoundingBox")
        assert len({c.name for c in bbox.asset_columns}) == 1
        assert {c.name for c in bbox.term_columns} == set()
        assert {c.name for c in bbox.value_columns} == set()

        # Image.Quality: one term column (the ImageQuality vocab FK), no asset/value.
        quality = next(f for f in ml.model.find_features("Image") if f.feature_name == "Quality")
        assert {c.name for c in quality.term_columns} == {"ImageQuality"}
        assert {c.name for c in quality.asset_columns} == set()
        assert {c.name for c in quality.value_columns} == set()

        structural = {"Execution", "Feature_Name"}
        for feat, target_fk in [(health, "Subject"), (bbox, "Image"), (quality, "Image")]:
            all_buckets = (
                {c.name for c in feat.asset_columns}
                | {c.name for c in feat.term_columns}
                | {c.name for c in feat.value_columns}
            )
            leaked = (structural | {target_fk}) & all_buckets
            assert not leaked, (
                f"{feat.target_table.name}.{feat.feature_name}: structural FK columns leaked into a "
                f"classification bucket: {leaked}."
            )

    def test_create_feature_with_bad_table_arguments_raises(self, empty_ml):
        """create_feature names the offending parameter when ``assets`` or ``terms`` is wrong.

        A regular domain table passed as ``assets=[...]`` must be reported as not
        an asset table, and one passed as ``terms=[...]`` as not a vocabulary table.
        """
        with pytest.raises(DerivaMLException, match="asset table"):
            empty_ml.create_feature(
                target_table="Subject",
                feature_name="BadAssetFeature",
                assets=["Subject"],  # not an asset table
                terms=[],
                metadata=[ColumnDefinition(name="value", type=BuiltinTypes.text)],
            )

        with pytest.raises(DerivaMLException, match="vocabulary table"):
            empty_ml.create_feature(
                target_table="Image",
                feature_name="BadVocabFeature",
                assets=[],
                terms=["Subject"],  # not a vocabulary
                metadata=[ColumnDefinition(name="value", type=BuiltinTypes.text)],
            )

    def test_lookup_feature(self, demo_catalog_ro):
        ml = demo_catalog_ro.ml

        assert "Health" == ml.lookup_feature("Subject", "Health").feature_name
        with pytest.raises(DerivaMLException):
            ml.lookup_feature("Foobar", "Health")

        with pytest.raises(DerivaMLException):
            ml.lookup_feature("Subject", "SubjectHealth1")

    def test_find_features(self, demo_catalog_ro):
        """Test find_features with and without table argument."""
        ml = demo_catalog_ro.ml

        # Test finding features for a specific table
        subject_features = ml.find_features("Subject")
        assert "Health" in [f.feature_name for f in subject_features]
        assert all(f.target_table.name == "Subject" for f in subject_features)

        image_features = ml.find_features("Image")
        assert "BoundingBox" in [f.feature_name for f in image_features]
        assert "Quality" in [f.feature_name for f in image_features]
        assert all(f.target_table.name == "Image" for f in image_features)

        # Test finding all features (no table argument)
        all_features = list(ml.find_features())
        all_feature_names = [f.feature_name for f in all_features]
        assert "Health" in all_feature_names
        assert "BoundingBox" in all_feature_names
        assert "Quality" in all_feature_names

        # No duplicates: each feature appears exactly once. Without this the
        # no-table-arg branch of find_features rediscovers each association table
        # once per FK target (target table, Execution, Feature_Name vocab, and
        # every term-vocab the feature references), producing N copies of each
        # Feature object.
        feature_table_qnames = [f"{f.feature_table.schema.name}.{f.feature_table.name}" for f in all_features]
        assert len(feature_table_qnames) == len(set(feature_table_qnames)), (
            f"find_features() returned duplicates: {feature_table_qnames}"
        )

        # Total equals the sum of per-target-table feature lists.
        assert len(all_features) == len(list(subject_features)) + len(list(image_features))

        # Every returned Feature has a target_table that is the actual feature
        # target, not the Execution table and not a vocabulary table.
        for f in all_features:
            assert f.target_table.name != "Execution", f"Feature {f.feature_name} has Execution as target_table"
            assert not ml.model.is_vocabulary(f.target_table), (
                f"Feature {f.feature_name} has vocabulary {f.target_table.name} as target_table"
            )

    def test_feature_record_rejects_unknown_field(self, demo_catalog_ro):
        """A feature record class refuses a field that is not a column of the feature."""
        ml = demo_catalog_ro.ml
        subject_rid = next(iter(ml._domain_path().tables["Subject"].entities().fetch()))["RID"]
        SubjectHealthFeature = ml.feature_record_class("Subject", "Health")

        SubjectHealthFeature(Subject=subject_rid, SubjectHealth="Sick", Scale=23)  # valid
        with pytest.raises(ValidationError):
            SubjectHealthFeature(Subject=subject_rid, SubjectHealth="Sick", Scale=23, Foo="Bar")

    def test_download_feature(self, demo_catalog_ro, demo_bag_ro):
        """A bag carries the same feature definitions and (Subject, Execution) values as the catalog."""
        ml = demo_catalog_ro.ml
        bag = demo_bag_ro

        subject_rids = {r["RID"] for r in bag.get_table_as_dict("Subject")}
        image_rids = {r["RID"] for r in bag.get_table_as_dict("Image")}

        # Check to see if the bag has the same features defined as the catalog.
        for t in ("Subject", "Image"):
            catalog_defs = [f"{f.target_table.name}:{f.feature_name}" for f in ml.model.find_features(t)]
            bag_defs = [f"{f.target_table.name}:{f.feature_name}" for f in bag.find_features(t)]
            assert catalog_defs == bag_defs

        # The feature-row's own RID is not exposed on FeatureRecord (stripped by
        # Feature's skip_columns), so compare by (Subject, Execution), which
        # identifies a feature value per (target, execution) pair.
        catalog_feature_values = {
            (f.Subject, f.Execution) for f in ml.feature_values("Subject", "Health") if f.Subject in subject_rids
        }
        bag_feature_values = {(f.Subject, f.Execution) for f in bag.feature_values("Subject", "Health")}
        assert catalog_feature_values
        assert catalog_feature_values == bag_feature_values

        for t in ["Subject", "Image"]:
            for f in ml.model.find_features(t):
                catalog_features = [
                    {"Execution": e.model_dump()["Execution"], "Feature_Name": e.Feature_Name, t: e.model_dump()[t]}
                    for e in ml.feature_values(t, f.feature_name)
                    if e.model_dump()[t] in (subject_rids | image_rids)
                ]
                catalog_features.sort(key=lambda x: x[t])
                bag_features = [
                    {"Execution": e.model_dump()["Execution"], "Feature_Name": e.Feature_Name, t: e.model_dump()[t]}
                    for e in bag.feature_values(t, f.feature_name)
                ]
                bag_features.sort(key=lambda x: x[t])
                assert catalog_features == bag_features

    def test_bag_find_features_no_arg_dedups(self, demo_catalog_ro, demo_bag_ro):
        """``DatasetBag.find_features()`` (no arg) yields each feature exactly once.

        Regression test for the bag-side counterpart of the find_features
        duplicates bug: the no-arg case used to iterate every table and
        revisit each association table once per FK target it carried,
        yielding 3+ copies of every Feature object. It now delegates to the
        model's deduplicated walk. Pins that:

        1. the bag's no-arg result is the same set as the live catalog's;
        2. it has no duplicates by qualified feature-table name;
        3. it covers the union of its per-table calls.
        """
        bag = demo_bag_ro
        bag_features = list(bag.find_features())
        catalog_features = list(demo_catalog_ro.ml.find_features())

        bag_keys = {(f.feature_table.schema.name, f.feature_table.name) for f in bag_features}
        catalog_keys = {(f.feature_table.schema.name, f.feature_table.name) for f in catalog_features}
        assert bag_keys == catalog_keys, (
            f"bag only: {bag_keys - catalog_keys}; catalog only: {catalog_keys - bag_keys}."
        )

        bag_qnames = [f"{f.feature_table.schema.name}.{f.feature_table.name}" for f in bag_features]
        assert len(bag_qnames) == len(set(bag_qnames)), f"bag.find_features() emitted duplicates: {bag_qnames}."

        per_table_keys: set[tuple[str, str]] = set()
        for tname in ("Subject", "Image"):
            for f in bag.find_features(tname):
                per_table_keys.add((f.feature_table.schema.name, f.feature_table.name))
        assert per_table_keys <= bag_keys, (
            f"bag.find_features() missed features that per-table calls surfaced: {per_table_keys - bag_keys}."
        )

    def test_delete_feature(self, empty_ml):
        """delete_feature returns True after a successful drop, False when there is nothing to drop."""
        self.create_features(empty_ml)
        assert "Health" in [f.feature_name for f in empty_ml.model.find_features("Subject")]

        assert empty_ml.delete_feature("Subject", "Health") is True
        assert "Health" not in [f.feature_name for f in empty_ml.model.find_features("Subject")]

        # Already gone, and a name that never existed: False, not an exception.
        assert empty_ml.delete_feature("Subject", "Health") is False
        assert empty_ml.delete_feature("Subject", "NonexistentFeature") is False

    def create_features(self, ml_instance: DerivaML):
        ml_instance.create_vocabulary("SubjectHealth", "A vocab")
        ml_instance.create_vocabulary("SubjectHealth1", "A vocab")
        for t in ["SubjectHealth", "SubjectHealth1"]:
            ml_instance.add_term(
                t,
                "Sick",
                description="The subject self reports that they are sick",
            )
            ml_instance.add_term(
                t,
                "Well",
                description="The subject self reports that they feel well",
            )

        ml_instance.create_vocabulary("ImageQuality", "Controlled vocabulary for image quality")
        ml_instance.add_term("ImageQuality", "Good", description="The image is good")
        ml_instance.add_term("ImageQuality", "Bad", description="The image is bad")
        box_asset = ml_instance.create_asset("BoundingBox", comment="A file that contains a cropped version of a image")

        ml_instance.create_feature(
            "Subject",
            "Health",
            terms=["SubjectHealth", "SubjectHealth1"],
            metadata=[ColumnDefinition(name="Scale", type=BuiltinTypes.int2, nullok=True)],
            optional=["Scale"],
        )
        ml_instance.create_feature("Image", "BoundingBox", assets=[box_asset])
        ml_instance.create_feature("Image", "Quality", terms=["ImageQuality"])


def test_list_workflow_executions_returns_matching_rids(empty_ml) -> None:
    """list_workflow_executions returns all execution RIDs that ran a given workflow."""
    empty_ml.add_term(vc.workflow_type, "Test Workflow", description="Workflow type for testing")
    wf_rid = empty_ml._add_workflow(
        Workflow(
            name="S2_test_wf",
            url="https://example.com/s2_test",
            workflow_type="Test Workflow",
            description="S2 list_workflow_executions coverage",
            checksum="a" * 64,
        )
    )
    # Two executions against the same workflow
    wf = empty_ml.lookup_workflow(wf_rid)
    cfg = ExecutionConfiguration(description="exec 1", workflow=wf)
    with empty_ml.create_execution(cfg) as exe1:
        pass
    with empty_ml.create_execution(cfg) as exe2:
        pass
    rids = empty_ml.list_workflow_executions(wf_rid)
    assert exe1.execution_rid in rids
    assert exe2.execution_rid in rids
    # Unique entries
    assert len(rids) == len(set(rids))


def test_list_workflow_executions_by_workflow_type_name(empty_ml) -> None:
    """list_workflow_executions accepts a Workflow_Type name (not just an RID)."""
    wf_type_name = "S2_ListWF_TypeNameTest"
    empty_ml.add_term(vc.workflow_type, wf_type_name, description="Workflow type for type-name test")
    wf_rid = empty_ml._add_workflow(
        Workflow(
            name="S2_type_wf",
            url="https://example.com/s2_type",
            workflow_type=wf_type_name,
            description="S2 workflow type name coverage",
            checksum="b" * 64,
        )
    )
    wf = empty_ml.lookup_workflow(wf_rid)
    cfg = ExecutionConfiguration(description="exec", workflow=wf)
    with empty_ml.create_execution(cfg) as exe:
        pass
    rids = empty_ml.list_workflow_executions(wf_type_name)
    # Exact set: this test owns all executions of this unique type
    assert set(rids) == {exe.execution_rid}


def test_list_workflow_executions_unknown_raises(demo_catalog_ro) -> None:
    """Unknown workflow raises DerivaMLException."""
    with pytest.raises(DerivaMLException):
        demo_catalog_ro.ml.list_workflow_executions("nonexistent-workflow-xyz")
