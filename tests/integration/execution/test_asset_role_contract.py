"""End-to-end test of the directional Asset_Role contract.

The public-API contract (see ``docs/user-guide/executions.md`` —
"How execution-asset roles work"):

    Every asset associated with an execution carries either an
    ``Input_File`` or ``Output_File`` directional ``Asset_Type``
    tag AND its ``{Asset}_Execution`` row has the matching
    ``Asset_Role`` ("Input" or "Output").

    deriva-ml assigns the role and tag; callers don't pass them.

The helper that writes these rows is unit-tested in
``tests/unit/execution/test_asset_upload.py`` (``TestUpdateAssetExecutionTable``).
This file exercises the **full public API** against a live catalog:

- ``asset_file_path`` + ``commit_output_assets`` -> role "Output" +
  ``Output_File`` tag.
- ``create_execution(assets=[...])`` (which downloads the asset) -> role
  "Input" + ``Input_File`` tag.

The motivation is a regression that lived undetected for many months:
``bag_commit._add_asset_rows_to_bag`` wrote ``Asset_Role="Output"`` correctly
but **never** auto-added the ``Output_File`` Asset_Type tag, because no test
exercised the *production* upload path end to end.

One creator execution uploads four assets and one consumer execution takes one
of them as input; both are built once per module (:func:`role_scenario`) and
the tests only read the resulting catalog state.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pytest

from deriva_ml import DerivaML, ExecAssetType, MLAsset, MLVocab
from deriva_ml.execution.execution import Execution, ExecutionConfiguration


@dataclass
class RoleScenario:
    """The executions and assets the role-contract tests inspect.

    Attributes:
        ml: ``DerivaML`` bound to the scenario catalog.
        creator: Execution that uploaded every asset as an output.
        consumer: Execution that took ``consumed`` as an input.
        model_file: RID of an output tagged ``Model_File`` only by the caller.
        untagged: RID of an output uploaded without ``asset_types``.
        explicit: RID of an output whose caller passed ``Output_File`` explicitly.
        consumed: RID of the output the consumer used as an input.
    """

    ml: DerivaML
    creator: Execution
    consumer: Execution
    model_file: str
    untagged: str
    explicit: str
    consumed: str


@pytest.fixture(scope="module")
def role_scenario(ground_states, tmp_path_factory, request) -> Iterator[RoleScenario]:
    """Build the creator and consumer executions once on a module-private ``empty`` catalog.

    Teardown fails the module if a test wrote to the catalog after the
    scenario was built.

    Yields:
        The :class:`RoleScenario`.
    """
    lease = ground_states.lease("empty", tmp_path_factory.mktemp("asset-role"))
    try:
        ml = lease.ml
        ml.add_term(MLVocab.workflow_type, "Test Workflow", description="Workflow type for testing")
        workflow = ml.create_workflow(
            name="Asset Role Contract Test Workflow",
            workflow_type="Test Workflow",
            description="Workflow exercising the Input/Output role contract",
        )
        creator = ml.create_execution(ExecutionConfiguration(description="Role contract creator", workflow=workflow))
        with creator.execute() as exe:
            for name, content, types in [
                ("output.txt", "output content", ExecAssetType.model_file.value),
                # No asset_types: defaults to the table name as the content tag.
                ("notags.txt", "notags", None),
                # The caller passes the directional tag explicitly.
                ("explicit.txt", "explicit", [ExecAssetType.model_file.value, ExecAssetType.output_file.value]),
                ("cross-exec.txt", "cross-execution test", ExecAssetType.model_file.value),
            ]:
                kwargs = {} if types is None else {"asset_types": types}
                path = exe.asset_file_path(MLAsset.execution_asset, f"RoleContract/{name}", **kwargs)
                with path.open("w") as fp:
                    fp.write(content)
        creator.commit_output_assets()
        by_file = {a.file_name: a.asset_rid for a in creator.uploaded_assets["deriva-ml/Execution_Asset"]}

        consumer = ml.create_execution(
            ExecutionConfiguration(
                description="Role contract consumer", workflow=workflow, assets=[by_file["cross-exec.txt"]]
            )
        )
        before = lease.snaptime()
        yield RoleScenario(
            ml=ml,
            creator=creator,
            consumer=consumer,
            model_file=by_file["output.txt"],
            untagged=by_file["notags.txt"],
            explicit=by_file["explicit.txt"],
            consumed=by_file["cross-exec.txt"],
        )
        after = lease.snaptime()
    finally:
        ground_states.release(lease)
    if after != before:
        pytest.fail(f"{request.module.__name__} wrote to its shared scenario catalog (snaptime {before} -> {after})")


class TestOutputAssetRoleContract:
    """Assets uploaded via ``asset_file_path`` + ``commit_output_assets``
    carry ``Asset_Role="Output"`` + ``Output_File`` tag.
    """

    def test_uploaded_output_carries_output_role_and_output_file_tag(self, role_scenario):
        """Regression test for the bag-commit-missing-Output_File bug.

        Pre-fix the asset landed with ``asset_types = ["Model_File"]`` (just the
        caller's content tag); post-fix it also has the directional ``Output_File``,
        the ``{Asset}_Execution`` row has ``Asset_Role="Output"``, and the asset
        has neither the ``Input_File`` tag nor an Input-role link.
        """
        s = role_scenario
        asset = s.ml.lookup_asset(s.model_file)
        tags = set(asset.asset_types)

        assert ExecAssetType.model_file.value in tags, f"content tag lost: {sorted(tags)}"
        assert ExecAssetType.output_file.value in tags, (
            f"Output_File directional tag missing from uploaded asset's tags: {sorted(tags)}; "
            "the bag-commit path's directional-tag auto-add regressed."
        )
        output_executions = asset.list_executions(asset_role="Output")
        assert [e.execution_rid for e in output_executions] == [s.creator.execution_rid]
        assert ExecAssetType.input_file.value not in tags
        assert asset.list_executions(asset_role="Input") == []

    def test_upload_without_content_tag_still_gets_output_file(self, role_scenario):
        """An upload that passes no ``asset_types`` still gets ``Output_File``.

        The default content tag is the table name; the directional tag is the
        floor that must be there alongside it.
        """
        tags = set(role_scenario.ml.lookup_asset(role_scenario.untagged).asset_types)
        assert ExecAssetType.output_file.value in tags, f"Output_File missing from default-types upload: {sorted(tags)}"

    def test_explicit_output_file_tag_not_duplicated(self, role_scenario):
        """When the caller passes ``Output_File`` explicitly, the auto-add must not duplicate it."""
        tags = list(role_scenario.ml.lookup_asset(role_scenario.explicit).asset_types)
        assert tags.count(ExecAssetType.output_file.value) == 1, f"Output_File duplicated in {tags}"
        assert ExecAssetType.model_file.value in tags


class TestInputAssetRoleContract:
    """Assets consumed via ``create_execution(assets=[...])`` carry
    ``Asset_Role="Input"`` + ``Input_File`` tag, additively.
    """

    def test_downloaded_input_carries_input_role_and_input_file_tag(self, role_scenario):
        """The consumed asset keeps its creator's tags, gains ``Input_File``, and links to both executions."""
        s = role_scenario
        asset = s.ml.lookup_asset(s.consumed)
        tags = set(asset.asset_types)

        assert ExecAssetType.input_file.value in tags, f"Input_File missing from consumed asset's tags: {sorted(tags)}"
        # Directional and content tags are additive: the creator's tags survive.
        assert ExecAssetType.output_file.value in tags, f"Output_File lost across consumer download: {sorted(tags)}"
        assert ExecAssetType.model_file.value in tags

        outputs = asset.list_executions(asset_role="Output")
        inputs = asset.list_executions(asset_role="Input")
        assert [e.execution_rid for e in outputs] == [s.creator.execution_rid]
        assert [e.execution_rid for e in inputs] == [s.consumer.execution_rid]


class TestRoleSymmetry:
    """The symmetric Input/Output behaviour of ``Execution.list_assets``."""

    def test_list_assets_by_role_returns_correct_partitions(self, role_scenario):
        """``exe.list_assets(asset_role=...)`` partitions an execution's assets by role.

        The creator sees every asset it uploaded as an Output and none of them as an
        Input; the consumer sees the shared asset as an Input and not as an Output.
        """
        s = role_scenario
        creator_outputs = {a.asset_rid for a in s.creator.list_assets(asset_role="Output")}
        assert {s.model_file, s.untagged, s.explicit, s.consumed} <= creator_outputs
        creator_inputs = {a.asset_rid for a in s.creator.list_assets(asset_role="Input")}
        assert creator_inputs.isdisjoint({s.model_file, s.untagged, s.explicit, s.consumed})

        assert {a.asset_rid for a in s.consumer.list_assets(asset_role="Input")} == {s.consumed}
        assert s.consumed not in {a.asset_rid for a in s.consumer.list_assets(asset_role="Output")}
