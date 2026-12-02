"""Live tests of what ``commit_output_assets`` writes for staged assets.

Complements ``test_commit_lifecycle.py`` (which pins the three entry points'
end state) with the asset-row details of the bag-commit upload:

* the committed ``Execution_Asset`` row has the real hatrac URL and MD5 and a
  RID that was minted from the lease table (Bug E.2);
* two executions uploading the same bytes and file name resolve to one catalog
  row (soft mode, the default when the table has no strict annotation);
* an asset whose table has a NOT NULL metadata column is refused at commit
  when the metadata is missing (Bug C);
* a nullable metadata column left absent is written as SQL NULL, not as a
  stringified ``None`` (Bug C).

The strict-mode check (an annotated table raising on a RID mismatch) is
covered by ``tests/integration/core/test_strict_preallocated_rid.py`` and the
deriva-py tests.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from deriva_ml import BuiltinTypes, ColumnDefinition, DerivaML, MLVocab
from deriva_ml.core.exceptions import DerivaMLValidationError

TEST_WORKFLOW = "Test Workflow"


def _workflow(ml: DerivaML, name: str):
    """Add the ``Test Workflow`` type to ``ml``'s catalog and create a workflow.

    Args:
        ml: The ``DerivaML`` for a private catalog.
        name: Workflow name.

    Returns:
        The new workflow.

    Example:
        >>> wf = _workflow(empty_ml, "commit paths")  # doctest: +SKIP
    """
    ml.add_term(MLVocab.workflow_type, TEST_WORKFLOW, description="for commit asset-path tests")
    return ml.create_workflow(name=name, workflow_type=TEST_WORKFLOW, description="for commit asset-path tests")


def _scored_asset_table(ml: DerivaML) -> str:
    """Create an asset table with one NOT NULL and one nullable metadata column.

    Args:
        ml: The ``DerivaML`` for a private catalog.

    Returns:
        The table name, ``Scored_Asset`` (columns ``Score`` NOT NULL, ``Note`` nullable).

    Example:
        >>> table = _scored_asset_table(empty_ml)  # doctest: +SKIP
    """
    ml.create_asset(
        "Scored_Asset",
        column_defs=[
            ColumnDefinition(name="Score", type=BuiltinTypes.int4, nullok=False),
            ColumnDefinition(name="Note", type=BuiltinTypes.text, nullok=True),
        ],
        update_navbar=False,
    )
    return "Scored_Asset"


def _stage(exe, table: str, src: Path, **kwargs) -> None:
    """Stage ``src`` as an output asset of ``table`` and finish the execution body.

    Args:
        exe: A created execution.
        table: Asset table name.
        src: Local file to stage.
        **kwargs: Passed to ``asset_file_path`` (e.g. ``metadata``, ``rename_file``).

    Example:
        >>> _stage(exe, "Execution_Asset", Path("a.bin"))  # doctest: +SKIP
    """
    with exe.execute():
        exe.asset_file_path(table, src, asset_types=table, **kwargs)


def test_commit_writes_asset_row_with_hatrac_url_and_leased_rid(empty_ml, tmp_path):
    """An ``Execution_Asset`` commit lands one row with real URL and MD5, and its RID came from a lease."""
    src = tmp_path / "smoke.bin"
    src.write_bytes(b"commit smoke " * 32)
    md5 = hashlib.md5(src.read_bytes()).hexdigest()
    exe = empty_ml.create_execution(description="commit-row", workflow=_workflow(empty_ml, "commit row"))
    _stage(exe, "Execution_Asset", src)

    report = exe.commit_output_assets()

    assert report.total_failed == 0, f"failures: {report.errors}"
    assert report.total_uploaded == 1
    assets = empty_ml.pathBuilder().schemas["deriva-ml"].tables["Execution_Asset"]
    rows = list(assets.filter(assets.MD5 == md5).filter(assets.Filename == "smoke.bin").entities().fetch())
    assert len(rows) == 1
    assert "/hatrac/" in rows[0]["URL"]
    leases = empty_ml.catalog.getPathBuilder().schemas["public"].tables["ERMrest_RID_Lease"]
    assert len(list(leases.filter(leases.RID == rows[0]["RID"]).entities().fetch())) == 1, (
        f"row RID {rows[0]['RID']} is not in the lease table; the RID was not minted from a lease (Bug E.2)"
    )


def test_soft_mode_second_upload_adopts_existing_rid(empty_ml, tmp_path):
    """Two executions upload the same file; the second adopts the first's row instead of failing or duplicating."""
    src = tmp_path / "shared.bin"
    src.write_bytes(b"shared artifact " * 32)
    md5 = hashlib.md5(src.read_bytes()).hexdigest()
    wf = _workflow(empty_ml, "soft mode")
    assets = empty_ml.pathBuilder().schemas["deriva-ml"].tables["Execution_Asset"]

    exe1 = empty_ml.create_execution(description="soft-1", workflow=wf)
    _stage(exe1, "Execution_Asset", src)
    assert exe1.commit_output_assets().total_failed == 0
    (first,) = list(assets.filter(assets.MD5 == md5).entities().fetch())

    copy = tmp_path / "shared-copy.bin"
    copy.write_bytes(src.read_bytes())
    exe2 = empty_ml.create_execution(description="soft-2", workflow=wf)
    _stage(exe2, "Execution_Asset", copy, rename_file="shared.bin")  # same Filename, so the same dedup key
    report2 = exe2.commit_output_assets()

    assert report2.total_failed == 0, f"soft-mode upload should succeed but failed: {report2.errors}"
    rows = list(assets.filter(assets.MD5 == md5).entities().fetch())
    assert [r["RID"] for r in rows] == [first["RID"]]


def test_commit_with_missing_required_metadata_raises_validation(empty_ml, tmp_path):
    """Staging an asset without a NOT NULL metadata column makes the commit raise, naming the column."""
    table = _scored_asset_table(empty_ml)
    src = tmp_path / "required.bin"
    src.write_bytes(b"required missing " * 32)
    exe = empty_ml.create_execution(description="required", workflow=_workflow(empty_ml, "required missing"))
    _stage(exe, table, src)  # no metadata

    with pytest.raises(DerivaMLValidationError, match="Score"):
        exe.commit_output_assets()


def test_commit_with_missing_nullable_metadata_writes_sql_null(empty_ml, tmp_path):
    """A nullable metadata column left absent is written as SQL NULL, not ``"None"`` or ``"__NULL__"``."""
    table = _scored_asset_table(empty_ml)
    src = tmp_path / "nullable.bin"
    src.write_bytes(b"nullable missing " * 32)
    md5 = hashlib.md5(src.read_bytes()).hexdigest()
    exe = empty_ml.create_execution(description="nullable", workflow=_workflow(empty_ml, "nullable missing"))
    _stage(exe, table, src, metadata={"Score": 7})  # only the required column

    report = exe.commit_output_assets()

    assert report.total_failed == 0, f"failures: {report.errors}"
    assert report.total_uploaded == 1
    assets = empty_ml.pathBuilder().schemas[empty_ml.default_schema].tables[table]
    (row,) = list(assets.filter(assets.MD5 == md5).entities().fetch())
    assert row["Score"] == 7
    assert row["Note"] is None, f"expected SQL NULL for Note, got {row['Note']!r}"
