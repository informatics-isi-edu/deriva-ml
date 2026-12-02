"""Live-catalog integration tests for :func:`clone_via_bag`.

These tests stand up a real source catalog (populated by the demo
fixtures), build a bag, load it into a freshly-created destination
catalog, and verify that the destination's row counts match the
source. They cover the bag pipeline end-to-end — the network round
trips, the export-engine driver, the bag's on-disk artifact, the
loader's FK-safe insert ordering, and (where applicable) the policy
parameters that route asset bytes.

Each test gets its own destination catalog so that runs are isolated.
Source catalogs come from the shared read-only
``demo_catalog_ro`` fixture; the destination is the per-test ``dest_catalog``
fixture in ``conftest.py``.

"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from deriva.bag.anchors import RIDAnchor
from deriva.bag.traversal import (
    AssetMode,
    FKTraversalPolicy,
)

from deriva_ml import FileSpec, MLVocab
from deriva_ml.catalog.clone_via_bag import (
    CloneViaBagResult,
    clone_via_bag,
)
from deriva_ml.core.constants import ML_SCHEMA, SENTINEL_FILE_URL
from deriva_ml.execution import ExecutionConfiguration
from deriva_ml.schema.create_schema import _ensure_sentinels

if TYPE_CHECKING:
    from deriva.core import ErmrestCatalog

    from tests.integration.ground_states import CatalogLease


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _row_count(catalog: "ErmrestCatalog", schema: str, table: str) -> int:
    """Return the row count of ``schema.table`` via path builder."""
    pb = catalog.getPathBuilder()
    return len(list(pb.schemas[schema].tables[table].path.entities().fetch()))


def _count_by_table(catalog: "ErmrestCatalog", schema: str, tables: list[str]) -> dict[str, int]:
    """Return ``{table: row_count}`` for each table in ``tables``."""
    return {t: _row_count(catalog, schema, t) for t in tables}


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------


def test_clone_via_bag_end_to_end_default_policy(
    demo_catalog_ro: CatalogLease,
    dest_catalog: CatalogLease,
    tmp_path: Path,
) -> None:
    """Default policy clones a Dataset-anchored slice end-to-end.

    Builds a bag rooted at the top-level Dataset RID from a source
    catalog populated by the demo fixture, then loads it into a
    fresh destination catalog. The destination must contain
    exactly the dataset's transitive members for each reachable
    table — not the source's full row count, since the demo
    catalog has rows outside the dataset's slice.
    """
    source_ml, dataset_desc = demo_catalog_ro.ml, demo_catalog_ro.dataset_description
    root_rid = dataset_desc.dataset.dataset_rid

    # Compute the dataset's expected member counts (recursive over
    # nested datasets). The bag's Subject/Image/Observation row
    # counts at the destination must match these exactly.
    source_dataset = source_ml.lookup_dataset(root_rid)
    expected_members = source_dataset.list_dataset_members(recurse=True)
    expected_subject_count = len({m["RID"] for m in expected_members.get("Subject", [])})
    expected_image_count = len({m["RID"] for m in expected_members.get("Image", [])})
    assert expected_subject_count > 0
    assert expected_image_count > 0

    output_dir = tmp_path / "bag"

    result = clone_via_bag(
        source_hostname=source_ml.catalog.deriva_server.server,
        source_catalog_id=str(source_ml.catalog.catalog_id),
        dest_hostname=dest_catalog.hostname,
        dest_catalog_id=dest_catalog.catalog_id,
        root_rid=root_rid,
        output_dir=output_dir,
    )

    # Smoke checks on the result object.
    assert isinstance(result, CloneViaBagResult)
    assert result.source_catalog_id == str(source_ml.catalog.catalog_id)
    assert result.dest_catalog_id == dest_catalog.catalog_id
    assert result.bag_path.exists()
    assert result.bag_path.is_dir()
    assert result.load_report.total_rows_inserted > 0

    # Destination contains AT LEAST the dataset's explicit members
    # (the clone preserves the dataset's content) and AT MOST the
    # source's full rows (the clone doesn't fabricate). Anywhere
    # between is the legitimate transitively-related expansion —
    # Images reached via Subject_Image from member Subjects, etc.
    src_subject = _row_count(source_ml.catalog, source_ml.default_schema, "Subject")
    src_image = _row_count(source_ml.catalog, source_ml.default_schema, "Image")
    dst_subject = _row_count(dest_catalog.ml.catalog, source_ml.default_schema, "Subject")
    dst_image = _row_count(dest_catalog.ml.catalog, source_ml.default_schema, "Image")
    assert expected_subject_count <= dst_subject <= src_subject, (
        f"Subject: expected ≥{expected_subject_count} (dataset members) "
        f"and ≤{src_subject} (source total), got {dst_subject}"
    )
    assert expected_image_count <= dst_image <= src_image, (
        f"Image: expected ≥{expected_image_count} (dataset members) and ≤{src_image} (source total), got {dst_image}"
    )


def test_clone_via_bag_rows_only_skips_asset_uploads(
    demo_catalog_ro: CatalogLease,
    dest_catalog: CatalogLease,
    tmp_path: Path,
) -> None:
    """``AssetMode.ROWS_ONLY`` inserts rows but uploads zero asset bytes.

    The ROWS_ONLY policy is the cheap path: the bag still records
    the Image rows but the loader doesn't push their byte contents
    into the destination Hatrac. We verify both: row counts match,
    and the load report shows ``assets_attempted == 0``.
    """
    source_ml, dataset_desc = demo_catalog_ro.ml, demo_catalog_ro.dataset_description
    root_rid = dataset_desc.dataset.dataset_rid

    # ``clone_via_bag`` merges deriva-ml clone defaults (vocab_export=FULL,
    # terminal_tables={Execution,Workflow}, dangling_fk_strategy=DELETE)
    # into the caller's policy where the caller left library defaults.
    # Only ``asset_mode=ROWS_ONLY`` is the explicit choice we want to
    # exercise here; the rest come from the merge.
    policy = FKTraversalPolicy(asset_mode=AssetMode.ROWS_ONLY)

    # Expected member count is computed from the dataset itself
    # (recurse=True over nested datasets), not from the source's
    # full row count, since the demo catalog seeds rows outside
    # the dataset slice.
    source_dataset = source_ml.lookup_dataset(root_rid)
    expected_members = source_dataset.list_dataset_members(recurse=True)
    expected_image_count = len({m["RID"] for m in expected_members.get("Image", [])})
    assert expected_image_count > 0

    result = clone_via_bag(
        source_hostname=source_ml.catalog.deriva_server.server,
        source_catalog_id=str(source_ml.catalog.catalog_id),
        dest_hostname=dest_catalog.hostname,
        dest_catalog_id=dest_catalog.catalog_id,
        root_rid=root_rid,
        output_dir=tmp_path / "bag",
        policy=policy,
    )

    # No asset upload attempts happened.
    total_attempts = sum(s.assets_attempted for s in result.load_report.table_stats.values())
    assert total_attempts == 0, f"ROWS_ONLY must not invoke asset upload, got {total_attempts} attempts"

    # Image rows land in the destination — at least the dataset's
    # explicit Image members and at most the source's full Image
    # set. Between is the transitively-related expansion (Images
    # reached via Subject_Image from member Subjects, etc).
    src_images = _row_count(source_ml.catalog, source_ml.default_schema, "Image")
    dst_images = _row_count(dest_catalog.ml.catalog, source_ml.default_schema, "Image")
    assert expected_image_count <= dst_images <= src_images, (
        f"Image: expected ≥{expected_image_count} (dataset members) and ≤{src_images} (source total), got {dst_images}"
    )


def test_clone_via_bag_rid_anchor_scopes_walk(
    demo_catalog_ro: CatalogLease,
    dest_catalog: CatalogLease,
    tmp_path: Path,
) -> None:
    """A single-RID anchor walks only the reachable slice, not the full catalog.

    Anchored at one Subject RID, the destination should land **one**
    Subject (not the full source population). Verifies the bag walker
    is honoring anchor scope rather than dumping the whole table.
    """
    source_ml = demo_catalog_ro.ml

    # Pick one Subject RID to anchor at.
    pb = source_ml.catalog.getPathBuilder()
    subjects = list(pb.schemas[source_ml.default_schema].tables["Subject"].path.entities().fetch())
    src_total_subjects = len(subjects)
    assert src_total_subjects > 1, (
        "demo fixture should have multiple subjects so the scoped walk has something to exclude"
    )
    one_subject_rid = subjects[0]["RID"]

    result = clone_via_bag(
        source_hostname=source_ml.catalog.deriva_server.server,
        source_catalog_id=str(source_ml.catalog.catalog_id),
        dest_hostname=dest_catalog.hostname,
        dest_catalog_id=dest_catalog.catalog_id,
        anchors=[RIDAnchor(table="Subject", rids=[one_subject_rid])],
        output_dir=tmp_path / "bag",
    )

    assert result.load_report.total_rows_inserted > 0

    dst_subjects = _row_count(dest_catalog.ml.catalog, source_ml.default_schema, "Subject")
    assert dst_subjects == 1, (
        f"expected exactly the anchored Subject, got {dst_subjects} (source had {src_total_subjects})"
    )


def test_clone_via_bag_maps_sentinel_file_onto_destination_sentinel(
    demo_catalog_ro: CatalogLease,
    dest_catalog: CatalogLease,
    tmp_path: Path,
) -> None:
    """A slice holding the source's sentinel File lands on the destination's own.

    Every deriva-ml catalog seeds an unknown-provenance File sentinel under
    the same reserved ``tag:`` URL, and ``File.URL`` is a unique key. The
    clone must neither fetch the sentinel's (nonexistent) bytes nor insert
    a second sentinel: it matches the row by URL and rewrites the FKs that
    point at it. The destination's sentinel is re-seeded first so its RID
    differs from the source's, the general case for independent catalogs.
    """
    source_ml = demo_catalog_ro.ml
    src_sentinel = source_ml.unknown_provenance_file_rid()

    dest_ml_schema = dest_catalog.ml.catalog.getPathBuilder().schemas[ML_SCHEMA]
    dest_file = dest_ml_schema.tables["File"]
    dest_file.filter(dest_file.URL == SENTINEL_FILE_URL).delete()
    _ensure_sentinels(dest_ml_schema)
    dst_sentinel = dest_catalog.ml.unknown_provenance_file_rid()
    assert dst_sentinel != src_sentinel

    # The demo's input-less executions link the source sentinel as an Input.
    src_file_exec = source_ml.catalog.getPathBuilder().schemas[ML_SCHEMA].tables["File_Execution"]
    src_edges = list(src_file_exec.filter(src_file_exec.File == src_sentinel).entities().fetch())
    assert src_edges, "demo fixture should link the sentinel as an execution input"

    result = clone_via_bag(
        source_hostname=source_ml.catalog.deriva_server.server,
        source_catalog_id=str(source_ml.catalog.catalog_id),
        dest_hostname=dest_catalog.hostname,
        dest_catalog_id=dest_catalog.catalog_id,
        anchors=[RIDAnchor(table="File", rids=[src_sentinel])],
        output_dir=tmp_path / "bag",
    )

    assert result.load_report.table_stats[f"{ML_SCHEMA}.File"].rows_matched_by_columns == 1
    sentinel_rows = list(dest_file.filter(dest_file.URL == SENTINEL_FILE_URL).entities().fetch())
    assert [r["RID"] for r in sentinel_rows] == [dst_sentinel]

    dest_file_exec = dest_ml_schema.tables["File_Execution"]
    dest_edges = list(dest_file_exec.entities().fetch())
    assert {r["RID"] for r in dest_edges} == {r["RID"] for r in src_edges}
    assert {r["File"] for r in dest_edges} == {dst_sentinel}


def test_clone_via_bag_carries_registered_files_as_references(
    demo_catalog: CatalogLease,
    writable_dest_catalog: CatalogLease,
    tmp_path: Path,
) -> None:
    """``add_files`` rows are cloned as references under the default upload policy.

    ``FileSpec`` records every registered file under a ``tag:`` URI naming a
    path on the registering machine; ``deriva-ml:File`` hosts no bytes. The
    default policy (``UPLOAD_IF_MISSING``) materializes the bag before the
    load, so a ``File`` row in ``fetch.txt`` failed the clone. The rows must
    arrive with their URLs unchanged, and none of them may be fetched.
    """
    source_ml = demo_catalog.ml
    tree = tmp_path / "files"
    tree.mkdir()
    for name in ("a.txt", "b.txt"):
        (tree / name).write_text(name)

    source_ml.add_term(MLVocab.workflow_type, "File Clone Test", description="Registers files to clone")
    workflow = source_ml.create_workflow(name="File Clone Test", workflow_type="File Clone Test")
    execution = source_ml.create_execution(ExecutionConfiguration(workflow=workflow, description="register files"))
    with execution.execute() as exe:
        root = exe.add_files(FileSpec.create_filespecs(tree, "Files to clone"), description="Files to clone")

    src_files = {m["RID"]: m["URL"] for m in root.list_dataset_members(recurse=True)["File"]}
    assert len(src_files) == 2
    assert all(url.startswith("tag:") for url in src_files.values())

    result = clone_via_bag(
        source_hostname=source_ml.catalog.deriva_server.server,
        source_catalog_id=str(source_ml.catalog.catalog_id),
        dest_hostname=writable_dest_catalog.hostname,
        dest_catalog_id=writable_dest_catalog.catalog_id,
        root_rid=root.dataset_rid,
        output_dir=tmp_path / "bag",
    )

    fetch_txt = result.bag_path / "fetch.txt"
    assert not fetch_txt.exists() or "tag:" not in fetch_txt.read_text()
    dest_file = writable_dest_catalog.ml.catalog.getPathBuilder().schemas[ML_SCHEMA].tables["File"]
    dest_files = {r["RID"]: r["URL"] for r in dest_file.filter(dest_file.RID.in_(list(src_files))).entities().fetch()}
    assert dest_files == src_files
