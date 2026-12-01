"""Contract tests for the template-backed catalog fixtures (``tests/integration/``)."""

from __future__ import annotations

from deriva_ml.core.constants import SENTINEL_WORKFLOW_URL

from .ground_states import CatalogLease, GroundStates


def _rows(lease: CatalogLease, schema: str, table: str) -> list[dict]:
    return list(lease.ml.pathBuilder().schemas[schema].tables[table].entities().fetch())


def test_empty_catalog_is_pristine(empty_catalog: CatalogLease) -> None:
    """``empty`` has the schemas and sentinels, and no domain data or user workflows."""
    assert _rows(empty_catalog, "test-schema", "Subject") == []
    assert _rows(empty_catalog, "deriva-ml", "Dataset") == []
    workflows = _rows(empty_catalog, "deriva-ml", "Workflow")
    assert [w["URL"] for w in workflows] == [SENTINEL_WORKFLOW_URL]
    assert empty_catalog.ml.unknown_provenance_file_rid()


def test_leases_are_isolated(ground_states: GroundStates, tmp_path) -> None:
    """A write to one lease is invisible to the next lease of the same state."""
    first = ground_states.lease("demo", tmp_path / "a")
    try:
        before = len(_rows(first, "test-schema", "Subject"))
        first.ml.pathBuilder().schemas["test-schema"].tables["Subject"].insert([{"Name": "only-in-first"}])
        second = ground_states.lease("demo", tmp_path / "b")
        try:
            assert second.catalog_id != first.catalog_id
            assert len(_rows(second, "test-schema", "Subject")) == before
        finally:
            ground_states.release(second)
    finally:
        ground_states.release(first)


def test_demo_catalog_keeps_dataset_history(demo_catalog: CatalogLease) -> None:
    """A copy keeps catalog history, so dataset versions resolve to their snapshots."""
    top = demo_catalog.dataset_description.dataset
    assert top._ml_instance is demo_catalog.ml
    first_version = top.dataset_history()[0].dataset_version
    snapshot = top.strict_version_snapshot_catalog(first_version)
    assert snapshot.pathBuilder().schemas["deriva-ml"].tables["Dataset"].entities().fetch() is not None
    assert demo_catalog.dataset_description.member_rids or demo_catalog.dataset_description.members


def test_navbar_links_point_at_the_copy(demo_catalog: CatalogLease) -> None:
    """Catalog-level Chaise links are retargeted from the template's id to the copy's."""
    annotations = str(demo_catalog.ml.catalog.get("/annotation").json())
    assert f"#{demo_catalog.catalog_id}/" in annotations


def test_demo_catalog_ro_reads_do_not_write(demo_catalog_ro: CatalogLease) -> None:
    """Reading datasets and downloading a bag leave the shared catalog unchanged."""
    before = demo_catalog_ro.snaptime()
    top = demo_catalog_ro.dataset_description.dataset
    top.list_dataset_members()
    bag = top.download_dataset_bag(top.current_version, use_minid=False)
    assert bag.list_dataset_members()
    assert demo_catalog_ro.snaptime() == before
