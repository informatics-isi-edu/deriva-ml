"""Live-catalog tests for the ERMrest PagedClient adapter.

All tests read the demo catalog's ``Dataset`` table (one shared ``demo_catalog_ro``
copy) and compare against the datasets the demo ground state created, so a
fetcher that returns nothing, too much or too little fails.
"""

from __future__ import annotations

import pytest
from sqlalchemy import Column, MetaData, String, Table, select

from deriva_ml.local_db.paged_fetcher import PagedFetcher
from deriva_ml.local_db.paged_fetcher_ermrest import ErmrestPagedClient
from deriva_ml.local_db.workspace import Workspace
from tests.helpers.datasets import list_datasets


def _make_dataset_table(engine) -> Table:
    md = MetaData()
    t = Table(
        "Dataset_cache",
        md,
        Column("RID", String, primary_key=True),
        Column("Description", String),
    )
    md.create_all(engine)
    return t


class TestErmrestPagedClientLive:
    @pytest.fixture
    def expected_rids(self, demo_catalog_ro) -> set[str]:
        """RIDs of every dataset the demo ground state created (top, nested and children)."""
        return {d.dataset.dataset_rid for d in list_datasets(demo_catalog_ro.dataset_description)}

    @pytest.fixture
    def workspace(self, demo_catalog_ro, tmp_path):
        """A scratch SQLite workspace in the test's own directory."""
        ml = demo_catalog_ro.ml
        ws = Workspace(working_dir=tmp_path, hostname=ml.host_name, catalog_id=ml.catalog_id)
        yield ws
        ws.close()

    def test_count_matches_demo_datasets(self, demo_catalog_ro, expected_rids) -> None:
        ml = demo_catalog_ro.ml
        client = ErmrestPagedClient(catalog=ml.catalog)

        total = client.count(f"{ml.ml_schema}:Dataset")

        assert len(expected_rids) > 1
        assert total == len(expected_rids)

    def test_fetch_predicate_writes_rows(self, demo_catalog_ro, workspace, expected_rids) -> None:
        ml = demo_catalog_ro.ml
        target = _make_dataset_table(workspace.engine)
        f = PagedFetcher(client=ErmrestPagedClient(catalog=ml.catalog), engine=workspace.engine)

        # A page smaller than the table forces several pages.
        n = f.fetch_predicate(
            table=f"{ml.ml_schema}:Dataset",
            predicate=None,
            target_table=target,
            sort=("RID",),
            page_size=2,
        )

        with workspace.engine.connect() as conn:
            got = conn.execute(select(target)).fetchall()
        assert n == len(expected_rids)
        assert len(got) == n
        assert {r.RID for r in got} == expected_rids

    def test_fetch_by_rids_roundtrip(self, demo_catalog_ro, workspace, expected_rids) -> None:
        ml = demo_catalog_ro.ml
        target = _make_dataset_table(workspace.engine)
        client = ErmrestPagedClient(catalog=ml.catalog)
        f = PagedFetcher(client=client, engine=workspace.engine)

        f.fetch_predicate(
            table=f"{ml.ml_schema}:Dataset",
            predicate=None,
            target_table=target,
            sort=("RID",),
            page_size=5,
        )
        with workspace.engine.connect() as conn:
            rids = [r[0] for r in conn.execute(select(target.c.RID))]
        assert set(rids) == expected_rids

        # Clear and re-fetch three of them by RID
        with workspace.engine.begin() as conn:
            conn.execute(target.delete())
        wanted = rids[:3]

        n = PagedFetcher(client=client, engine=workspace.engine).fetch_by_rids(
            table=f"{ml.ml_schema}:Dataset",
            rids=wanted,
            target_table=target,
            rid_column="RID",
        )

        assert n == 3
        with workspace.engine.connect() as conn:
            refetched = {r[0] for r in conn.execute(select(target.c.RID))}
        assert refetched == set(wanted)
