"""Unit tests for the row-per-record feature staging in ``ManifestStore``.

Stages individual FeatureRecord instances as JSON rows for later batch flush
to ermrest. Replaces the older file-based FEATURES_TABLE / .jsonl path. SQLite
only, no catalog; the live staging/commit tests are in
``tests/integration/execution/test_staged_features.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import create_engine

from deriva_ml.local_db.manifest_store import ManifestStore
from tests.helpers.rids import rid

EXE_RID = rid(1)


def test_ensure_schema_is_idempotent(tmp_path: Path) -> None:
    """ManifestStore.ensure_schema() can be called twice without raising."""
    engine = create_engine(f"sqlite:///{tmp_path / 'manifest.sqlite'}")
    store = ManifestStore(engine)
    store.ensure_schema()
    store.ensure_schema()  # second call must not raise


def test_stage_feature_record_inserts_row(tmp_path: Path) -> None:
    """stage_feature_record writes a pending row readable by list_feature_records."""
    engine = create_engine(f"sqlite:///{tmp_path / 'manifest.sqlite'}")
    store = ManifestStore(engine)
    store.ensure_schema()
    store.stage_feature_record(
        execution_rid=EXE_RID,
        feature_table="domain.Image_Glaucoma",
        feature_name="Glaucoma",
        target_table="Image",
        record_json=json.dumps({"Image": rid(13), "Glaucoma": "Normal"}),
    )
    rows = store.list_feature_records(EXE_RID)
    assert len(rows) == 1
    row = rows[0]
    assert row.feature_table == "domain.Image_Glaucoma"
    assert row.feature_name == "Glaucoma"
    assert row.status == "pending"
    assert row.error is None
    assert row.uploaded_at is None
    assert json.loads(row.record_json) == {"Image": rid(13), "Glaucoma": "Normal"}


def test_mark_feature_record_uploaded(tmp_path: Path) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'manifest.sqlite'}")
    store = ManifestStore(engine)
    store.ensure_schema()
    store.stage_feature_record(
        execution_rid=EXE_RID,
        feature_table="domain.Image_Glaucoma",
        feature_name="Glaucoma",
        target_table="Image",
        record_json=json.dumps({"Image": rid(13)}),
    )
    stage_id = store.list_feature_records(EXE_RID)[0].stage_id
    store.mark_feature_record_uploaded(stage_id)
    row = store.list_feature_records(EXE_RID)[0]
    assert row.status == "uploaded"
    assert row.uploaded_at is not None


def test_mark_feature_record_failed_records_error(tmp_path: Path) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'manifest.sqlite'}")
    store = ManifestStore(engine)
    store.ensure_schema()
    store.stage_feature_record(
        execution_rid=EXE_RID,
        feature_table="domain.Image_Glaucoma",
        feature_name="Glaucoma",
        target_table="Image",
        record_json=json.dumps({"Image": rid(13)}),
    )
    stage_id = store.list_feature_records(EXE_RID)[0].stage_id
    store.mark_feature_record_failed(stage_id, error="ermrest rejected")
    row = store.list_feature_records(EXE_RID)[0]
    assert row.status == "failed"
    assert row.error == "ermrest rejected"


def test_stage_feature_records_bulk_inserts_all(tmp_path: Path) -> None:
    """stage_feature_records inserts every row in one transaction.

    Regression test for the perf fix that replaced a per-record
    engine.begin() loop in Execution.add_features with a single
    batched transaction. Behavior must match per-row staging: every
    input becomes a pending row, stage_ids are returned in input
    order, and the rows read back exactly as inserted.
    """
    engine = create_engine(f"sqlite:///{tmp_path / 'manifest.sqlite'}")
    store = ManifestStore(engine)
    store.ensure_schema()

    payloads = [
        {"Image": rid(10), "Glaucoma": "Normal"},
        {"Image": rid(11), "Glaucoma": "Severe"},
        {"Image": rid(12), "Glaucoma": "Normal"},
    ]
    stage_ids = store.stage_feature_records(
        execution_rid=EXE_RID,
        feature_table="domain.Image_Glaucoma",
        feature_name="Glaucoma",
        target_table="Image",
        records_json=[json.dumps(p) for p in payloads],
    )
    assert len(stage_ids) == 3
    rows = sorted(store.list_feature_records(EXE_RID), key=lambda r: r.stage_id)
    assert [r.stage_id for r in rows] == sorted(stage_ids)
    assert [json.loads(r.record_json) for r in rows] == payloads
    for r in rows:
        assert r.status == "pending"
        assert r.error is None
        assert r.uploaded_at is None


def test_stage_feature_records_bulk_empty_is_noop(tmp_path: Path) -> None:
    """Empty list is a no-op — must not raise, must not insert any rows."""
    engine = create_engine(f"sqlite:///{tmp_path / 'manifest.sqlite'}")
    store = ManifestStore(engine)
    store.ensure_schema()
    assert (
        store.stage_feature_records(
            execution_rid=EXE_RID,
            feature_table="domain.Image_Glaucoma",
            feature_name="Glaucoma",
            target_table="Image",
            records_json=[],
        )
        == []
    )
    assert store.list_feature_records(EXE_RID) == []


def test_mark_feature_records_uploaded_bulk(tmp_path: Path) -> None:
    """Bulk mark-uploaded flips every supplied stage_id in one transaction.

    Regression test for the perf fix that replaced a per-row
    engine.begin() loop with a single batched UPDATE. After a
    successful bulk insert into the catalog, every staged-row's status
    must flip to 'uploaded' and uploaded_at must be set.
    """
    engine = create_engine(f"sqlite:///{tmp_path / 'manifest.sqlite'}")
    store = ManifestStore(engine)
    store.ensure_schema()
    stage_ids = store.stage_feature_records(
        execution_rid=EXE_RID,
        feature_table="domain.Image_Glaucoma",
        feature_name="Glaucoma",
        target_table="Image",
        records_json=[json.dumps({"Image": rid(20 + i), "Glaucoma": "Normal"}) for i in range(3)],
    )

    store.mark_feature_records_uploaded(stage_ids)

    for r in store.list_feature_records(EXE_RID):
        assert r.status == "uploaded"
        assert r.uploaded_at is not None
        assert r.error is None


def test_mark_feature_records_uploaded_bulk_empty_is_noop(tmp_path: Path) -> None:
    """Empty list is a no-op."""
    engine = create_engine(f"sqlite:///{tmp_path / 'manifest.sqlite'}")
    store = ManifestStore(engine)
    store.ensure_schema()
    store.mark_feature_records_uploaded([])  # must not raise


def test_mark_feature_records_failed_bulk(tmp_path: Path) -> None:
    """Bulk mark-failed records per-row error messages in one transaction.

    Each row gets its own error string (a flush can fail rows
    individually), but every UPDATE fires inside one engine.begin().
    """
    engine = create_engine(f"sqlite:///{tmp_path / 'manifest.sqlite'}")
    store = ManifestStore(engine)
    store.ensure_schema()
    stage_ids = store.stage_feature_records(
        execution_rid=EXE_RID,
        feature_table="domain.Image_Glaucoma",
        feature_name="Glaucoma",
        target_table="Image",
        records_json=[json.dumps({"Image": rid(20 + i)}) for i in range(2)],
    )

    items = [(stage_ids[0], "validation error"), (stage_ids[1], "duplicate key")]
    store.mark_feature_records_failed(items)

    rows = sorted(store.list_feature_records(EXE_RID), key=lambda r: r.stage_id)
    assert rows[0].status == "failed"
    assert rows[0].error == "validation error"
    assert rows[1].status == "failed"
    assert rows[1].error == "duplicate key"


def test_list_pending_feature_records_filters_by_status(tmp_path: Path) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'manifest.sqlite'}")
    store = ManifestStore(engine)
    store.ensure_schema()
    # Stage three: one pending, one uploaded, one failed
    for i in range(3):
        store.stage_feature_record(
            execution_rid=EXE_RID,
            feature_table="domain.Image_Glaucoma",
            feature_name="Glaucoma",
            target_table="Image",
            record_json=json.dumps({"Image": rid(20 + i)}),
        )
    ids = [r.stage_id for r in store.list_feature_records(EXE_RID)]
    store.mark_feature_record_uploaded(ids[0])
    store.mark_feature_record_failed(ids[1], error="x")
    pending = store.list_pending_feature_records(EXE_RID)
    assert len(pending) == 1
    assert pending[0].stage_id == ids[2]


def test_mark_feature_record_uploaded_unknown_stage_id_raises(tmp_path: Path) -> None:
    """mark_feature_record_uploaded raises KeyError for a nonexistent stage_id."""
    engine = create_engine(f"sqlite:///{tmp_path / 'manifest.sqlite'}")
    store = ManifestStore(engine)
    store.ensure_schema()
    with pytest.raises(KeyError):
        store.mark_feature_record_uploaded(99999)


def test_mark_feature_record_failed_unknown_stage_id_raises(tmp_path: Path) -> None:
    """mark_feature_record_failed raises KeyError for a nonexistent stage_id."""
    engine = create_engine(f"sqlite:///{tmp_path / 'manifest.sqlite'}")
    store = ManifestStore(engine)
    store.ensure_schema()
    with pytest.raises(KeyError):
        store.mark_feature_record_failed(99999, error="some error")
