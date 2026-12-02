"""Tests for ``Dataset.estimate_bag_size`` exactness and CSV-byte estimation.

The estimate engine reconstructs FK reachability **client-side** (see
``src/deriva_ml/dataset/_reachability.py``) and computes exact per-table RID
unions in memory, replacing the old deep server-side FK-join query path.

``test_reachability_matches_server_union`` is a LIVE exactness guard that
runs the fast client-side estimate against a real catalog and, as an
independent oracle, recomputes each reached table's row count the slow way
(fetch RID lists from every FK path, union them server-side-shaped) and
asserts they agree table by table. This is the regression that makes
"exact" enforceable end-to-end. The pure-Python ``_estimate_csv_bytes`` test
is in ``tests/unit/dataset/test_estimate_bag_size.py``.
"""

from __future__ import annotations

from deriva_ml.dataset.bag_builder import DatasetBagBuilder


def test_reachability_matches_server_union(demo_catalog_ro):
    """The client-side reachability engine's per-table counts must equal the
    server-side RID-union for every reached table (exactness guard).

    This is the regression that makes 'exact' enforceable: it runs the fast
    client-side estimate AND, as an independent oracle, recomputes each
    reached table's row count the slow way (fetch RID lists from every FK
    path, union them server-side-shaped) and asserts they agree table by table.
    """
    ml = demo_catalog_ro.ml

    # Pick a nested dataset (has multi-path tables, the interesting case).
    nested = next((d for d in ml.find_datasets() if d.list_dataset_children()), None)
    assert nested is not None, "demo catalog has no nested dataset to exercise multi-path union"

    version = nested.current_version

    # Client-side engine result. The version goes in as a string, which
    # estimate_bag_size parses (no other test passes the string form).
    est = nested.estimate_bag_size(str(version))
    client_counts = {t: d["row_count"] for t, d in est["tables"].items()}

    # Server-union reference via aggregate_queries (the oracle): for each
    # reached table, fetch RID lists from every FK path and union them.
    snap = nested._version_snapshot_catalog(version)
    builder = DatasetBagBuilder(ml_instance=snap)
    tq = builder.aggregate_queries(nested)
    assert tq, "aggregate_queries reached no tables"
    for tname, entries in tq.items():
        union: set[str] = set()
        for dp, pb_tbl, _is_asset in entries:
            for row in dp.attributes(pb_tbl.RID).fetch():
                union.add(row["RID"])
        assert client_counts.get(tname, 0) == len(union), (
            f"{tname}: client={client_counts.get(tname)} server={len(union)}"
        )
