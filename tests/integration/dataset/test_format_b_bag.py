"""Live tests for Format-B (rid-set) bag generation. The source-level contract tests are in
``tests/unit/dataset/test_format_b_bag.py``."""

from collections import Counter

import pytest

from deriva_ml.dataset.bag_builder import DatasetBagBuilder


@pytest.fixture(scope="module")
def nested_dataset(demo_catalog_ro):
    """A demo dataset with children (multi-path tables, the interesting case).

    Args:
        demo_catalog_ro: Shared read-only demo catalog.

    Returns:
        The first dataset that has nested children.
    """
    nested = next((d for d in demo_catalog_ro.ml.find_datasets() if d.list_dataset_children()), None)
    assert nested is not None, "demo catalog has no nested dataset"
    return nested


@pytest.fixture(scope="module")
def nested_bag(nested_dataset, tmp_path_factory):
    """Build the nested dataset's Format-B bag once and extract it.

    Args:
        nested_dataset: Dataset to build.
        tmp_path_factory: Pytest temp-dir factory.

    Returns:
        Tuple of the builder, the extraction directory, and the rid-set table names.
    """
    import zipfile

    out = tmp_path_factory.mktemp("format-b")
    snap = nested_dataset._version_snapshot_catalog(nested_dataset.current_version)
    builder = DatasetBagBuilder(ml_instance=snap)
    # The rid-set keys are exactly the NON-vocab reached tables.
    rid_set_tables = {key[1] for key in builder._compute_rid_sets(nested_dataset).rid_sets}
    zip_path = builder.build_bag(nested_dataset, output_dir=out)
    assert zip_path.exists()
    extract = out / "extracted"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract)
    return extract, rid_set_tables


def test_format_b_bag_one_csv_per_table_matches_estimate(nested_dataset, nested_bag):
    """A built bag has one clean CSV per table (Format B); loading it
    reproduces the estimate's per-table row counts, RID-distinct."""
    import csv as csvmod

    extract, rid_set_tables = nested_bag
    nested = nested_dataset

    # Estimate = the oracle for per-table counts. Vocab tables are exported
    # FULL (FKTraversalPolicy vocab_export=FULL), so only non-vocab tables
    # (the rid_set keys, the production code's own determination) must match
    # the reachable-subset estimate.
    est = nested.estimate_bag_size(nested.current_version)
    est_counts = {t: d["row_count"] for t, d in est["tables"].items() if d["row_count"] > 0}

    csvs = list(extract.rglob("data/**/*.csv"))
    assert csvs, "bag contains no data CSVs"

    # Format B: exactly ONE CSV per table (no per-path fragmentation). The bag
    # tree is data/<schema>/<table>.csv, so key by (schema, table) -- a table is
    # "split across multiple CSVs" only if the SAME (schema, table) recurs. Keying
    # by bare p.stem would false-positive if two schemas held a same-named table.
    by_schema_table = Counter((p.parent.name, p.stem) for p in csvs)
    multi = {key: n for key, n in by_schema_table.items() if n > 1}
    assert not multi, f"Format B violated -- tables split across multiple CSVs: {multi}"

    # Every data CSV in the bag must be RID-distinct (Format B emits sorted,
    # de-duplicated rid-set rows; a duplicate RID signals a regression in the
    # rid-set emission). This applies to vocab CSVs too. Key by (schema, table) =
    # (p.parent.name, p.stem) so two same-named tables in different schemas stay
    # distinct rather than overwriting each other.
    rows_by_csv = {}
    for p in csvs:
        with p.open(encoding="utf-8") as fh:
            rows = list(csvmod.DictReader(fh))
        rids = [r["RID"] for r in rows if "RID" in r]
        assert len(set(rids)) == len(rids), f"{p.parent.name}/{p.stem}.csv has duplicate RIDs"
        rows_by_csv[(p.parent.name, p.stem)] = rows

    # For each NON-vocab data CSV, the bag's rid-set row count must match the
    # estimate exactly (the correctness gate: a dropped rid_sets would revert to
    # per-path multi-CSV emission caught above, or a count drift here). We iterate
    # over the real (schema, table) CSV files but compare to the estimate's count,
    # which is keyed by BARE table name -- that bare-name keying is the estimate's
    # contract. The two align on the demo catalog because table names are unique
    # across schemas; if a same-named table ever appeared in two schemas the
    # ambiguity would live in the estimate's keying, not in this check.
    asserted = 0
    for (_schema, table), rows in rows_by_csv.items():
        if table not in rid_set_tables:
            continue  # vocab table: exported FULL, not by reachable-subset rid-set
        if table not in est_counts:
            continue  # not estimated (e.g. zero-row table omitted from est_counts)
        assert len(rows) == est_counts[table], f"{table}: bag={len(rows)} estimate={est_counts[table]}"
        asserted += 1

    assert asserted, "no non-vocab table count was asserted -- the count gate did nothing"


def test_format_b_bag_fetch_txt_scoped_to_reachable_assets(nested_dataset, nested_bag):
    """The bag's fetch.txt (asset byte manifest) is scoped to the dataset's
    reachable assets -- one entry per reachable asset RID, not the whole asset
    table.

    Consumer-side coverage for the asset-fetch over-fetch bug (deriva-py
    PR #275). Previously the csv processor was rid_set-scoped but the *fetch*
    processor queried the whole asset table, so fetch.txt -- and therefore the
    actual byte download -- pulled every asset in the table regardless of
    dataset membership (a ~6x over-download on eye-ai 2-277G). The estimate
    correctly counts only reachable assets; this asserts the bag's fetch
    manifest agrees with it.

    Validated as a true regression guard: against pre-#275 deriva-py this
    fails on the demo catalog (BoundingBox: fetch.txt 10 vs reachable 4); with
    the fix the fetch manifest is scoped to the 4 reachable rows.

    The existing one-CSV-per-table test only inspects ``data/**/*.csv`` -- the
    correctly-scoped half. This test inspects ``fetch.txt``, the half that was
    broken.
    """
    extract, _ = nested_bag
    nested = nested_dataset

    # Estimate is the oracle: per-asset-table reachable row counts.
    est = nested.estimate_bag_size(nested.current_version)
    asset_est = {t: d["row_count"] for t, d in est["tables"].items() if d.get("is_asset") and d["row_count"] > 0}
    assert asset_est, "demo reachable slice has no asset rows to scope"

    fetch_files = list(extract.rglob("fetch.txt"))
    assert fetch_files, "bag has no fetch.txt"

    # Bucket fetch entries by asset table. Entry filenames are templated
    # ``data/asset/{asset_rid}/{table_name}/...`` (the fetch processor's
    # output_path), so the path segment after ``asset/<rid>/`` is the table.
    per_table_fetched: dict[str, set[str]] = {}
    for fetch_txt in fetch_files:
        for line in fetch_txt.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            # fetch.txt is TSV: <url>\t<length>\t<filename>
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            filename = parts[2]
            segs = filename.split("/")
            if "asset" not in segs:
                continue
            i = segs.index("asset")
            # segs[i+1] = asset_rid, segs[i+2] = table_name
            if i + 2 >= len(segs):
                continue
            asset_rid, table_name = segs[i + 1], segs[i + 2]
            per_table_fetched.setdefault(table_name, set()).add(asset_rid)

    # For every asset table the estimate reached, the bag's fetch.txt must
    # contain exactly the reachable asset count -- not the full-table count.
    # (Pre-#275 the fetch manifest held every row in the table, so this count
    # would exceed the estimate.)
    asserted = 0
    for table, reachable in asset_est.items():
        fetched = len(per_table_fetched.get(table, set()))
        assert fetched == reachable, (
            f"{table}: fetch.txt has {fetched} asset entries but the dataset "
            f"reaches {reachable} -- fetch processor not scoped to the rid set"
        )
        asserted += 1
    assert asserted, "no asset table fetch-count was asserted"


def test_estimate_parallel_matches_sequential_live(nested_dataset):
    """The estimate under parallel edge-table fetch (reachability_concurrency>1)
    is identical to the sequential default -- exactness gate against real
    concurrent fetches on a live catalog."""
    nested = nested_dataset
    v = nested.current_version

    seq = nested.estimate_bag_size(v, reachability_concurrency=1)
    par = nested.estimate_bag_size(v, reachability_concurrency=8)

    # Order-insensitive fields must match exactly.
    assert seq["tables"] == par["tables"]
    assert seq["total_asset_bytes"] == par["total_asset_bytes"]
    assert seq["total_rows"] == par["total_rows"]
