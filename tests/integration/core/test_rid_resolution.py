"""Tests for RID resolution functionality."""

import pytest

from deriva_ml.core.mixins.rid_resolution import BatchRidResult


class TestRidResolution:
    """Tests for resolve_rid and resolve_rids methods."""

    def test_resolve_rids_batch(self, demo_catalog_ro):
        """Test batch RID resolution returns correct table information."""
        ml_instance = demo_catalog_ro.ml
        members = demo_catalog_ro.dataset_description.dataset.list_dataset_members(recurse=True)

        # Collect some RIDs to resolve
        rids_to_resolve = []
        expected_tables = {}
        for table_name, records in members.items():
            for record in records[:2]:  # Take up to 2 from each table
                rid = record["RID"]
                rids_to_resolve.append(rid)
                expected_tables[rid] = table_name

        assert rids_to_resolve, "the demo datasets must have members"

        # Batch resolve all RIDs
        results = ml_instance.resolve_rids(rids_to_resolve)

        # Verify all RIDs were resolved
        assert len(results) == len(rids_to_resolve)

        # Verify table assignments are correct
        for rid, result in results.items():
            assert isinstance(result, BatchRidResult)
            assert result.rid == rid
            assert result.table_name == expected_tables[rid]
            assert result.table is not None
            assert result.schema_name is not None

    def test_resolve_rids_empty_and_invalid(self, empty_ml):
        """Empty input returns an empty dict; an invalid RID raises a typed exception.

        ``resolve_rids`` raises ``DerivaMLRidsNotFound`` (a
        ``DerivaMLNotFoundError`` subclass) carrying the unresolved set as
        ``e.missing_rids``, so callers need not string-parse the message.
        """
        from deriva_ml.core.exceptions import DerivaMLRidsNotFound

        assert empty_ml.resolve_rids([]) == {}
        with pytest.raises(DerivaMLRidsNotFound) as exc_info:
            empty_ml.resolve_rids(["INVALID-RID-123"])
        assert exc_info.value.missing_rids == {"INVALID-RID-123"}

    def test_resolve_rids_with_candidate_tables(self, demo_catalog_ro):
        """Test batch resolution with specific candidate tables."""
        ml_instance = demo_catalog_ro.ml
        element_types = list(ml_instance.list_dataset_element_types())
        assert element_types, "the demo catalog configures dataset element types"

        members = demo_catalog_ro.dataset_description.dataset.list_dataset_members(recurse=True)
        rids_to_resolve = []
        for table in element_types:
            if members.get(table.name):
                rids_to_resolve.append(members[table.name][0]["RID"])
                break
        assert rids_to_resolve, "no demo member lies in a dataset element table"

        results = ml_instance.resolve_rids(rids_to_resolve, candidate_tables=element_types)
        assert len(results) == len(rids_to_resolve)

    def test_resolve_rid_single(self, demo_catalog_ro):
        """Test single RID resolution still works."""
        dataset_rid = demo_catalog_ro.dataset_description.dataset.dataset_rid

        result = demo_catalog_ro.ml.resolve_rid(dataset_rid)
        assert result.rid == dataset_rid
        assert result.table.name == "Dataset"

    def test_resolve_rids_default_candidates_probes_not_scans(self, empty_ml):
        """With candidate_tables=None, resolve_rids discovers each RID's table
        via the server (resolve_rid / /entity_rid) instead of scanning every
        table in the catalog.

        Pre-optimization, the default path looped over ALL tables in the domain
        and ML schemas, firing a RID=any() query at each until the RIDs were
        found — wasting a query per table that holds none of them. The probe
        approach asks the server which table a sample RID lives in, then
        bulk-matches the rest there, and repeats; so resolving RIDs that all
        live in ONE table costs ~1 probe + the chunk queries, regardless of how
        many tables the catalog has.

        We count server round-trips (catalog.get) and require the resolve to
        cost far fewer than the number of candidate tables it would otherwise
        scan. RIDs come from freshly-inserted catalog rows, never literals.
        """
        ml_instance = empty_ml

        # How many tables the legacy scan would have walked.
        n_tables = sum(
            len(ml_instance.model.model.schemas[s].tables)
            for s in [*ml_instance.model.domain_schemas, ml_instance.model.ml_schema]
            if s in ml_instance.model.model.schemas
        )
        assert n_tables >= 5, "need a catalog with several tables to show scan avoidance"

        pb = ml_instance.pathBuilder()
        file_path = pb.schemas[ml_instance.ml_schema].tables["File"]
        rows = [
            {"URL": f"tag://probe,2026-06-24:file:///p/f{i}.txt", "MD5": f"{i:032x}", "Length": 1}
            for i in range(50)
        ]
        rids = [r["RID"] for r in file_path.insert(rows)]

        # Count server round-trips during the resolve.
        get_calls = {"n": 0}
        real_get = ml_instance.catalog.get

        def counting_get(*args, **kwargs):
            get_calls["n"] += 1
            return real_get(*args, **kwargs)

        ml_instance.catalog.get = counting_get
        try:
            results = ml_instance.resolve_rids(rids)  # candidate_tables=None → probe path
        finally:
            ml_instance.catalog.get = real_get

        assert len(results) == len(rids)
        assert all(r.table_name == "File" for r in results.values())
        # All 50 RIDs are in ONE table (File), which sorts late in the scan
        # order. The legacy scan fired a zero-row RID=any() query at every
        # earlier table first (~22 requests on a stock catalog). The probe
        # path costs ~1 server resolve + 1 chunk query = a small constant,
        # independent of catalog size. Require that small constant — a bound
        # the table-scan cannot meet.
        assert get_calls["n"] <= 4, (
            f"resolve_rids made {get_calls['n']} requests for 50 RIDs in a single table; "
            f"the probe path should need ~2 (one /entity_rid resolve + one chunk query), "
            f"not a per-table scan of up to {n_tables} tables."
        )

    def test_resolve_rids_probe_path_mixes_valid_and_invalid(self, empty_ml):
        """The probe (candidate_tables=None) path resolves valid RIDs and routes
        an invalid one into the not-found set rather than aborting.

        The probe loop samples a RID and resolves its table via the server. If
        that sample happens to be the invalid RID, the server lookup fails — the
        code must drop it into ``missing_rids`` and keep going so the valid RIDs
        still resolve. This guards the regression introduced by the probe
        rewrite (an unhandled invalid probe could either crash or, worse,
        silently return without raising).
        """
        from deriva_ml.core.exceptions import DerivaMLRidsNotFound

        ml_instance = empty_ml
        pb = ml_instance.pathBuilder()
        file_path = pb.schemas[ml_instance.ml_schema].tables["File"]
        rows = [
            {"URL": f"tag://mix,2026-06-24:file:///m/f{i}.txt", "MD5": f"{i:032x}", "Length": 1}
            for i in range(3)
        ]
        valid_rids = [r["RID"] for r in file_path.insert(rows)]

        with pytest.raises(DerivaMLRidsNotFound) as exc_info:
            ml_instance.resolve_rids(valid_rids + ["INVALID-RID-999"])
        # Only the invalid RID is reported missing; the valid ones resolved.
        assert exc_info.value.missing_rids == {"INVALID-RID-999"}

    def test_resolve_rids_large_batch_chunks_under_url_limit(self, empty_ml):
        """resolve_rids resolves a large RID set by chunking its queries.

        A single ``RID = Any(*rids)`` filter goes into the GET URL path, so
        for enough RIDs the request line exceeds the server's URL limit (the
        front Apache rejects it before ERMrest sees it). Pre-fix, resolve_rids
        issued ONE such query and a ``bare except: continue`` swallowed the
        failure — every RID was reported as DerivaMLRidsNotFound even though
        the rows exist. The fix chunks the query into URL-safe batches.

        We insert well over the short-RID URL boundary (~994 three-char RIDs
        ~= 4 KB on the localhost test server) so the pre-fix single-query path
        is guaranteed to overflow, then resolve them all and require every one
        to come back. The count is also > the chunk cap, so the fixed path is
        forced to issue more than one query. RIDs come from the freshly-inserted
        catalog rows, never literals.
        """
        from deriva_ml.core.mixins.rid_resolution import _MAX_RIDS_PER_QUERY

        ml_instance = empty_ml
        pb = ml_instance.pathBuilder()
        file_path = pb.schemas[ml_instance.ml_schema].tables["File"]

        # Past BOTH the ~994 short-RID single-query overflow boundary (so the
        # pre-fix path fails) AND the chunk cap (so the fix must split).
        n = max(1100, _MAX_RIDS_PER_QUERY * 2 + 1)
        rows = [
            {"URL": f"tag://chunktest,2026-06-24:file:///c/f{i}.txt", "MD5": f"{i:032x}", "Length": 1}
            for i in range(n)
        ]
        inserted = list(file_path.insert(rows))
        rids = [r["RID"] for r in inserted]
        assert len(rids) == n

        # All RIDs are real File rows — every one must resolve to the File
        # table. On the pre-fix single-query path this raises
        # DerivaMLRidsNotFound (the oversized URL fails and is swallowed).
        candidate = [ml_instance.model.name_to_table("File")]
        results = ml_instance.resolve_rids(rids, candidate_tables=candidate)
        assert len(results) == n
        assert all(r.table_name == "File" for r in results.values())
