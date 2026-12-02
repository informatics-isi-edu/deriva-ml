"""Unit tests for the client-side FK-reachability engine (no live catalog)."""

from types import SimpleNamespace

from deriva_ml.dataset._reachability import (
    _fk_join_columns,
    _needed_columns,
    _reached_rids_for_path,
    compute_reachability,
    sample_rows_from_fetched,
)


def _col(name):
    return SimpleNamespace(name=name)


def _make_model():
    """Minimal model: Child.parent_fk -> Parent.RID (FK lives on Child)."""
    parent = SimpleNamespace(foreign_keys=[], referenced_by=[])
    fk = SimpleNamespace(
        foreign_key_columns=[_col("parent_fk")],
        referenced_columns=[_col("RID")],
    )
    child = SimpleNamespace(foreign_keys=[fk], referenced_by=[])
    fk.pk_table = parent
    parent.referenced_by = [fk]
    schemas = {"S": SimpleNamespace(tables={"Parent": parent, "Child": child})}
    return SimpleNamespace(schemas=schemas)


def test_fk_join_columns_fk_on_child():
    model = _make_model()
    # Following Parent -> Child: the FK lives on Child (cur).
    constraints = _fk_join_columns(("S", "Parent"), ("S", "Child"), model)
    assert constraints == [{"fk_on": "cur", "pairs": [("RID", "parent_fk")]}]


def test_fk_join_columns_fk_on_parent():
    model = _make_model()
    # Following Child -> Parent: the FK lives on Child (prev).
    constraints = _fk_join_columns(("S", "Child"), ("S", "Parent"), model)
    assert constraints == [{"fk_on": "prev", "pairs": [("parent_fk", "RID")]}]


def test_fk_join_columns_no_edge_returns_empty():
    model = _make_model()
    # Parent has no FK to itself.
    assert _fk_join_columns(("S", "Parent"), ("S", "Parent"), model) == []


def _make_vocab_model():
    """Asset_Role(Name) <- Child.role_fk -> Asset_Role.Name (vocab FK to Name)."""
    role = SimpleNamespace(foreign_keys=[], column_definitions=SimpleNamespace(elements={}))
    vocab_fk = SimpleNamespace(
        foreign_key_columns=[_col("role_fk")],
        referenced_columns=[_col("Name")],  # references Name, NOT RID
    )
    child = SimpleNamespace(
        foreign_keys=[vocab_fk],
        referenced_by=[],
        column_definitions=SimpleNamespace(elements={}),
    )
    vocab_fk.pk_table = role
    role.referenced_by = [vocab_fk]
    role.foreign_keys = []
    child.is_asset = lambda: False
    role.is_asset = lambda: False
    schemas = {"S": SimpleNamespace(tables={"Asset_Role": role, "Child": child})}
    return SimpleNamespace(schemas=schemas)


def test_needed_columns_includes_inbound_referenced_name():
    model = _make_vocab_model()
    # Asset_Role is the FK TARGET of an inbound vocab FK on Name. The engine
    # must project Name or the in-memory join silently drops rows.
    cols = _needed_columns(("S", "Asset_Role"), model)
    assert "Name" in cols
    assert "RID" in cols


def test_needed_columns_includes_outbound_fk_and_length():
    """Asset table with an outbound FK and a Length column."""
    length_col = SimpleNamespace(name="Length")
    fk = SimpleNamespace(foreign_key_columns=[_col("parent_fk")], referenced_columns=[_col("RID")])
    asset = SimpleNamespace(
        foreign_keys=[fk],
        referenced_by=[],
        column_definitions=SimpleNamespace(elements={"Length": length_col}),
    )
    asset.is_asset = lambda: True
    model = SimpleNamespace(schemas={"S": SimpleNamespace(tables={"A": asset})})
    cols = _needed_columns(("S", "A"), model)
    assert cols == {"RID", "parent_fk", "Length"}


def test_reached_rids_single_hop_fk_on_cur():
    """Anchor Parent={p1}; Child rows c1,c2 point to p1, c3 to p2.
    Following Parent -> Child should reach {c1, c2}."""
    model = _make_model()  # Child.parent_fk -> Parent.RID
    fetched = {
        ("S", "Parent"): [{"RID": "p1"}, {"RID": "p2"}],
        ("S", "Child"): [
            {"RID": "c1", "parent_fk": "p1"},
            {"RID": "c2", "parent_fk": "p1"},
            {"RID": "c3", "parent_fk": "p2"},
        ],
    }
    fk_path = (("S", "Parent"), ("S", "Child"))
    result = _reached_rids_for_path(fk_path, anchor_rids={"p1"}, fetched_rows=fetched, model=model)
    assert result == {"c1", "c2"}


def test_reached_rids_anchor_table_only():
    """A length-1 path (the anchor table itself) returns anchor RIDs that exist."""
    model = _make_model()
    fetched = {("S", "Parent"): [{"RID": "p1"}, {"RID": "p2"}, {"RID": "p3"}]}
    result = _reached_rids_for_path(
        (("S", "Parent"),), anchor_rids={"p1", "p2", "p99"}, fetched_rows=fetched, model=model
    )
    assert result == {"p1", "p2"}  # p99 not in the table


def test_reached_rids_no_fk_returns_none():
    """A path with no FK between adjacent segments is unfollowable -> None."""
    model = _make_model()
    fetched = {("S", "Parent"): [{"RID": "p1"}], ("S", "Parent2"): []}
    # Parent -> Parent (no self-FK in the synthetic model)
    result = _reached_rids_for_path(
        (("S", "Parent"), ("S", "Parent")), anchor_rids={"p1"}, fetched_rows=fetched, model=model
    )
    assert result is None


def _make_composite_model(fk_on):
    """Composite 2-col FK between Order and Region.

    fk_on="prev": FK held on Order (the prev/child in an Order->Region hop),
        Order.(o_region, o_code) -> Region.(r_region, r_code).
    fk_on="cur": FK held on Order (the cur/child in a Region->Order hop) — same
        physical FK, walked the other direction.
    Non-RID referenced columns so the GENERAL (not fast) branch is exercised.
    """
    region = SimpleNamespace(foreign_keys=[], referenced_by=[])
    fk = SimpleNamespace(
        foreign_key_columns=[_col("o_region"), _col("o_code")],
        referenced_columns=[_col("r_region"), _col("r_code")],
    )
    order = SimpleNamespace(foreign_keys=[fk], referenced_by=[])
    fk.pk_table = region
    region.referenced_by = [fk]
    schemas = {"S": SimpleNamespace(tables={"Region": region, "Order": order})}
    return SimpleNamespace(schemas=schemas)


def test_reached_rids_composite_fk_on_prev_no_overcount():
    """Composite FK held on prev (Order). Following Order -> Region must match
    the FULL (region, code) tuple, not just the first column — else a Region
    sharing only the first column is wrongly included."""
    model = _make_composite_model(fk_on="prev")
    fetched = {
        ("S", "Order"): [{"RID": "o1", "o_region": "US", "o_code": "A"}],
        ("S", "Region"): [
            {"RID": "r1", "r_region": "US", "r_code": "A"},  # full match
            {"RID": "r2", "r_region": "US", "r_code": "B"},  # shares region only
        ],
    }
    # Order -> Region: FK lives on Order (prev), references Region non-RID cols.
    result = _reached_rids_for_path(
        (("S", "Order"), ("S", "Region")),
        anchor_rids={"o1"},
        fetched_rows=fetched,
        model=model,
    )
    assert result == {"r1"}  # NOT {"r1", "r2"}


def test_reached_rids_composite_fk_on_cur_no_overcount():
    """Composite FK held on cur (Order). Following Region -> Order must match
    the full tuple, not just the first column."""
    model = _make_composite_model(fk_on="cur")
    fetched = {
        ("S", "Region"): [{"RID": "r1", "r_region": "US", "r_code": "A"}],
        ("S", "Order"): [
            {"RID": "o1", "o_region": "US", "o_code": "A"},  # full match
            {"RID": "o2", "o_region": "US", "o_code": "B"},  # shares region only
        ],
    }
    # Region -> Order: FK lives on Order (cur), references Region non-RID cols.
    result = _reached_rids_for_path(
        (("S", "Region"), ("S", "Order")),
        anchor_rids={"r1"},
        fetched_rows=fetched,
        model=model,
    )
    assert result == {"o1"}  # NOT {"o1", "o2"}


def test_compute_reachability_unions_paths_and_sums_assets():
    """Two FK paths reach Child; union the RID sets. Child is an asset table;
    sum Length over reached RIDs only."""
    # Model: Parent <- Child (parent_fk), and an Alt parent <- Child (alt_fk).
    parent = SimpleNamespace(foreign_keys=[], column_definitions=SimpleNamespace(elements={}))
    alt = SimpleNamespace(foreign_keys=[], column_definitions=SimpleNamespace(elements={}))
    fk1 = SimpleNamespace(foreign_key_columns=[_col("parent_fk")], referenced_columns=[_col("RID")])
    fk2 = SimpleNamespace(foreign_key_columns=[_col("alt_fk")], referenced_columns=[_col("RID")])
    length_col = SimpleNamespace(name="Length")
    child = SimpleNamespace(
        foreign_keys=[fk1, fk2],
        referenced_by=[],
        column_definitions=SimpleNamespace(elements={"Length": length_col}),
    )
    fk1.pk_table = parent
    fk2.pk_table = alt
    parent.referenced_by = [fk1]
    alt.referenced_by = [fk2]
    parent.is_asset = lambda: False
    alt.is_asset = lambda: False
    child.is_asset = lambda: True
    model = SimpleNamespace(schemas={"S": SimpleNamespace(tables={"Parent": parent, "Alt": alt, "Child": child})})

    rows = {
        ("S", "Parent"): [{"RID": "p1"}],
        ("S", "Alt"): [{"RID": "a1"}],
        ("S", "Child"): [
            {"RID": "c1", "parent_fk": "p1", "alt_fk": None, "Length": 100},
            {"RID": "c2", "parent_fk": None, "alt_fk": "a1", "Length": 200},
            {"RID": "c3", "parent_fk": None, "alt_fk": None, "Length": 999},  # unreachable
        ],
    }

    def fake_fetch(schema, table, columns):
        return rows[(schema, table)]

    reached = {
        ("S", "Child"): [
            (("S", "Parent"), ("S", "Child")),
            (("S", "Alt"), ("S", "Child")),
        ],
    }
    rids_by_table, asset_lengths_by_table, _fetched = compute_reachability(
        reached=reached, anchor_rids=["p1", "a1"], model=model, fetch=fake_fetch
    )
    # c1 reached via Parent, c2 via Alt; c3 via neither. Union = {c1, c2}.
    assert rids_by_table["Child"] == {"c1", "c2"}
    # Asset bytes only over reached RIDs: 100 + 200 = 300 (c3's 999 excluded).
    assert asset_lengths_by_table["Child"] == {"c1": 100, "c2": 200}


def test_compute_reachability_empty_reached_returns_empty():
    """A dataset that reaches nothing yields three empty dicts (degenerate
    public contract)."""
    model = SimpleNamespace(schemas={})

    def fake_fetch(schema, table, columns):  # pragma: no cover - never called
        raise AssertionError("fetch should not be called for empty reached")

    rids_by_table, asset_lengths_by_table, fetched_rows = compute_reachability(
        reached={}, anchor_rids=[], model=model, fetch=fake_fetch
    )
    assert rids_by_table == {}
    assert asset_lengths_by_table == {}
    assert fetched_rows == {}


def test_sample_rows_from_fetched_caps_at_100():
    fetched = {("S", "T"): [{"RID": f"r{i}", "x": i} for i in range(250)]}
    reached = {("S", "T"): [(("S", "T"),)]}
    samples = sample_rows_from_fetched(reached=reached, fetched_rows=fetched, limit=100)
    assert len(samples["T"]) == 100
    assert samples["T"][0] == {"RID": "r0", "x": 0}


def test_sample_rows_from_fetched_empty_table_absent():
    fetched = {("S", "T"): []}
    reached = {("S", "T"): [(("S", "T"),)]}
    samples = sample_rows_from_fetched(reached=reached, fetched_rows=fetched, limit=100)
    assert "T" not in samples


def _make_multi_table_model(table_names):
    """Model with N independent non-asset tables, each anchor-reachable via a
    length-1 path. No FKs needed -- the concurrency tests only exercise the
    fetch phase, not the join."""
    tables = {}
    for name in table_names:
        tables[name] = SimpleNamespace(
            foreign_keys=[],
            referenced_by=[],
            column_definitions=SimpleNamespace(elements={}),
            is_asset=lambda: False,
        )
    return SimpleNamespace(schemas={"S": SimpleNamespace(tables=tables)})


def _multi_reached(table_names):
    """One length-1 path per table (the table reachable as its own anchor)."""
    return {("S", t): [(("S", t),)] for t in table_names}


def test_parallel_fetch_matches_sequential_exactly():
    """compute_reachability with max_workers>1 produces byte-identical output
    to the sequential default -- the fetch phase is order-insensitive."""
    names = [f"T{i}" for i in range(6)]
    model = _make_multi_table_model(names)
    reached = _multi_reached(names)
    # Anchor RIDs = the first row RID of every table, so each contributes.
    anchors = [f"{t}-0" for t in names]

    def fetch(schema, table, columns):
        return [{"RID": f"{table}-{i}"} for i in range(3)]

    seq = compute_reachability(reached=reached, anchor_rids=anchors, model=model, fetch=fetch, max_workers=1)
    par = compute_reachability(reached=reached, anchor_rids=anchors, model=model, fetch=fetch, max_workers=8)
    assert seq[0] == par[0]  # rids_by_table
    assert seq[1] == par[1]  # asset_lengths_by_table
    assert seq[2] == par[2]  # fetched_rows


def test_parallel_fetch_uses_multiple_threads():
    """max_workers>1 actually fans the fetches across threads; max_workers=1
    stays on the calling thread."""
    import threading

    names = [f"T{i}" for i in range(6)]
    model = _make_multi_table_model(names)

    def make_fetch(seen):
        def fetch(schema, table, columns):
            seen.add(threading.get_ident())
            return [{"RID": f"{table}-0"}]

        return fetch

    # An instant fetch lets one pool thread finish every task before a second
    # starts, so the parallel fetch holds until a second thread has arrived
    # (or 2 s pass). A pool that fans out always gets there; a sequential one
    # times out and still fails the assertion.
    seen_par: set[int] = set()
    lock = threading.Lock()
    second_thread = threading.Event()

    def parallel_fetch(schema, table, columns):
        with lock:
            seen_par.add(threading.get_ident())
            if len(seen_par) > 1:
                second_thread.set()
        second_thread.wait(timeout=2)
        return [{"RID": f"{table}-0"}]

    compute_reachability(
        reached=_multi_reached(names),
        anchor_rids=[],
        model=model,
        fetch=parallel_fetch,
        max_workers=4,
    )
    assert len(seen_par) > 1, "parallel path did not use multiple threads"

    seen_seq: set[int] = set()
    compute_reachability(
        reached=_multi_reached(names),
        anchor_rids=[],
        model=model,
        fetch=make_fetch(seen_seq),
        max_workers=1,
    )
    assert len(seen_seq) == 1, "sequential path used more than one thread"


def test_parallel_fetch_propagates_error():
    """A fetch failure under parallelism aborts the whole call (no silent
    partial results) -- same semantics as the sequential path."""
    import pytest

    names = [f"T{i}" for i in range(6)]
    model = _make_multi_table_model(names)

    def boom(schema, table, columns):
        if table == "T3":
            raise RuntimeError("fetch failed")
        return [{"RID": f"{table}-0"}]

    with pytest.raises(RuntimeError, match="fetch failed"):
        compute_reachability(
            reached=_multi_reached(names),
            anchor_rids=[],
            model=model,
            fetch=boom,
            max_workers=8,
        )


def test_estimate_no_longer_imports_deep_join_helpers():
    """The deep-join path is deleted; estimate must not import it."""
    import inspect

    from deriva_ml.dataset import dataset as dataset_mod

    src = inspect.getsource(dataset_mod.Dataset.estimate_bag_size)
    assert "build_estimate_queries" not in src
    assert "run_estimate_queries" not in src
    assert "compute_reachability" in src


def test_deep_join_helpers_are_deleted():
    """The retired deep-join estimate functions must be gone."""
    import deriva_ml.dataset._estimate as est

    assert not hasattr(est, "build_estimate_queries")
    assert not hasattr(est, "run_estimate_queries")
    assert not hasattr(est, "QueryItem")
    assert hasattr(est, "assemble_estimate")  # kept
