"""Unit tests for ``DerivaML.lookup_provenance`` (Task 10 — consumption closure).

These reuse the ``FakeML`` harness from ``tests/helpers/provenance.py`` (its
Task 8 closure seams: snapshot availability, binding scans, and
``ml.calls`` recording) so the closure walk is exercised entirely offline.

Scope pinned here is Task 10's slice of the design
(``docs/specs/archive/2026-08-31-lookup-provenance-design.md``; decisions in ADR-0019):

- root typology + root-version resolution rule (§3),
- ``ArcKind.root`` at depth 0 and ``ArcKind.consumption`` arcs carrying
  concrete inputs (§6.1),
- the assets map with ALL producers and its two gap kinds (§6.2),
- ``no_workflow`` / ``unresolved_rid`` / ``sentinel_origin`` gaps,
- the unpinned-input quarantine (gap + provably zero snapshot-dependent
  seam calls),
- arc-identity dedup with minimum depth, and the strict execution budget,
- the version-authorship leg (§6.3) and the member-binding leg (§6.4).

``Dataset_Dataset`` containment is NOT a closure arc (ruling 8, #389):
provenance is execution-mediated, so a parent dataset enters only through
the consumption arc of the execution that authored the child version.
``test_containment_parents_are_not_walked`` and
``test_split_parent_enters_through_the_split_executions_consumption_arc``
pin the negative and positive halves of that rule.

Every RID comes from ``tests.helpers.rids.rid`` — never a hand-written
literal (the repo-wide RID discipline).
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from deriva_ml.core.exceptions import (
    DerivaMLException,
    DerivaMLValidationError,
    SnapshotUnavailable,
)
from deriva_ml.core.mixins.execution import _ALL_ARC_KINDS, BindingDiagnostic
from deriva_ml.execution.provenance import (
    ArcInputType,
    ArcKind,
    GapKind,
    ProvenanceClosure,
)
from deriva_ml.feature import FeatureProducerRecord
from tests.helpers.provenance import (
    FakeML,
    StubAsset,
    StubDataset,
    StubWorkflow,
    canonical,
)
from tests.helpers.rids import rid as _rid


@pytest.fixture(autouse=True)
def _no_ambient_worker_knob(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test without an ambient ``DERIVA_ML_PROVENANCE_WORKERS``.

    The knob turns the frontier prefetch off at 1, which would make the
    concurrency pins vacuous; tests that want it set it themselves.

    Args:
        monkeypatch: Pytest's environment patcher.

    Example:
        Illustrative; pytest applies it, never called directly::

            monkeypatch.delenv("DERIVA_ML_PROVENANCE_WORKERS", raising=False)
    """
    monkeypatch.delenv("DERIVA_ML_PROVENANCE_WORKERS", raising=False)


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _ds(n: int) -> str:
    return _rid(n, prefix="1")


def _ex(n: int) -> str:
    return _rid(n, prefix="2")


def _wf(n: int) -> str:
    return _rid(n, prefix="3")


def _as(n: int) -> str:
    return _rid(n, prefix="4")


def _fv(n: int) -> str:
    return _rid(n, prefix="5")


def _arcs_of(closure: ProvenanceClosure, rid: str):
    return closure.executions[rid].arcs


def _gaps_for(closure: ProvenanceClosure, kind: GapKind, subject: str | None = None):
    return [g for g in closure.gaps if g.kind == kind and (subject is None or g.subject_rid == subject)]


# ---------------------------------------------------------------------------
# Consumption closure — reach and concrete inputs.
# ---------------------------------------------------------------------------


def test_dataset_root_two_level_closure_reaches_all_executions():
    """DS2 <- EXB <- DS1 <- EXA <- DS0: both executions enter the closure,
    each with a consumption arc naming the concrete input rid + version."""
    ml = FakeML()
    ds0, ds1, ds2 = _ds(1), _ds(2), _ds(3)
    exa, exb = _ex(1), _ex(2)

    ml.add_dataset(ds0, description="raw", producer=None)
    ml.add_dataset(ds1, description="curated", producer=exa)
    ml.add_dataset(ds2, description="trained", producer=exb)
    ml.add_execution(
        exa,
        description="curate",
        workflow=StubWorkflow(workflow_rid=_wf(1), name="curator"),
        input_datasets=[StubDataset(ds0, "raw", "0.1.0", consumed_version="0.1.0")],
    )
    ml.add_execution(
        exb,
        description="train",
        workflow=StubWorkflow(workflow_rid=_wf(2), name="trainer"),
        input_datasets=[StubDataset(ds1, "curated", "1.0.0", consumed_version="1.0.0")],
    )
    ml.set_versioned_producer(ds1, "1.0.0", exa)

    closure = ml.lookup_provenance(ds2)

    assert isinstance(closure, ProvenanceClosure)
    assert set(closure.executions) == {exa, exb}
    assert closure.executions_visited == 2
    assert closure.traversal_complete is True
    assert closure.cap_hit is False

    # EXB is the root artifact's producer; EXA is in the closure because it
    # produced DS1@1.0.0, which EXB consumed — so the consumption arc lands
    # on EXA (the producer) naming the concrete input and its pinned version.
    assert [a.kind for a in _arcs_of(closure, exb)] == [ArcKind.root]

    exa_consumption = [a for a in _arcs_of(closure, exa) if a.kind == ArcKind.consumption]
    assert len(exa_consumption) == 1
    assert exa_consumption[0].input_rid == ds1
    assert exa_consumption[0].input_version == "1.0.0"
    assert exa_consumption[0].input_type == ArcInputType.dataset
    assert exa_consumption[0].consumed_by == exb
    assert exa_consumption[0].depth == 1

    # DS0 has no producer, so nothing enters the closure through it — but
    # both consumption edges were still observed as dataset facts.
    assert {ds0, ds1} <= set(closure.datasets)


def test_root_arc_on_execution_root():
    ml = FakeML()
    exa = _ex(1)
    ml.add_execution(exa, description="solo", workflow=StubWorkflow(workflow_rid=_wf(1), name="w"))

    closure = ml.lookup_provenance(exa)

    assert closure.root.type == "Execution"
    root_arcs = [a for a in _arcs_of(closure, exa) if a.kind == ArcKind.root]
    assert len(root_arcs) == 1
    assert root_arcs[0].depth == 0


def test_root_arc_on_dataset_root_producer():
    ml = FakeML()
    ds1, exa = _ds(1), _ex(1)
    ml.add_execution(exa, description="make", workflow=StubWorkflow(workflow_rid=_wf(1), name="w"))
    ml.add_dataset(ds1, description="made", producer=exa)

    closure = ml.lookup_provenance(ds1)

    root_arcs = [a for a in _arcs_of(closure, exa) if a.kind == ArcKind.root]
    assert len(root_arcs) == 1
    assert root_arcs[0].depth == 0


# ---------------------------------------------------------------------------
# Feature-value roots (spec §3, v1).
# ---------------------------------------------------------------------------


def test_feature_value_root_closure():
    """A feature value's closure is its binding execution + that execution's
    own upstream closure."""
    ml = FakeML()
    fv, binder, upstream = _fv(1), _ex(1), _ex(2)
    ds0 = _ds(1)

    ml.add_dataset(ds0, description="raw", producer=upstream)
    ml.add_execution(upstream, description="ingest", workflow=StubWorkflow(workflow_rid=_wf(2), name="ingest"))
    ml.add_execution(
        binder,
        description="annotate",
        workflow=StubWorkflow(workflow_rid=_wf(1), name="annotator"),
        input_datasets=[StubDataset(ds0, "raw", "0.1.0", consumed_version="0.1.0")],
    )
    ml.add_feature_value(fv, producer_execution=binder)
    ml.set_versioned_producer(ds0, "0.1.0", upstream)

    closure = ml.lookup_provenance(fv)

    assert closure.root.type == "Feature"
    assert set(closure.executions) == {binder, upstream}
    assert any(a.kind == ArcKind.root and a.depth == 0 for a in _arcs_of(closure, binder))


def test_feature_value_root_null_execution_gap():
    ml = FakeML()
    fv = _fv(1)
    ml.add_feature_value(fv, producer_execution=None)

    closure = ml.lookup_provenance(fv)

    assert closure.executions == {}
    gaps = _gaps_for(closure, GapKind.null_binding_execution, fv)
    assert len(gaps) == 1


def test_feature_value_root_sentinel_gap():
    ml = FakeML()
    fv, sentinel = _fv(1), _ex(66)
    ml.add_execution(sentinel, description="unknown provenance")
    ml.add_feature_value(fv, producer_execution=sentinel)
    ml._sentinel_execution_rid_or_none = lambda: sentinel  # type: ignore[method-assign]

    closure = ml.lookup_provenance(fv)

    assert sentinel not in closure.executions
    assert _gaps_for(closure, GapKind.sentinel_origin, sentinel)


def test_feature_value_root_unresolvable_binding_gap():
    """A binding execution RID that does not resolve is an ``unresolved_rid``
    gap, not a crash."""
    ml = FakeML()
    fv, ghost = _fv(1), _ex(99)
    ml.add_feature_value(fv, producer_execution=ghost)

    closure = ml.lookup_provenance(fv)

    assert closure.executions == {}
    assert _gaps_for(closure, GapKind.unresolved_rid, ghost)


# ---------------------------------------------------------------------------
# Root version resolution (spec §3).
# ---------------------------------------------------------------------------


def test_root_version_explicit_historical():
    ml = FakeML()
    ds1, exa, exb = _ds(1), _ex(1), _ex(2)
    ml.add_dataset(ds1, description="versioned")
    ml.add_version_row(ds1, "0.1.0", exa, rct="2025-01-01T00:00:00Z")
    ml.add_version_row(ds1, "0.2.0", exb, rct="2026-01-01T00:00:00Z")
    ml.add_execution(exa, description="origin")
    ml.add_execution(exb, description="later")

    closure = ml.lookup_provenance(ds1, version="0.1.0")

    assert closure.root.version == "0.1.0"


def test_root_version_omitted_resolves_latest():
    """Latest by ``_version_row_sort_key`` (RCT-primary), NOT by list order or
    RID order.

    Rows are scripted OLDEST-first, mirroring the real
    ``_dataset_version_rows`` contract (RCT-primary, earliest recorded
    first). That ordering is what makes this test non-vacuous: an
    implementation that shortcut to ``rows[0]`` would return the OLDEST
    version and fail here, whereas newest-first scripting would let that
    mutant pass.
    """
    ml = FakeML()
    ds1, exa, exb = _ds(1), _ex(1), _ex(2)
    ml.add_dataset(ds1, description="versioned")
    ml.add_version_row(ds1, "0.1.0", exa, rct="2025-01-01T00:00:00Z")
    ml.add_version_row(ds1, "4.13.0", exb, rct="2026-01-01T00:00:00Z")
    ml.add_execution(exa, description="origin")
    ml.add_execution(exb, description="later")

    closure = ml.lookup_provenance(ds1)

    assert closure.root.version == "4.13.0"


def test_root_version_omitted_uses_rct_order_not_label_order():
    """The pin comes from ``_version_row_sort_key`` (RCT-primary), so the
    latest RECORDED version wins even when its label sorts lower — a plain
    PEP-440 max over labels would wrongly pick 4.13.0 here."""
    ml = FakeML()
    ds1, exa, exb = _ds(1), _ex(1), _ex(2)
    ml.add_dataset(ds1, description="versioned")
    ml.add_version_row(ds1, "4.13.0", exa, rct="2025-01-01T00:00:00Z")
    ml.add_version_row(ds1, "0.2.0", exb, rct="2026-01-01T00:00:00Z")
    ml.add_execution(exa, description="origin")
    ml.add_execution(exb, description="rollback")

    closure = ml.lookup_provenance(ds1)

    assert closure.root.version == "0.2.0"


def test_root_version_unknown_raises_validation_error():
    ml = FakeML()
    ds1, exa = _ds(1), _ex(1)
    ml.add_dataset(ds1, description="versioned")
    ml.add_version_row(ds1, "0.1.0", exa)
    ml.add_execution(exa)

    with pytest.raises(DerivaMLValidationError, match="9.9.9"):
        ml.lookup_provenance(ds1, version="9.9.9")


def test_dataset_with_no_version_rows_gap_and_degraded_walk():
    """No version rows at all: ``version_unresolvable`` gap, ``root.version``
    stays None, and the walk still runs on non-snapshot arcs."""
    ml = FakeML()
    ds1, exa = _ds(1), _ex(1)
    ml._rids[ds1] = ("Dataset", set(), {"Description": "no versions"})
    ml.set_member_producers(ds1, {exa})
    ml.add_execution(exa, description="member producer")

    closure = ml.lookup_provenance(ds1)

    assert closure.root.version is None
    assert _gaps_for(closure, GapKind.version_unresolvable, ds1)
    # Degraded but not empty: the member producer still enters the closure.
    assert exa in closure.executions


def test_pinned_root_scans_members_at_the_pin_not_live():
    """A closure pinned to an old version must scan that version's members.
    Scanning live would leak a post-pin execution into a historical answer."""
    ml = FakeML()
    ds1, at_pin, post_pin = _ds(1), _ex(1), _ex(2)
    ml.add_dataset(ds1, description="pinned", producer=None)
    ml.add_version_row(ds1, "0.1.0", None, rct="2025-01-01T00:00:00Z")
    ml.add_execution(at_pin, description="member producer at the pin")
    ml.add_execution(post_pin, description="ran AFTER the pinned version")
    ml.set_member_producers(ds1, {at_pin, post_pin})  # live membership
    ml.set_versioned_member_producers(ds1, "0.1.0", {at_pin})  # membership at the pin

    closure = ml.lookup_provenance(ds1, version="0.1.0")

    assert set(closure.executions) == {at_pin}
    assert post_pin not in closure.executions
    # The seam was actually asked for the pinned version, not for live state.
    member_scans = [c for c in ml.calls if c[0] == "_producers_of_dataset_members"]
    assert member_scans == [("_producers_of_dataset_members", (ds1, "0.1.0"))]


def test_version_kwarg_on_execution_root_raises():
    ml = FakeML()
    exa = _ex(1)
    ml.add_execution(exa)

    with pytest.raises(DerivaMLValidationError, match="Dataset"):
        ml.lookup_provenance(exa, version="0.1.0")


# ---------------------------------------------------------------------------
# Budget validation.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, True, "2", 2.5])
def test_max_executions_strict_boundary(bad):
    """Strict int ge=1: zero, negative, bool, str, and float all rejected at
    the call boundary (the repo's VALIDATION_CONFIG is non-strict, so
    ``Field(strict=True)`` is what makes ``True`` and ``"2"`` fail)."""
    ml = FakeML()
    exa = _ex(1)
    ml.add_execution(exa)

    with pytest.raises(ValidationError):
        ml.lookup_provenance(exa, max_executions=bad)


def test_cap_truncation_emits_no_false_unresolved_gap_across_seeds():
    """Two member-producer seeds, budget of one: the seed the cap dropped is
    perfectly resolvable, so calling it ``unresolved_rid`` would be a lie.
    ``cap_hit`` / ``traversal_complete=False`` are its explanation."""
    ml = FakeML()
    ds_root, m1, m2 = _ds(1), _ex(1), _ex(2)
    ml.add_dataset(ds_root, description="root", producer=None)
    ml.add_execution(m1, description="member producer 1")
    ml.add_execution(m2, description="member producer 2")
    ml.set_member_producers(ds_root, {m1, m2})

    closure = ml.lookup_provenance(ds_root, max_executions=1)

    assert closure.cap_hit is True
    assert closure.traversal_complete is False
    assert closure.executions_visited == 1
    assert _gaps_for(closure, GapKind.unresolved_rid) == []


def test_cap_truncation_emits_no_false_unresolved_gap_mid_chain():
    """A 3-deep chain truncated at 2: the third execution is resolvable and
    was merely not reached, so it must not be reported as unresolved."""
    ml = FakeML()
    ds0, ds1, ds2, ds3 = _ds(1), _ds(2), _ds(3), _ds(4)
    exa, exb, exc = _ex(1), _ex(2), _ex(3)

    ml.add_dataset(ds0, producer=None)
    ml.add_dataset(ds1, producer=exa)
    ml.add_dataset(ds2, producer=exb)
    ml.add_dataset(ds3, producer=exc)
    ml.add_execution(exa, description="a", input_datasets=[StubDataset(ds0, consumed_version="0.1.0")])
    ml.add_execution(exb, description="b", input_datasets=[StubDataset(ds1, consumed_version="1.0.0")])
    ml.add_execution(exc, description="c", input_datasets=[StubDataset(ds2, consumed_version="2.0.0")])
    ml.set_versioned_producer(ds1, "1.0.0", exa)
    ml.set_versioned_producer(ds2, "2.0.0", exb)

    closure = ml.lookup_provenance(ds3, max_executions=2)

    assert closure.cap_hit is True
    assert closure.traversal_complete is False
    assert closure.executions_visited == 2
    assert exa not in closure.executions  # truncated
    assert _gaps_for(closure, GapKind.unresolved_rid) == []


def test_cap_sets_traversal_complete_false():
    ml = FakeML()
    ds0, ds1, ds2 = _ds(1), _ds(2), _ds(3)
    exa, exb = _ex(1), _ex(2)
    ml.add_dataset(ds0, producer=None)
    ml.add_dataset(ds1, producer=exa)
    ml.add_dataset(ds2, producer=exb)
    ml.add_execution(exa, input_datasets=[StubDataset(ds0, consumed_version="0.1.0")])
    ml.add_execution(exb, input_datasets=[StubDataset(ds1, consumed_version="1.0.0")])
    ml.set_versioned_producer(ds1, "1.0.0", exa)

    closure = ml.lookup_provenance(ds2, max_executions=1)

    assert closure.traversal_complete is False
    assert closure.cap_hit is True
    assert closure.executions_visited == 1


# ---------------------------------------------------------------------------
# Arc identity: distinct inputs vs rediscovery.
# ---------------------------------------------------------------------------


def test_diamond_two_distinct_consumption_arcs():
    """One shared producer reached through two DIFFERENT inputs yields TWO
    consumption arcs (different input_rid ⇒ different identity)."""
    ml = FakeML()
    ds_left, ds_right, ds_root = _ds(1), _ds(2), _ds(3)
    shared, consumer = _ex(1), _ex(2)

    ml.add_dataset(ds_left, description="left", producer=shared)
    ml.add_dataset(ds_right, description="right", producer=shared)
    ml.add_dataset(ds_root, description="root", producer=consumer)
    ml.add_execution(shared, description="fan-out producer")
    ml.add_execution(
        consumer,
        description="joins both",
        input_datasets=[
            StubDataset(ds_left, "left", "1.0.0", consumed_version="1.0.0"),
            StubDataset(ds_right, "right", "1.0.0", consumed_version="1.0.0"),
        ],
    )
    ml.set_versioned_producer(ds_left, "1.0.0", shared)
    ml.set_versioned_producer(ds_right, "1.0.0", shared)

    closure = ml.lookup_provenance(ds_root)

    consumption = [a for a in _arcs_of(closure, shared) if a.kind == ArcKind.consumption]
    assert len(consumption) == 2
    assert {a.input_rid for a in consumption} == {ds_left, ds_right}


def test_same_identity_rediscovery_dedups_min_depth():
    """The same (kind, consumer, input, version) fact discovered at two
    depths collapses to ONE arc carrying the minimum depth."""
    ml = FakeML()
    ds_shared, ds_mid, ds_root = _ds(1), _ds(2), _ds(3)
    producer, mid, top = _ex(1), _ex(2), _ex(3)

    ml.add_dataset(ds_shared, description="shared", producer=producer)
    ml.add_dataset(ds_mid, description="mid", producer=mid)
    ml.add_dataset(ds_root, description="root", producer=top)
    ml.add_execution(producer, description="produces shared")
    # `mid` consumes the shared dataset...
    ml.add_execution(mid, description="mid", input_datasets=[StubDataset(ds_shared, consumed_version="1.0.0")])
    # ...and so does `top`, at a shallower depth, plus it consumes mid's output.
    ml.add_execution(
        top,
        description="top",
        input_datasets=[
            StubDataset(ds_mid, consumed_version="1.0.0"),
            StubDataset(ds_shared, consumed_version="1.0.0"),
        ],
    )
    ml.set_versioned_producer(ds_shared, "1.0.0", producer)
    ml.set_versioned_producer(ds_mid, "1.0.0", mid)

    closure = ml.lookup_provenance(ds_root)

    # `producer` was reached from `top` (depth 1) and from `mid` (depth 2),
    # but only the top arc identity repeats per consumer, so assert on the
    # per-consumer arc: exactly one arc per (consumer, input) pair.
    identities = [a.identity() for a in _arcs_of(closure, producer)]
    assert len(identities) == len(set(identities))

    # The shared dataset is consumed by BOTH top and mid — two distinct
    # identities (different consumed_by), each recorded once.
    shared_arcs = [a for a in _arcs_of(closure, producer) if a.input_rid == ds_shared]
    assert {a.consumed_by for a in shared_arcs} == {top, mid}
    # Arc depth is the PRODUCER's hop count from the root: reached from
    # `top` (root, depth 0) the producer sits at depth 1; reached from `mid`
    # (depth 1) it sits at depth 2.
    by_consumer = {a.consumed_by: a for a in shared_arcs}
    assert by_consumer[top].depth == 1
    assert by_consumer[mid].depth == 2


def test_rediscovery_at_shallower_depth_lowers_recorded_depth():
    """A literal re-emission of the SAME arc identity at a shallower depth
    lowers the recorded depth rather than appending a second arc."""
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder

    builder = ClosureBuilder()
    consumer, producer, ds = _ex(1), _ex(2), _ds(1)
    builder.record_arc(
        producer,
        kind=ArcKind.consumption,
        depth=3,
        consumed_by=consumer,
        input_rid=ds,
        input_type=ArcInputType.dataset,
        input_version="1.0.0",
    )
    builder.record_arc(
        producer,
        kind=ArcKind.consumption,
        depth=1,
        consumed_by=consumer,
        input_rid=ds,
        input_type=ArcInputType.dataset,
        input_version="1.0.0",
    )

    arcs = builder.arcs_for(producer)
    assert len(arcs) == 1
    assert arcs[0].depth == 1


# ---------------------------------------------------------------------------
# Engine bookkeeping (carried Task 9 review findings).
# ---------------------------------------------------------------------------


def test_unpinned_edge_does_not_consume_dataset_budget():
    """Carried finding (a): an unpinned edge is a quarantine, not an
    expansion — it must not count toward ``datasets_visited`` or eat the
    dataset budget, because nothing was walked."""
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder, WalkEngine

    builder = ClosureBuilder()
    engine = WalkEngine(FakeML(), builder, max_executions=10, dataset_budget=1, closure_mode=True)

    engine.expand_dataset(_ds(1), None, depth=0)
    assert engine.datasets_visited == 0
    assert engine.cap_hit is False

    # A single pinned expansion still fits the budget of 1 — it would not
    # have, had the unpinned edge consumed a slot.
    engine.expand_dataset(_ds(2), "1.0.0", depth=0)
    assert engine.datasets_visited == 1
    assert engine.cap_hit is False


def test_drain_stops_at_cap_and_marks_it():
    """A queue that outlives the execution budget stops the drain and
    reports the traversal as incomplete rather than silently truncating."""
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder, WalkEngine

    ml = FakeML()
    exa, exb = _ex(1), _ex(2)
    ml.add_execution(exa, description="a")
    ml.add_execution(exb, description="b")

    builder = ClosureBuilder()
    engine = WalkEngine(ml, builder, max_executions=1, closure_mode=True)
    engine.enqueue_execution(exa, depth=1)
    engine.enqueue_execution(exb, depth=1)
    engine.drain(depth_remaining=None)

    assert engine.executions_visited == 1
    assert engine.cap_hit is True
    assert engine.flags["walked_complete"] is False


def test_arc_target_that_never_became_a_member_is_not_in_executions():
    """``build_executions`` keys off resolved summaries, so an arc recorded
    against a RID that never expanded yields no half-empty member — the
    RID's absence is what the closure's gaps then have to explain."""
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder

    builder = ClosureBuilder()
    ghost, consumer = _ex(99), _ex(1)
    builder.record_arc(ghost, kind=ArcKind.consumption, depth=1, consumed_by=consumer)

    assert builder.arcs_for(ghost)  # the arc was recorded...
    assert builder.build_executions() == {}  # ...but no member was fabricated


# ---------------------------------------------------------------------------
# Assets (§6.2).
# ---------------------------------------------------------------------------


def test_asset_two_producers_all_reported_plus_gap():
    ml = FakeML()
    asset, prod_a, prod_b, consumer, ds_root = _as(1), _ex(1), _ex(2), _ex(3), _ds(1)
    ml.add_asset(asset, "Execution_Asset", filename="w.pt", producers=[prod_b, prod_a])
    ml.add_execution(prod_a, description="a")
    ml.add_execution(prod_b, description="b")
    ml.add_execution(
        consumer,
        description="consumer",
        input_assets=[StubAsset(asset_rid=asset, filename="w.pt", asset_table="Execution_Asset")],
    )
    ml.add_dataset(ds_root, producer=consumer)

    closure = ml.lookup_provenance(ds_root)

    assert asset in closure.assets
    # Fetched order (prod_b first, as scripted) is preserved during
    # accumulation, but the finalized closure sorts output lists for
    # determinism (spec §4) — both producers are still reported, just sorted.
    assert closure.assets[asset].producers == sorted([prod_b, prod_a])
    assert closure.assets[asset].consumed_by == [consumer]
    assert _gaps_for(closure, GapKind.multiple_asset_producers, asset)
    # Both producers enter the closure with consumption arcs.
    assert {prod_a, prod_b} <= set(closure.executions)


def test_asset_root_reports_all_producers_plus_gap():
    """§6.2 applies to the ROOT asset too: a multi-producer asset root seeds
    from ALL producers, registers the asset as a closure member, and raises
    the multiplicity gap — never ``_classify_rid``'s first-match choice."""
    ml = FakeML()
    asset, prod_a, prod_b = _as(1), _ex(1), _ex(2)
    ml.add_asset(asset, "Execution_Asset", filename="w.pt", producers=[prod_b, prod_a])
    ml.add_execution(prod_a, description="a")
    ml.add_execution(prod_b, description="b")

    closure = ml.lookup_provenance(asset)

    assert closure.root.type == "Asset"
    assert set(closure.executions) == {prod_a, prod_b}
    # Both producers are root-adjacent facts, so both carry a root arc.
    for producer in (prod_a, prod_b):
        assert any(a.kind == ArcKind.root and a.depth == 0 for a in _arcs_of(closure, producer))
    assert asset in closure.assets
    # Sorted at finalize (spec §4) — fetched order (prod_b first) governs
    # accumulation only.
    assert closure.assets[asset].producers == sorted([prod_b, prod_a])
    assert _gaps_for(closure, GapKind.multiple_asset_producers, asset)


def test_asset_root_with_zero_producers_is_a_member_with_gap():
    """A producerless asset root still enters ``closure.assets`` and reports
    ``no_asset_producer`` — an empty closure with no gap would be silent."""
    ml = FakeML()
    asset = _as(1)
    ml.add_asset(asset, "Execution_Asset", filename="orphan.csv", producers=[])

    closure = ml.lookup_provenance(asset)

    assert closure.executions == {}
    assert asset in closure.assets
    assert closure.assets[asset].producers == []
    assert closure.assets[asset].consumed_by == []
    assert _gaps_for(closure, GapKind.no_asset_producer, asset)


def test_asset_zero_producers_gap():
    ml = FakeML()
    asset, consumer, ds_root = _as(1), _ex(1), _ds(1)
    ml.add_asset(asset, "Execution_Asset", filename="in.csv", producers=[])
    ml.add_execution(
        consumer,
        description="consumer",
        input_assets=[StubAsset(asset_rid=asset, filename="in.csv", asset_table="Execution_Asset")],
    )
    ml.add_dataset(ds_root, producer=consumer)

    closure = ml.lookup_provenance(ds_root)

    assert closure.assets[asset].producers == []
    assert _gaps_for(closure, GapKind.no_asset_producer, asset)


# ---------------------------------------------------------------------------
# Execution-level gaps.
# ---------------------------------------------------------------------------


def test_execution_without_workflow_gap():
    ml = FakeML()
    exa, ds_root = _ex(1), _ds(1)
    ml.add_execution(exa, description="no workflow", workflow=None)
    ml.add_dataset(ds_root, producer=exa)

    closure = ml.lookup_provenance(ds_root)

    assert _gaps_for(closure, GapKind.no_workflow, exa)


def test_unresolved_rid_gap_mid_walk():
    """A parent execution RID that does not resolve mid-walk becomes an
    ``unresolved_rid`` gap; the rest of the walk continues."""
    ml = FakeML()
    ds_root, ds_in, good, ghost = _ds(1), _ds(2), _ex(1), _ex(99)
    ml.add_dataset(ds_in, description="input", producer=ghost)
    ml.set_versioned_producer(ds_in, "1.0.0", ghost)
    ml.add_execution(good, description="good", input_datasets=[StubDataset(ds_in, consumed_version="1.0.0")])
    ml.add_dataset(ds_root, producer=good)

    closure = ml.lookup_provenance(ds_root)

    assert good in closure.executions
    assert ghost not in closure.executions
    assert _gaps_for(closure, GapKind.unresolved_rid, ghost)


def test_sentinel_never_expanded_gap_emitted():
    """The unknown-provenance sentinel never becomes a closure member, even
    when it is a recorded producer of a consumed input."""
    ml = FakeML()
    ds_root, ds_in, consumer, sentinel = _ds(1), _ds(2), _ex(1), _ex(66)
    ml.add_execution(sentinel, description="unknown provenance")
    ml.add_dataset(ds_in, description="input", producer=sentinel)
    ml.set_versioned_producer(ds_in, "1.0.0", sentinel)
    ml.add_execution(consumer, description="consumer", input_datasets=[StubDataset(ds_in, consumed_version="1.0.0")])
    ml.add_dataset(ds_root, producer=consumer)
    ml._sentinel_execution_rid_or_none = lambda: sentinel  # type: ignore[method-assign]

    closure = ml.lookup_provenance(ds_root)

    assert sentinel not in closure.executions
    assert _gaps_for(closure, GapKind.sentinel_origin, sentinel)
    assert consumer in closure.executions
    # The sentinel resolves fine — it is excluded by design, so calling it
    # "unresolved" would be a dishonest gap on top of the honest one.
    assert not _gaps_for(closure, GapKind.unresolved_rid, sentinel)


# ---------------------------------------------------------------------------
# Unpinned-input quarantine (§6.1).
# ---------------------------------------------------------------------------


def test_unpinned_input_quarantined_no_snapshot_calls():
    """An unpinned dataset input yields an ``unpinned_input`` gap and a
    bare facts record, and provably makes ZERO snapshot-dependent seam
    calls for that dataset."""
    ml = FakeML()
    ds_root, ds_unpinned, consumer = _ds(1), _ds(2), _ex(1)
    ml.add_dataset(ds_unpinned, description="unpinned input", producer=None)
    ml.add_execution(
        consumer,
        description="consumer",
        input_datasets=[StubDataset(ds_unpinned, "unpinned input", "1.0.0", consumed_version=None)],
    )
    ml.add_dataset(ds_root, producer=consumer)
    ml.calls.clear()

    closure = ml.lookup_provenance(ds_root)

    assert _gaps_for(closure, GapKind.unpinned_input, ds_unpinned)
    facts = closure.datasets[ds_unpinned].versions
    assert len(facts) == 1
    only = next(iter(facts.values()))
    assert only.origin_recorded is None
    assert only.version_authors == []

    snapshot_dependent = {
        "Dataset.strict_version_snapshot_catalog",
        "_find_feature_producers_impl",
        "lookup_dataset",
    }
    offending = [c for c in ml.calls if c[0] in snapshot_dependent and ds_unpinned in c[1]]
    assert offending == [], f"snapshot-dependent calls leaked for the unpinned dataset: {offending}"
    # The version-history read is also snapshot-flavored authorship work and
    # must not fire for a quarantined dataset.
    assert not [c for c in ml.calls if c[0] == "_dataset_version_rows" and c[1] == (ds_unpinned,)]


# ---------------------------------------------------------------------------
# Version-authorship arc (§6.3) — snapshot-read, bounded at the walked version.
# ---------------------------------------------------------------------------


def _authorship_arcs(closure: ProvenanceClosure, rid: str):
    return [a for a in _arcs_of(closure, rid) if a.kind == ArcKind.version_authorship]


def _snapshot_row(dataset_rid: str, version: str, execution: str | None, rct: str) -> dict:
    """Build one snapshot-scoped ``Dataset_Version`` row.

    Shaped exactly like ``_dataset_version_rows``' output so the snapshot
    read and the live read are interchangeable to the engine.
    """
    return {
        "RID": f"{dataset_rid}-VER-{version}",
        "RCT": rct,
        "Version": version,
        "Execution": execution,
        "Description": None,
    }


def _dataset_root_with_snapshot_authors(
    ml: FakeML,
    dataset_rid: str,
    walked_version: str,
    rows: list[dict],
    *,
    live_rows: list[dict] | None = None,
) -> None:
    """Script a Dataset root pinned at ``walked_version`` whose snapshot read
    returns ``rows``.

    ``live_rows`` (defaulting to ``rows``) feeds the LIVE
    ``_dataset_version_rows`` seam, which the root-version resolution uses;
    the authorship leg must read ``rows`` instead.
    """
    ml.add_dataset(dataset_rid, description="root", producer=None)
    for row in live_rows if live_rows is not None else rows:
        ml.add_version_row(dataset_rid, row["Version"], row["Execution"], rct=row["RCT"])
    ml.set_snapshot_available(dataset_rid, walked_version, True)
    ml.set_snapshot_version_rows(dataset_rid, walked_version, rows)


def test_authorship_bounded_at_walked_version():
    """Walked at 0.2.0 with snapshot rows 0.1.0/0.2.0/0.3.0: the authors of
    0.1.0 and 0.2.0 enter the closure with version_authorship arcs; 0.3.0's
    author does not (a later version's author must never leak into a pinned
    closure)."""
    ml = FakeML()
    ds = _ds(1)
    author_1, author_2, author_3 = _ex(1), _ex(2), _ex(3)
    for ex in (author_1, author_2, author_3):
        ml.add_execution(ex, description=f"authored by {ex}")

    rows = [
        _snapshot_row(ds, "0.1.0", author_1, "2025-01-01T00:00:00Z"),
        _snapshot_row(ds, "0.2.0", author_2, "2025-02-01T00:00:00Z"),
        _snapshot_row(ds, "0.3.0", author_3, "2025-03-01T00:00:00Z"),
    ]
    _dataset_root_with_snapshot_authors(ml, ds, "0.2.0", rows)

    closure = ml.lookup_provenance(ds, version="0.2.0")

    assert {author_1, author_2} <= set(closure.executions)
    assert author_3 not in closure.executions

    for author, version in ((author_1, "0.1.0"), (author_2, "0.2.0")):
        arcs = _authorship_arcs(closure, author)
        assert len(arcs) == 1
        assert arcs[0].input_rid == ds
        assert arcs[0].input_version == version
        assert arcs[0].input_type == ArcInputType.dataset

    # And the facts carry exactly the bounded attribution trace.
    facts = closure.datasets[ds].versions["0.2.0"]
    assert [va.version for va in facts.version_authors] == ["0.1.0", "0.2.0"]
    assert [va.execution_rid for va in facts.version_authors] == [author_1, author_2]


def test_authorship_reads_the_snapshot_not_the_live_history():
    """The snapshot-faithfulness pin: when the snapshot-scoped rows DIFFER
    from the live ``_dataset_version_rows``, the snapshot values win — and
    the live seam is provably not what the authorship read used."""
    ml = FakeML()
    ds = _ds(1)
    snapshot_author, live_only_author = _ex(1), _ex(2)
    ml.add_execution(snapshot_author, description="author as recorded at the snapshot")
    ml.add_execution(live_only_author, description="rewritten author, live only")

    snapshot_rows = [_snapshot_row(ds, "1.0.0", snapshot_author, "2025-01-01T00:00:00Z")]
    live_rows = [_snapshot_row(ds, "1.0.0", live_only_author, "2025-01-01T00:00:00Z")]
    _dataset_root_with_snapshot_authors(ml, ds, "1.0.0", snapshot_rows, live_rows=live_rows)

    closure = ml.lookup_provenance(ds, version="1.0.0")

    facts = closure.datasets[ds].versions["1.0.0"]
    assert [va.execution_rid for va in facts.version_authors] == [snapshot_author]
    # The authorship ARC (the leg under test) names the snapshot's author and
    # nobody else — the live rewrite contributed no attribution at all.
    assert len(_authorship_arcs(closure, snapshot_author)) == 1
    assert _authorship_arcs(closure, live_only_author) == []

    # The read went through the snapshot seam, not the live one.
    assert ("_dataset_version_rows_at", (ds, "1.0.0")) in ml.calls


def test_authorship_origin_recorded_true_from_snapshot_rows():
    ml = FakeML()
    ds, origin = _ds(1), _ex(1)
    ml.add_execution(origin, description="origin")
    rows = [_snapshot_row(ds, "0.1.0", origin, "2025-01-01T00:00:00Z")]
    _dataset_root_with_snapshot_authors(ml, ds, "0.1.0", rows)

    closure = ml.lookup_provenance(ds, version="0.1.0")

    assert closure.datasets[ds].versions["0.1.0"].origin_recorded is True
    assert _gaps_for(closure, GapKind.origin_unrecorded, ds) == []


def test_authorship_origin_recorded_false_for_null_first_author():
    """A first row with no author is not a recorded origin — and the row
    itself is a ``no_version_author`` gap."""
    ml = FakeML()
    ds, later = _ds(1), _ex(1)
    ml.add_execution(later, description="later toucher")
    rows = [
        _snapshot_row(ds, "0.1.0", None, "2025-01-01T00:00:00Z"),
        _snapshot_row(ds, "0.2.0", later, "2025-02-01T00:00:00Z"),
    ]
    _dataset_root_with_snapshot_authors(ml, ds, "0.2.0", rows)

    closure = ml.lookup_provenance(ds, version="0.2.0")

    facts = closure.datasets[ds].versions["0.2.0"]
    assert facts.origin_recorded is False
    assert _gaps_for(closure, GapKind.no_version_author, ds)
    # origin_recorded=False on the ORIGIN row is its own gap kind, distinct
    # from the row-level no_version_author gap above.
    assert _gaps_for(closure, GapKind.origin_unrecorded, ds)
    # The author-less row is still part of the attribution trace.
    assert [va.version for va in facts.version_authors] == ["0.1.0", "0.2.0"]
    assert facts.version_authors[0].execution_rid is None


def test_authorship_origin_recorded_false_for_sentinel_first_author():
    """A sentinel-authored origin is recorded-but-unknown: ``origin_recorded``
    is False, a ``sentinel_origin`` gap fires, and the sentinel is NOT
    enqueued as a closure member."""
    ml = FakeML()
    ds, sentinel = _ds(1), _ex(66)
    ml.add_execution(sentinel, description="unknown provenance")
    ml._sentinel_execution_rid_or_none = lambda: sentinel  # type: ignore[method-assign]
    rows = [_snapshot_row(ds, "0.1.0", sentinel, "2025-01-01T00:00:00Z")]
    _dataset_root_with_snapshot_authors(ml, ds, "0.1.0", rows)

    closure = ml.lookup_provenance(ds, version="0.1.0")

    assert closure.datasets[ds].versions["0.1.0"].origin_recorded is False
    assert sentinel not in closure.executions
    assert _gaps_for(closure, GapKind.sentinel_origin, sentinel)
    # origin_recorded=False on the ORIGIN row is its own gap kind, distinct
    # from the sentinel-authored-row gap above (which names the sentinel,
    # not the dataset).
    assert _gaps_for(closure, GapKind.origin_unrecorded, ds)


def test_authorship_walked_version_absent_at_snapshot():
    """The walked version has no row in the snapshot-scoped history: the
    bound cannot be applied honestly, so nothing is attributed and a
    ``version_unresolvable`` gap explains why."""
    ml = FakeML()
    ds, other = _ds(1), _ex(1)
    ml.add_execution(other, description="author of some other version")
    ml.add_dataset(ds, description="root", producer=None)
    ml.add_version_row(ds, "0.2.0", other, rct="2025-02-01T00:00:00Z")
    ml.set_snapshot_available(ds, "0.2.0", True)
    # The snapshot-scoped read knows only 0.1.0 — the walked pin is absent.
    ml.set_snapshot_version_rows(ds, "0.2.0", [_snapshot_row(ds, "0.1.0", other, "2025-01-01T00:00:00Z")])

    closure = ml.lookup_provenance(ds, version="0.2.0")

    assert _gaps_for(closure, GapKind.version_unresolvable, ds)
    facts = closure.datasets[ds].versions["0.2.0"]
    assert facts.version_authors == []
    assert facts.origin_recorded is None
    # No authorship arc was attributed: the bound could not be applied, so
    # attributing anything would be a guess.
    assert _authorship_arcs(closure, other) == []


def test_authorship_snapshot_unavailable_is_a_chain_break():
    """No resolvable snapshot: a ``snapshot_chain_break`` gap and zero
    authorship arcs, with the version still registered as a bare closure
    member.

    This is the surviving producer of ``snapshot_chain_break`` after ruling
    8 removed the ancestry leg — the gap kind is not orphaned."""
    ml = FakeML()
    ds, author = _ds(1), _ex(1)
    ml.add_execution(author, description="author")
    ml.add_dataset(ds, description="root", producer=None)
    ml.add_version_row(ds, "0.1.0", author, rct="2025-01-01T00:00:00Z")
    ml.set_snapshot_available(ds, "0.1.0", False)
    # Scripted rows exist, but must never be read without a snapshot.
    ml.set_snapshot_version_rows(ds, "0.1.0", [_snapshot_row(ds, "0.1.0", author, "2025-01-01T00:00:00Z")])

    closure = ml.lookup_provenance(ds, version="0.1.0")

    assert _gaps_for(closure, GapKind.snapshot_chain_break, ds)
    facts = closure.datasets[ds].versions["0.1.0"]
    assert facts.version_authors == []
    assert facts.origin_recorded is None
    assert _authorship_arcs(closure, author) == []
    # The snapshot guard fired BEFORE any snapshot-scoped read.
    assert not [c for c in ml.calls if c[0] == "_dataset_version_rows_at"]


def test_authorship_authors_are_themselves_expanded():
    """A version author is a full closure member: its own consumed inputs
    are walked, so the producer of what it consumed also enters the
    closure."""
    ml = FakeML()
    ds_root, ds_input = _ds(1), _ds(2)
    author, upstream = _ex(1), _ex(2)

    ml.add_dataset(ds_input, description="input to the author", producer=upstream)
    ml.set_versioned_producer(ds_input, "1.0.0", upstream)
    ml.add_execution(upstream, description="upstream producer")
    ml.add_execution(
        author,
        description="authored the root version",
        input_datasets=[StubDataset(ds_input, "input", "1.0.0", consumed_version="1.0.0")],
    )
    rows = [_snapshot_row(ds_root, "1.0.0", author, "2025-01-01T00:00:00Z")]
    _dataset_root_with_snapshot_authors(ml, ds_root, "1.0.0", rows)

    closure = ml.lookup_provenance(ds_root, version="1.0.0")

    assert {author, upstream} <= set(closure.executions)
    # `upstream` arrived through the AUTHOR's expansion, i.e. a consumption
    # arc naming the author as the consumer.
    consumption = [a for a in _arcs_of(closure, upstream) if a.kind == ArcKind.consumption]
    assert [a.consumed_by for a in consumption] == [author]


def test_authorship_memoizes_snapshot_resolution_per_dataset_version():
    """The same (dataset, version) reached through two paths is EXPANDED
    exactly once, so each snapshot-dependent leg runs once.

    The invariant is per-expansion memoization, not a raw seam-call count.
    ``expand_dataset`` resolves the shared snapshot exactly once via
    ``read_dataset_leg`` and hands it to both snapshot-dependent
    legs; what must never happen is two EXPANSIONS, which is what the
    per-leg call counts below pin directly.
    """
    ml = FakeML()
    ds_root, ds_shared = _ds(1), _ds(2)
    top, left, right, shared_author = _ex(1), _ex(2), _ex(3), _ex(4)

    ml.add_execution(shared_author, description="authored the shared version")
    # Two consumers of the SAME (dataset, version).
    for consumer in (left, right):
        ml.add_execution(
            consumer,
            description=f"consumer {consumer}",
            input_datasets=[StubDataset(ds_shared, "shared", "1.0.0", consumed_version="1.0.0")],
        )
    ml.add_dataset(ds_shared, description="shared", producer=None)
    ml.set_snapshot_available(ds_shared, "1.0.0", True)
    ml.set_snapshot_version_rows(
        ds_shared, "1.0.0", [_snapshot_row(ds_shared, "1.0.0", shared_author, "2025-01-01T00:00:00Z")]
    )
    ml.add_dataset(ds_root, description="root", producer=top)
    ml.add_execution(top, description="top")
    ml.set_member_producers(ds_root, {left, right})

    closure = ml.lookup_provenance(ds_root)

    assert shared_author in closure.executions

    # ONE expansion: each snapshot-dependent leg fired exactly once for the
    # shared pair, even though two consumers reached it. These are the
    # assertions a memoization regression actually breaks.
    for seam in ("_dataset_version_rows_at", "_find_feature_producers_impl"):
        leg_calls = [c for c in ml.calls if c[0] == seam and c[1][:2] == (ds_shared, "1.0.0")]
        assert len(leg_calls) == 1, f"{seam} ran {len(leg_calls)} times for the shared pair, expected once"

    # And the snapshot is resolved exactly ONCE — the engine's shared
    # resolution, handed to both legs. A second would mean a second
    # expansion slipped through the memo.
    resolutions = [
        c for c in ml.calls if c[0] == "Dataset.strict_version_snapshot_catalog" and c[1] == (ds_shared, "1.0.0")
    ]
    assert len(resolutions) == 1, f"snapshot resolved {len(resolutions)} times, expected one per expansion"


def _dataset_budget_walk(ml: FakeML, consumer: str, *, dataset_budget: int):
    """Run a closure walk with an explicit dataset budget, returning
    ``(engine, builder)``."""
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder, WalkEngine

    builder = ClosureBuilder()
    engine: WalkEngine[str] = WalkEngine(
        ml,
        builder,
        arcs=frozenset({ArcKind.root, ArcKind.consumption, ArcKind.version_authorship}),
        max_executions=50,
        dataset_budget=dataset_budget,
        closure_mode=True,
    )
    builder.record_arc(consumer, kind=ArcKind.root, depth=0)
    engine.expand_execution(consumer, depth_remaining=None, depth=0)
    engine.drain(depth_remaining=None)
    return engine, builder


def _two_input_consumer(ml: FakeML) -> tuple[str, str, str, str, str, str]:
    """Script a consumer of two distinct pinned datasets, each with one
    snapshot-recorded version author. Returns the RIDs it created."""
    ds_root, ds_a, ds_b = _ds(1), _ds(2), _ds(3)
    consumer, author_a, author_b = _ex(1), _ex(2), _ex(3)

    ml.add_execution(author_a, description="author of A")
    ml.add_execution(author_b, description="author of B")
    ml.add_execution(
        consumer,
        description="consumes both",
        input_datasets=[
            StubDataset(ds_a, "a", "1.0.0", consumed_version="1.0.0"),
            StubDataset(ds_b, "b", "1.0.0", consumed_version="1.0.0"),
        ],
    )
    for ds, author in ((ds_a, author_a), (ds_b, author_b)):
        ml.add_dataset(ds, description="input", producer=None)
        ml.set_snapshot_available(ds, "1.0.0", True)
        ml.set_snapshot_version_rows(ds, "1.0.0", [_snapshot_row(ds, "1.0.0", author, "2025-01-01T00:00:00Z")])
    ml.add_dataset(ds_root, description="root", producer=consumer)
    return ds_root, ds_a, ds_b, consumer, author_a, author_b


def test_dataset_budget_stop_is_honest_and_emits_no_false_gaps():
    """Carried finding (b): a DATASET-budget stop reached through a real walk
    marks the traversal incomplete via ``cap_hit`` and emits NO false gaps —
    the refused (dataset, version) was reachable, not broken."""
    ml = FakeML()
    _, _, _, consumer, _, _ = _two_input_consumer(ml)

    engine, builder = _dataset_budget_walk(ml, consumer, dataset_budget=1)

    # One of the two consumed pins was walked; the other was refused.
    assert engine.datasets_visited == 1
    assert engine.cap_hit is True
    # traversal_complete is `not cap_hit` — provably False here.
    assert (not engine.cap_hit) is False
    # ...and NO false gap: nothing was left unexplained by the budget stop.
    assert [g for g in builder.gaps if g.kind == GapKind.unresolved_rid] == []
    assert [g for g in builder.gaps if g.kind == GapKind.version_unresolvable] == []
    assert [g for g in builder.gaps if g.kind == GapKind.snapshot_chain_break] == []


def test_dataset_budget_stop_distinguishes_traversal_complete_from_walked_complete():
    """``traversal_complete`` MUST be derived from ``cap_hit``, not from the
    engine's ``walked_complete`` flag.

    ``walked_complete`` describes the EXECUTION walk — it is the lineage
    result's field, and lineage never runs the dataset legs. A dataset-budget
    stop truncates the closure without truncating the execution walk, so the
    two flags genuinely diverge here.

    Mutation guard: rewiring ``traversal_complete = engine.flags["walked_complete"]``
    would report the traversal as COMPLETE despite a real budget truncation,
    and this test fails.
    """
    ml = FakeML()
    _, _, _, consumer, _, _ = _two_input_consumer(ml)

    engine, _builder = _dataset_budget_walk(ml, consumer, dataset_budget=1)

    # The dataset budget stopped a real expansion...
    assert engine.cap_hit is True
    # ...but no EXECUTION was truncated, and the execution-oriented flag is
    # untouched. Deriving traversal_complete from it would claim completeness.
    assert engine.truncated == set()
    assert engine.flags["walked_complete"] is True


def test_shared_author_of_two_datasets_does_not_self_truncate():
    """Regression (I-1): a single execution authoring the versions of TWO
    walked datasets — the common migration/backfill shape — must not be
    counted against its own budget slot twice.

    The second authorship sighting finds the author already QUEUED. Falling
    through to the budget arithmetic there counts the queued entry against
    itself, marking a fully-expanded execution as truncated and reporting a
    complete closure as capped.
    """
    ml = FakeML()
    ds_root, ds_a, ds_b = _ds(1), _ds(2), _ds(3)
    consumer, shared_author = _ex(1), _ex(2)

    ml.add_execution(shared_author, description="one migration, two datasets")
    ml.add_execution(
        consumer,
        description="consumes both",
        input_datasets=[
            StubDataset(ds_a, "a", "1.0.0", consumed_version="1.0.0"),
            StubDataset(ds_b, "b", "1.0.0", consumed_version="1.0.0"),
        ],
    )
    for ds in (ds_a, ds_b):
        ml.add_dataset(ds, description="input", producer=None)
        ml.set_snapshot_available(ds, "1.0.0", True)
        ml.set_snapshot_version_rows(ds, "1.0.0", [_snapshot_row(ds, "1.0.0", shared_author, "2025-01-01T00:00:00Z")])
    ml.add_dataset(ds_root, description="root", producer=consumer)

    # Exactly two executions exist and exactly two fit the budget: the walk
    # is complete, so nothing may be reported as truncated or capped.
    closure = ml.lookup_provenance(ds_root, max_executions=2)

    assert set(closure.executions) == {consumer, shared_author}
    assert closure.executions_visited == 2
    assert closure.cap_hit is False
    assert closure.traversal_complete is True
    assert _gaps_for(closure, GapKind.unresolved_rid) == []
    # Both datasets attributed the shared author, so it carries two arcs.
    assert {a.input_rid for a in _authorship_arcs(closure, shared_author)} == {ds_a, ds_b}


def test_enqueue_or_truncate_requeue_does_not_consume_a_second_slot():
    """Engine-level pin for the same defect: re-offering an ALREADY-QUEUED
    RID is a no-op dedup (min-depth), never a budget event."""
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder, WalkEngine

    engine: WalkEngine[str] = WalkEngine(FakeML(), ClosureBuilder(), max_executions=1, closure_mode=True)
    author = _ex(1)

    engine.enqueue_or_truncate(author, depth=2)
    assert engine.truncated == set()
    assert engine.cap_hit is False

    # The SAME rid offered again must dedup, not truncate itself.
    engine.enqueue_or_truncate(author, depth=1)
    assert engine.truncated == set()
    assert engine.cap_hit is False
    assert engine._queue == [(author, 1)]  # min-depth kept


def test_authorship_attributions_carry_resolved_execution_summaries():
    """Regression (I-2): ``VersionAttribution.execution`` must be POPULATED
    for authors the closure resolved.

    The field's contract is that None means "no author recorded, or the
    author could not be resolved" — so leaving it None for a resolved
    closure member makes consumers misread it as unresolvable. Resolution is
    batched: one ``_execution_summaries`` call per dataset-version
    expansion, never per row.
    """
    ml = FakeML()
    ds = _ds(1)
    author_1, author_2 = _ex(1), _ex(2)
    ml.add_execution(author_1, description="origin", workflow=StubWorkflow(workflow_rid=_wf(1), name="migrator"))
    ml.add_execution(author_2, description="bumped", workflow=StubWorkflow(workflow_rid=_wf(2), name="bumper"))

    rows = [
        _snapshot_row(ds, "0.1.0", author_1, "2025-01-01T00:00:00Z"),
        _snapshot_row(ds, "0.2.0", None, "2025-02-01T00:00:00Z"),
        _snapshot_row(ds, "0.3.0", author_2, "2025-03-01T00:00:00Z"),
    ]
    _dataset_root_with_snapshot_authors(ml, ds, "0.3.0", rows)
    ml.calls.clear()

    closure = ml.lookup_provenance(ds, version="0.3.0")

    authors = closure.datasets[ds].versions["0.3.0"].version_authors
    by_version = {va.version: va for va in authors}

    for version, rid in (("0.1.0", author_1), ("0.3.0", author_2)):
        attribution = by_version[version]
        assert attribution.execution_rid == rid
        assert attribution.execution is not None, f"{version} author resolved but carries no summary"
        assert attribution.execution.rid == rid
    # The author-less row keeps a None summary: there is nothing to resolve.
    assert by_version["0.2.0"].execution_rid is None
    assert by_version["0.2.0"].execution is None

    # Batched, not per-row. Two summary fetches happen in total: one from
    # ``_classify_rid`` building the ROOT's version_history (pre-existing,
    # unrelated to this leg) and exactly ONE from the authorship leg itself.
    # A per-row implementation would issue one per bounded row instead.
    fetches = [c for c in ml.calls if c[0] == "_execution_summaries"]
    assert len(fetches) == 2, f"expected one classify fetch + one leg fetch, got {len(fetches)}: {fetches}"
    # The leg's fetch asked for all three rows' authors in a single call
    # (the None is the author-less row, which _execution_summaries drops).
    leg_fetch = fetches[-1]
    assert set(leg_fetch[1][0]) == {author_1, None, author_2}


def test_authorship_unresolvable_author_keeps_none_summary():
    """An author RID that resolves to no row keeps ``execution=None`` — which
    is exactly what the field's "could not be resolved" contract means, and
    is distinguishable from "no author recorded" by ``execution_rid``."""
    ml = FakeML()
    ds, ghost = _ds(1), _ex(99)
    rows = [_snapshot_row(ds, "0.1.0", ghost, "2025-01-01T00:00:00Z")]
    _dataset_root_with_snapshot_authors(ml, ds, "0.1.0", rows)

    closure = ml.lookup_provenance(ds, version="0.1.0")

    attribution = closure.datasets[ds].versions["0.1.0"].version_authors[0]
    assert attribution.execution_rid == ghost
    assert attribution.execution is None


def test_authorship_author_refused_for_budget_is_truncated_not_unresolved():
    """Carried finding (a): an author the EXECUTION budget refuses to enqueue
    is perfectly resolvable, so the dangling-arc sweep must not report it as
    ``unresolved_rid`` — ``cap_hit`` is its explanation.

    Mutation guard: dropping the ``truncated`` bookkeeping on the declined
    enqueue makes the sweep emit a false ``unresolved_rid`` gap for the
    author, and this test fails.
    """
    ml = FakeML()
    ds_root, consumer, author = _ds(1), _ex(1), _ex(2)
    ds_input = _ds(2)

    ml.add_execution(author, description="authored the consumed version")
    ml.add_execution(
        consumer,
        description="consumer",
        input_datasets=[StubDataset(ds_input, "input", "1.0.0", consumed_version="1.0.0")],
    )
    ml.add_dataset(ds_input, description="input", producer=None)
    ml.set_snapshot_available(ds_input, "1.0.0", True)
    ml.set_snapshot_version_rows(ds_input, "1.0.0", [_snapshot_row(ds_input, "1.0.0", author, "2025-01-01T00:00:00Z")])
    ml.add_dataset(ds_root, description="root", producer=consumer)

    # Budget of one: the consumer fills it, so the author's authorship arc is
    # recorded but the author itself is never expanded.
    closure = ml.lookup_provenance(ds_root, max_executions=1)

    assert set(closure.executions) == {consumer}
    assert author not in closure.executions
    assert closure.cap_hit is True
    assert closure.traversal_complete is False
    # The arc against the un-expanded author must NOT become a false
    # "could not resolve this RID" gap.
    assert _gaps_for(closure, GapKind.unresolved_rid, author) == []
    assert _gaps_for(closure, GapKind.unresolved_rid) == []


def test_lookup_provenance_dataset_budget_stop_reports_traversal_incomplete():
    """End-to-end mutation guard for the same distinction: a closure whose
    DATASET budget is exhausted while the execution walk finishes cleanly
    must still report ``traversal_complete=False``.

    Rewiring ``traversal_complete = engine.flags["walked_complete"]`` makes
    this test fail — the execution walk here is complete, so that flag stays
    True while a real truncation went unreported.
    """
    ml = FakeML()
    ds_root, consumer = _ds(1), _ex(1)
    # The dataset budget is 4 * max_executions, so with max_executions=2 a
    # single execution consuming 9 pinned datasets exhausts the DATASET
    # budget (8) while never approaching the execution budget.
    inputs = [_ds(n) for n in range(10, 19 + 1)]
    for ds in inputs:
        ml.add_dataset(ds, description="input", producer=None)
        ml.set_snapshot_available(ds, "1.0.0", True)
        ml.set_snapshot_version_rows(ds, "1.0.0", [_snapshot_row(ds, "1.0.0", None, "2025-01-01T00:00:00Z")])
    ml.add_execution(
        consumer,
        description="consumes many pinned datasets",
        input_datasets=[StubDataset(ds, "input", "1.0.0", consumed_version="1.0.0") for ds in inputs],
    )
    ml.add_dataset(ds_root, description="root", producer=consumer)

    closure = ml.lookup_provenance(ds_root, max_executions=2)

    # The execution walk finished — only one execution was ever reachable.
    assert set(closure.executions) == {consumer}
    assert closure.executions_visited == 1
    # ...but the dataset budget bit, so the closure is provably partial.
    assert closure.datasets_visited == 8
    assert closure.cap_hit is True
    assert closure.traversal_complete is False
    # And the budget stop invented no gaps for the datasets it refused.
    assert _gaps_for(closure, GapKind.unresolved_rid) == []
    assert _gaps_for(closure, GapKind.snapshot_chain_break) == []


# ---------------------------------------------------------------------------
# Member-binding arc (§6.4) — snapshot-read, evidence-carrying.
# ---------------------------------------------------------------------------


def _binding_arcs(closure: ProvenanceClosure, rid: str):
    return [a for a in _arcs_of(closure, rid) if a.kind == ArcKind.member_binding]


def _binding_record(
    execution_rid: str | None, feature_name: str = "Annotation", element_type: str = "Image", value_count: int = 1
) -> FeatureProducerRecord:
    return FeatureProducerRecord(
        execution_rid=execution_rid,
        feature_name=feature_name,
        element_type=element_type,
        value_count=value_count,
    )


def _dataset_root_with_bindings(
    ml: FakeML,
    dataset_rid: str,
    walked_version: str,
    records: list[FeatureProducerRecord],
    diagnostics: list[BindingDiagnostic] | None = None,
    *,
    producer: str | None = None,
) -> None:
    """Script a Dataset root pinned at ``walked_version`` with an available
    strict snapshot and a scripted binding scan result."""
    ml.add_dataset(dataset_rid, description="root", producer=producer)
    ml.add_version_row(dataset_rid, walked_version, producer, rct="2025-01-01T00:00:00Z")
    ml.set_snapshot_available(dataset_rid, walked_version, True)
    ml.set_snapshot_version_rows(
        dataset_rid, walked_version, [_snapshot_row(dataset_rid, walked_version, producer, "2025-01-01T00:00:00Z")]
    )
    ml.set_binding_scan(dataset_rid, walked_version, records, diagnostics or [])


def test_binding_producer_enters_closure_with_evidence_and_is_expanded():
    """A binding record naming an execution enters the closure with a
    ``member_binding`` arc carrying the record as evidence, and the binding
    producer is itself expanded (its own consumed input's producer enters
    too)."""
    ml = FakeML()
    ds_root, ds_input = _ds(1), _ds(2)
    binder, upstream = _ex(1), _ex(2)

    ml.add_dataset(ds_input, description="input to the binder", producer=upstream)
    ml.set_versioned_producer(ds_input, "1.0.0", upstream)
    ml.add_execution(upstream, description="upstream producer")
    ml.add_execution(
        binder,
        description="bound feature values",
        input_datasets=[StubDataset(ds_input, "input", "1.0.0", consumed_version="1.0.0")],
    )
    record = _binding_record(binder)
    _dataset_root_with_bindings(ml, ds_root, "1.0.0", [record])

    closure = ml.lookup_provenance(ds_root, version="1.0.0")

    assert binder in closure.executions
    arcs = _binding_arcs(closure, binder)
    assert len(arcs) == 1
    assert arcs[0].input_rid == ds_root
    assert arcs[0].input_type == ArcInputType.dataset
    assert arcs[0].input_version == "1.0.0"
    assert arcs[0].consumed_by is None
    assert arcs[0].evidence == [record]

    # The binder is a full closure member: its own consumed input's producer
    # (upstream) is reached through the binder's expansion.
    assert upstream in closure.executions
    consumption = [a for a in _arcs_of(closure, upstream) if a.kind == ArcKind.consumption]
    assert [a.consumed_by for a in consumption] == [binder]


def test_binding_null_execution_emits_gap_no_arc():
    """A binding record with ``execution_rid=None`` becomes a
    ``null_binding_execution`` gap naming the feature/element; no arc is
    recorded for it."""
    ml = FakeML()
    ds_root = _ds(1)
    record = _binding_record(None, feature_name="Annotation", element_type="Image")
    _dataset_root_with_bindings(ml, ds_root, "1.0.0", [record])

    closure = ml.lookup_provenance(ds_root, version="1.0.0")

    gaps = _gaps_for(closure, GapKind.null_binding_execution, ds_root)
    assert len(gaps) == 1
    assert "Annotation" in gaps[0].detail
    assert "Image" in gaps[0].detail
    # The null-execution record produced NO member_binding arc anywhere in
    # the closure: there is no execution to attach one to, so the dataset it
    # was scanned on must not appear as any arc's ``input_rid``.
    binding_arcs = [
        arc for member in closure.executions.values() for arc in member.arcs if arc.kind == ArcKind.member_binding
    ]
    assert [arc for arc in binding_arcs if arc.input_rid == ds_root] == []


def test_binding_scan_diagnostic_emits_gap_while_surviving_records_still_arc():
    """A scripted ``BindingDiagnostic`` becomes a ``binding_scan_failed`` gap
    (degrade-with-honesty), while OTHER records from the same scan still
    produce arcs."""
    ml = FakeML()
    ds_root = _ds(1)
    binder = _ex(1)
    ml.add_execution(binder, description="bound some features despite partial failure")
    record = _binding_record(binder, feature_name="Label", element_type="Image")
    diagnostic = BindingDiagnostic(kind="ambiguous_hop", subject="Annotation", detail="ambiguous target link")
    _dataset_root_with_bindings(ml, ds_root, "1.0.0", [record], [diagnostic])

    closure = ml.lookup_provenance(ds_root, version="1.0.0")

    gaps = _gaps_for(closure, GapKind.binding_scan_failed, "Annotation")
    assert len(gaps) == 1
    assert "ambiguous_hop" in gaps[0].detail
    assert "ambiguous target link" in gaps[0].detail

    arcs = _binding_arcs(closure, binder)
    assert len(arcs) == 1
    assert arcs[0].evidence == [record]


def test_two_datasets_sharing_binding_execution_two_arcs_one_execution():
    """Two DIFFERENT walked datasets whose binding scans both name the same
    execution produce ONE ``ProvenanceExecution`` with TWO ``member_binding``
    arcs (different ``input_rid``)."""
    ml = FakeML()
    ds_root, ds_a, ds_b = _ds(1), _ds(2), _ds(3)
    consumer, shared_binder = _ex(1), _ex(2)

    ml.add_execution(shared_binder, description="binds features on both datasets")
    ml.add_execution(
        consumer,
        description="consumes both",
        input_datasets=[
            StubDataset(ds_a, "a", "1.0.0", consumed_version="1.0.0"),
            StubDataset(ds_b, "b", "1.0.0", consumed_version="1.0.0"),
        ],
    )
    for ds in (ds_a, ds_b):
        ml.add_dataset(ds, description="input", producer=None)
        ml.set_snapshot_available(ds, "1.0.0", True)
        ml.set_snapshot_version_rows(ds, "1.0.0", [_snapshot_row(ds, "1.0.0", None, "2025-01-01T00:00:00Z")])
        ml.set_binding_scan(ds, "1.0.0", [_binding_record(shared_binder)], [])
    ml.add_dataset(ds_root, description="root", producer=consumer)

    closure = ml.lookup_provenance(ds_root)

    assert set(closure.executions) >= {consumer, shared_binder}
    arcs = _binding_arcs(closure, shared_binder)
    assert len(arcs) == 2
    assert {a.input_rid for a in arcs} == {ds_a, ds_b}


def test_binding_evidence_merge_dedups_records_min_depth():
    """A single binding scan returning multiple records for the SAME
    execution produces ONE ``member_binding`` arc whose evidence carries
    every record from that scan.

    This does NOT exercise ``ClosureBuilder.record_arc``'s cross-call merge
    branches (equality-dedup of overlapping evidence, min-depth-on-
    rediscovery) — the binding scan is memoized per ``(dataset, version)``,
    so the walk can never offer the same arc identity to ``record_arc``
    twice. Those branches are pinned directly in
    ``TestClosureBuilderRecordArcMerge`` below."""
    ml = FakeML()
    ds_root, ds_shared = _ds(1), _ds(2)
    top, left, right, shared_binder = _ex(1), _ex(2), _ex(3), _ex(4)

    ml.add_execution(shared_binder, description="binder of the shared version")
    record_1 = _binding_record(shared_binder, feature_name="Annotation", element_type="Image", value_count=3)
    record_2 = _binding_record(shared_binder, feature_name="Label", element_type="Image", value_count=1)
    for consumer in (left, right):
        ml.add_execution(
            consumer,
            description=f"consumer {consumer}",
            input_datasets=[StubDataset(ds_shared, "shared", "1.0.0", consumed_version="1.0.0")],
        )
    ml.add_dataset(ds_shared, description="shared", producer=None)
    ml.set_snapshot_available(ds_shared, "1.0.0", True)
    ml.set_snapshot_version_rows(ds_shared, "1.0.0", [_snapshot_row(ds_shared, "1.0.0", None, "2025-01-01T00:00:00Z")])
    # NOTE: the scan is memoized per (dataset, version) — `expand_dataset`
    # runs the binding scan exactly ONCE for ds_shared@1.0.0 regardless of
    # how many consumers reach it, so left/right do NOT independently
    # rediscover this arc; there is only ever one `record_arc` call here.
    # This test therefore only pins that BOTH records from a single scan
    # become evidence on one arc — it does NOT exercise `record_arc`'s
    # cross-call merge branches (equality-dedup / min-depth), which are
    # structurally unreachable via the walk under memoization. Those
    # branches are pinned directly against `ClosureBuilder.record_arc` in
    # the `TestClosureBuilderRecordArcMerge` tests below.
    ml.set_binding_scan(ds_shared, "1.0.0", [record_1, record_2], [])
    ml.add_dataset(ds_root, description="root", producer=top)
    ml.add_execution(top, description="top")
    ml.set_member_producers(ds_root, {left, right})

    closure = ml.lookup_provenance(ds_root)

    arcs = _binding_arcs(closure, shared_binder)
    assert len(arcs) == 1
    assert sorted(arcs[0].evidence, key=lambda r: r.feature_name) == sorted(
        [record_1, record_2], key=lambda r: r.feature_name
    )
    # depth: left/right are root-seeded member-producers of ds_root (depth
    # 0), so their expansion's binding scan discovers shared_binder at
    # depth 0+1=1 via either seed; rediscovery must not raise it.
    assert arcs[0].depth == 1

    # And the binding scan itself ran exactly once for the shared pair.
    scans = [c for c in ml.calls if c[0] == "_find_feature_producers_impl" and c[1] == (ds_shared, "1.0.0")]
    assert len(scans) == 1


def test_binding_sentinel_execution_emits_gap_no_arc_not_enqueued():
    """A binding record attributed to the unknown-provenance sentinel is a
    ``sentinel_origin`` gap, never an arc, and the sentinel is not enqueued.

    The gap's detail must carry the BINDING LEG's own wording (naming the
    feature/element and the dataset@version) — not ``expand_execution``'s
    independent sentinel backstop, whose detail is generic ("provenance
    terminates at..."). Asserting the leg-specific wording is what makes
    this test fail if the leg's own guard (``_provenance_engine.py``,
    ``_apply_binding_scan``) were deleted and only the backstop caught
    the sentinel — without this assertion, a mutant that removes the guard
    is invisible: the backstop only fires once the sentinel is actually
    DEQUEUED, so the guard's real job is never consuming a queue slot for
    it in the first place (see the budget-sensitive variant below).
    """
    ml = FakeML()
    ds_root, sentinel = _ds(1), _ex(66)
    ml.add_execution(sentinel, description="unknown provenance")
    ml._sentinel_execution_rid_or_none = lambda: sentinel  # type: ignore[method-assign]
    record = _binding_record(sentinel, feature_name="Annotation", element_type="Image")
    _dataset_root_with_bindings(ml, ds_root, "1.0.0", [record])

    closure = ml.lookup_provenance(ds_root, version="1.0.0")

    assert sentinel not in closure.executions
    # Not a closure member, so it carries no arcs at all (the sentinel is
    # never enqueued).
    gaps = _gaps_for(closure, GapKind.sentinel_origin, sentinel)
    assert len(gaps) == 1
    detail = gaps[0].detail
    assert "Annotation" in detail
    assert "Image" in detail
    assert ds_root in detail
    assert "is bound by the unknown-provenance Execution sentinel" in detail
    # The detail names the DATASET but deliberately NOT the scanned version.
    # "this feature's values are bound by the sentinel" is a fact about the
    # dataset, not about which snaptime observed it; embedding the pin made
    # the ordinary monotone rescan emit a second, identical gap under a
    # second as-of label — the two-version-labels violation the rescan fix
    # exists to prevent. The as-of label lives on the ARCS.
    assert "@1.0.0" not in detail


def test_binding_sentinel_guard_frees_budget_for_the_real_binder():
    """Budget-sensitive proof that the leg's sentinel guard is load-bearing:
    a scan returning TWO records — one sentinel-attributed, one a real
    binder — with a budget of exactly 1 (enough for only ONE further
    execution beyond the root's own producer).

    If the guard is REMOVED, the sentinel would be offered to
    ``enqueue_or_truncate`` like any other author, consuming the single
    remaining budget slot ahead of the real binder (records are processed
    in scan order) — the mutant caps out with an EMPTY closure beyond the
    producer, ``cap_hit=True``, and the real binder never entered. With the
    guard in place, the sentinel is filtered out before it ever reaches
    ``enqueue_or_truncate``, so the real binder gets the slot: it enters
    the closure and ``cap_hit`` stays False.
    """
    ml = FakeML()
    ds_root, consumer, sentinel, real_binder = _ds(1), _ex(1), _ex(66), _ex(2)
    ml.add_execution(sentinel, description="unknown provenance")
    ml.add_execution(real_binder, description="real binder")
    ml._sentinel_execution_rid_or_none = lambda: sentinel  # type: ignore[method-assign]
    ml.add_execution(consumer, description="root producer")
    ml.add_dataset(ds_root, description="root", producer=consumer)
    ml.add_version_row(ds_root, "1.0.0", consumer, rct="2025-01-01T00:00:00Z")
    ml.set_snapshot_available(ds_root, "1.0.0", True)
    ml.set_snapshot_version_rows(ds_root, "1.0.0", [_snapshot_row(ds_root, "1.0.0", consumer, "2025-01-01T00:00:00Z")])
    # Sentinel record FIRST in scan order: a guard-deletion mutant would
    # offer it to enqueue_or_truncate before the real binder, consuming the
    # only remaining budget slot and starving the real binder out.
    ml.set_binding_scan(
        ds_root,
        "1.0.0",
        [_binding_record(sentinel), _binding_record(real_binder, feature_name="Label")],
        [],
    )

    # Budget of 2: the root's producer (consumer) fills one slot, leaving
    # exactly one slot for whichever binding record is offered first.
    closure = ml.lookup_provenance(ds_root, version="1.0.0", max_executions=2)

    assert sentinel not in closure.executions
    assert real_binder in closure.executions
    assert closure.cap_hit is False
    assert closure.traversal_complete is True


def test_authorship_sentinel_guard_frees_budget_for_the_real_author():
    """The AUTHORSHIP leg's sentinel guard is load-bearing for the same
    budget reason the binding leg's is (the clone of Task 12's
    budget-sensitive test for ``_expand_version_authorship``).

    The snapshot-scoped version history records TWO authors in order: the
    sentinel (the origin row) and then a real author. With a budget of
    exactly 2 — one slot spent on the root's own producer — only one further
    execution fits. If the leg's sentinel guard
    (``_provenance_engine.py::_expand_version_authorship``) were deleted,
    the sentinel would be offered to ``enqueue_or_truncate`` first (rows are
    processed in RCT order), consume the last slot, and starve the real
    author out: the mutant caps out with ``cap_hit=True`` and no real author
    in the closure. With the guard, the sentinel never reaches the queue and
    the real author gets the slot.
    """
    ml = FakeML()
    ds_root, consumer, sentinel, real_author = _ds(1), _ex(1), _ex(66), _ex(2)
    ml.add_execution(sentinel, description="unknown provenance")
    ml.add_execution(real_author, description="real version author")
    ml.add_execution(consumer, description="root producer")
    ml._sentinel_execution_rid_or_none = lambda: sentinel  # type: ignore[method-assign]

    ml.add_dataset(ds_root, description="root", producer=consumer)
    # The LIVE origin row seeds the walk (``_classify_rid`` reads row 0), so
    # the root's own producer fills the first budget slot.
    ml.add_version_row(ds_root, "0.2.0", consumer, rct="2025-02-01T00:00:00Z")
    ml.set_snapshot_available(ds_root, "0.2.0", True)
    # Sentinel FIRST in RCT order: a guard-deletion mutant offers it to
    # enqueue_or_truncate ahead of the real author.
    ml.set_snapshot_version_rows(
        ds_root,
        "0.2.0",
        [
            _snapshot_row(ds_root, "0.1.0", sentinel, "2025-01-01T00:00:00Z"),
            _snapshot_row(ds_root, "0.2.0", real_author, "2025-02-01T00:00:00Z"),
        ],
    )

    closure = ml.lookup_provenance(ds_root, version="0.2.0", max_executions=2)

    assert sentinel not in closure.executions
    assert real_author in closure.executions
    assert _authorship_arcs(closure, real_author)
    assert closure.cap_hit is False
    assert closure.traversal_complete is True


# ---------------------------------------------------------------------------
# Member-production arc (ruling 7) — the asset analogue of member_binding.
# ---------------------------------------------------------------------------


def _member_production_arcs(closure: ProvenanceClosure, rid: str):
    return [a for a in _arcs_of(closure, rid) if a.kind == ArcKind.member_production]


def test_mid_walk_member_producer_carries_member_production_arc():
    """A producer of a consumed dataset's MEMBERS, discovered mid-walk,
    carries a ``member_production`` arc naming that dataset and the version
    actually consumed (ruling 7).

    Before ruling 7 these executions entered the closure with EMPTY arcs —
    the walk expanded them (inherited from lineage's member-producer
    fallback) but the arc typology had no slot for the reason.
    """
    ml = FakeML()
    ds_root, ds_input = _ds(1), _ds(2)
    consumer, member_producer = _ex(1), _ex(2)

    ml.add_execution(member_producer, description="produced a member asset of the input")
    ml.add_execution(
        consumer,
        description="consumes the input",
        input_datasets=[StubDataset(ds_input, "input", "1.0.0", consumed_version="1.0.0")],
    )
    ml.add_dataset(ds_input, description="input", producer=None)
    ml.set_versioned_member_producers(ds_input, "1.0.0", {member_producer})
    ml.add_dataset(ds_root, description="root", producer=consumer)

    closure = ml.lookup_provenance(ds_root)

    assert member_producer in closure.executions
    arcs = _member_production_arcs(closure, member_producer)
    assert len(arcs) == 1
    assert arcs[0].input_rid == ds_input
    assert arcs[0].input_type == ArcInputType.dataset
    assert arcs[0].input_version == "1.0.0"
    assert arcs[0].consumed_by is None
    # The consumed pin, not live membership: a producer that only appears in
    # live member state must not be attributed to the walked version.
    assert ("_producers_of_dataset_members", (ds_input, "1.0.0")) in ml.calls


def test_unpinned_consumption_member_producer_arc_carries_no_version():
    """An unpinned consumption edge still yields a ``member_production`` arc,
    with ``input_version=None`` — the edge recorded no version to pin to
    (the same honesty the ``unpinned_input`` gap expresses)."""
    ml = FakeML()
    ds_root, ds_input = _ds(1), _ds(2)
    consumer, member_producer = _ex(1), _ex(2)

    ml.add_execution(member_producer, description="member producer")
    ml.add_execution(
        consumer,
        description="consumes unpinned",
        input_datasets=[StubDataset(ds_input, "input", "1.0.0", consumed_version=None)],
    )
    ml.add_dataset(ds_input, description="input", producer=None)
    ml.set_member_producers(ds_input, {member_producer})
    ml.add_dataset(ds_root, description="root", producer=consumer)

    closure = ml.lookup_provenance(ds_root)

    arcs = _member_production_arcs(closure, member_producer)
    assert len(arcs) == 1
    assert arcs[0].input_rid == ds_input
    assert arcs[0].input_version is None
    assert _gaps_for(closure, GapKind.unpinned_input, ds_input)


def test_root_member_fallback_seed_keeps_root_arc_not_member_production():
    """ROOT-path member-fallback seeds are the SEED, not a mid-walk
    discovery: they keep ``ArcKind.root`` at depth 0 (ruling 7 explicitly
    does not change root attribution)."""
    ml = FakeML()
    ds_root, member_producer = _ds(1), _ex(1)
    ml.add_execution(member_producer, description="produced a member of the root dataset")
    ml.add_dataset(ds_root, description="root", producer=None)
    ml.set_member_producers(ds_root, {member_producer})

    closure = ml.lookup_provenance(ds_root)

    arcs = _arcs_of(closure, member_producer)
    assert [a.kind for a in arcs] == [ArcKind.root]
    assert arcs[0].depth == 0
    assert _member_production_arcs(closure, member_producer) == []


def test_lineage_mode_records_no_member_production_arc():
    """Byte-compat guard: the leg is gated on ``ArcKind.member_production``
    being in the engine's arc set, which lineage's empty ``frozenset()``
    never contains — so the same scenario leaves the tree path untouched."""
    ml = FakeML()
    ds_root, ds_input = _ds(1), _ds(2)
    consumer, member_producer = _ex(1), _ex(2)

    ml.add_execution(member_producer, description="member producer")
    ml.add_execution(
        consumer,
        description="consumes the input",
        input_datasets=[StubDataset(ds_input, "input", "1.0.0", consumed_version="1.0.0")],
    )
    ml.add_dataset(ds_input, description="input", producer=None)
    ml.set_versioned_member_producers(ds_input, "1.0.0", {member_producer})
    ml.add_dataset(ds_root, description="root", producer=consumer)

    lineage = ml.lookup_lineage(ds_root)

    # The member producer is still WALKED (the inherited fallback) — ruling 7
    # only names the reason in closure mode; it changes no lineage bytes.
    assert lineage.executions_visited == 2


# ---------------------------------------------------------------------------
# Arcs-nonempty invariant (ruling 7's motivation): every execution in a
# closure carries at least one arc.
# ---------------------------------------------------------------------------


def assert_every_execution_has_an_arc(closure: ProvenanceClosure) -> None:
    """Assert the invariant ruling 7 restores.

    An execution in ``closure.executions`` with an EMPTY ``arcs`` list is a
    member for a reason the arc typology cannot name — exactly the hole
    ``member_production`` closed. Shared by the scenario sweep below so a
    future leg that expands executions without recording a reason fails
    here rather than shipping silently.
    """
    arcless = sorted(rid for rid, member in closure.executions.items() if not member.arcs)
    assert arcless == [], f"executions in the closure with no arc explaining their membership: {arcless}"


@pytest.mark.parametrize("kind", sorted(GapKind, key=str))
def test_arcs_nonempty_invariant_across_gap_scenarios(kind: GapKind):
    """Every execution in every scenario the suite builds carries at least
    one arc — swept across the whole ``_GAP_SCENARIOS`` registry, which is
    the suite's broadest set of distinct closure shapes."""
    assert_every_execution_has_an_arc(_GAP_SCENARIOS[kind]())


def test_arcs_nonempty_invariant_on_determinism_scenario():
    """The richest scenario in the suite (every arc kind, two versions of one
    dataset, a multi-producer asset, bindings) also satisfies the
    arcs-nonempty invariant."""
    ml, root, kwargs = _shuffled_determinism_scenario(reversed_order=False)
    assert_every_execution_has_an_arc(ml.lookup_provenance(root, **kwargs))


def test_arcs_nonempty_invariant_on_mid_walk_member_producer():
    """The scenario that PROVED the invariant broken before ruling 7."""
    ml = FakeML()
    ds_root, ds_input = _ds(1), _ds(2)
    consumer, member_producer = _ex(1), _ex(2)
    ml.add_execution(member_producer, description="member producer")
    ml.add_execution(
        consumer,
        description="consumes the input",
        input_datasets=[StubDataset(ds_input, "input", "1.0.0", consumed_version="1.0.0")],
    )
    ml.add_dataset(ds_input, description="input", producer=None)
    ml.set_versioned_member_producers(ds_input, "1.0.0", {member_producer})
    ml.add_dataset(ds_root, description="root", producer=consumer)

    assert_every_execution_has_an_arc(ml.lookup_provenance(ds_root))


# ---------------------------------------------------------------------------
# ClosureBuilder.record_arc — merge branches, pinned directly (I-2).
#
# The walk-level tests above cannot reach these branches: every dataset-side
# leg (authorship, bindings) runs its scan/read exactly ONCE per walked
# (dataset, version) — memoized by ``expand_dataset`` — so the SAME arc
# identity is never offered to ``record_arc`` twice by a real walk. The
# merge logic is still real production code (a rediscovery IS possible in
# principle, e.g. a future leg that isn't memoized, or two distinct legs
# converging on the same identity), so it is pinned here directly against
# the builder rather than left uncovered.
# ---------------------------------------------------------------------------


class TestClosureBuilderRecordArcMerge:
    """Direct unit tests for ``ClosureBuilder.record_arc``'s rediscovery
    merge branches: evidence dedup-by-equality and minimum-depth."""

    def _arc(self, builder, execution_rid: str):
        arcs = builder.arcs_for(execution_rid)
        assert len(arcs) == 1
        return arcs[0]

    def test_overlapping_evidence_merges_into_one_arc_deduped_by_equality(self):
        """Re-recording the SAME arc identity with evidence that partially
        overlaps the existing arc's evidence merges into one arc: the
        overlapping record is not duplicated, and the new-only record is
        appended."""
        from deriva_ml.core.mixins._provenance_engine import ClosureBuilder

        builder = ClosureBuilder()
        execution_rid = _ex(1)
        record_shared = _binding_record(execution_rid, feature_name="Annotation", element_type="Image")
        record_new = _binding_record(execution_rid, feature_name="Label", element_type="Image")

        builder.record_arc(
            execution_rid,
            kind=ArcKind.member_binding,
            depth=1,
            input_rid=_ds(1),
            input_type=ArcInputType.dataset,
            input_version="1.0.0",
            evidence=[record_shared],
        )
        builder.record_arc(
            execution_rid,
            kind=ArcKind.member_binding,
            depth=1,
            input_rid=_ds(1),
            input_type=ArcInputType.dataset,
            input_version="1.0.0",
            # A record equal to the existing one, plus a genuinely new one.
            evidence=[record_shared.model_copy(), record_new],
        )

        arc = self._arc(builder, execution_rid)
        # Equality-dedup: the shared record appears exactly once, not twice.
        assert arc.evidence.count(record_shared) == 1
        assert record_new in arc.evidence
        assert len(arc.evidence) == 2

    def test_rediscovery_at_shallower_depth_lowers_recorded_depth(self):
        """A rediscovery of the same identity at a SHALLOWER depth lowers
        the arc's recorded depth."""
        from deriva_ml.core.mixins._provenance_engine import ClosureBuilder

        builder = ClosureBuilder()
        execution_rid = _ex(1)
        record = _binding_record(execution_rid)

        builder.record_arc(
            execution_rid,
            kind=ArcKind.member_binding,
            depth=3,
            input_rid=_ds(1),
            input_type=ArcInputType.dataset,
            input_version="1.0.0",
            evidence=[record],
        )
        builder.record_arc(
            execution_rid,
            kind=ArcKind.member_binding,
            depth=1,
            input_rid=_ds(1),
            input_type=ArcInputType.dataset,
            input_version="1.0.0",
            evidence=[record],
        )

        assert self._arc(builder, execution_rid).depth == 1

    def test_rediscovery_at_deeper_depth_keeps_the_minimum(self):
        """A rediscovery of the same identity at a DEEPER depth does NOT
        raise the arc's already-recorded (shallower) depth."""
        from deriva_ml.core.mixins._provenance_engine import ClosureBuilder

        builder = ClosureBuilder()
        execution_rid = _ex(1)
        record = _binding_record(execution_rid)

        builder.record_arc(
            execution_rid,
            kind=ArcKind.member_binding,
            depth=1,
            input_rid=_ds(1),
            input_type=ArcInputType.dataset,
            input_version="1.0.0",
            evidence=[record],
        )
        builder.record_arc(
            execution_rid,
            kind=ArcKind.member_binding,
            depth=3,
            input_rid=_ds(1),
            input_type=ArcInputType.dataset,
            input_version="1.0.0",
            evidence=[record],
        )

        assert self._arc(builder, execution_rid).depth == 1


def test_binding_snapshot_unavailable_no_scan_call_no_second_gap():
    """A dataset whose strict snapshot is unavailable never reaches the
    binding scan at all: NO ``_find_feature_producers_impl`` call, and the
    chain-break gap already emitted by the authorship leg is the only gap —
    no second, binding-specific gap duplicates it."""
    ml = FakeML()
    ds, binder = _ds(1), _ex(1)
    ml.add_execution(binder, description="would-be binder")
    ml.add_dataset(ds, description="root", producer=None)
    ml.add_version_row(ds, "0.1.0", None, rct="2025-01-01T00:00:00Z")
    ml.set_snapshot_available(ds, "0.1.0", False)
    # Scripted, but must never be read without a resolvable snapshot.
    ml.set_binding_scan(ds, "0.1.0", [_binding_record(binder)], [])
    ml.calls.clear()

    closure = ml.lookup_provenance(ds, version="0.1.0")

    chain_break_gaps = _gaps_for(closure, GapKind.snapshot_chain_break, ds)
    assert len(chain_break_gaps) == 1
    assert not [c for c in ml.calls if c[0] == "_find_feature_producers_impl"]
    assert binder not in closure.executions
    # Not a closure member, so it carries no arcs at all.


def test_binding_discovered_execution_refused_for_budget_is_truncated_not_unresolved():
    """A binding-discovered execution the EXECUTION budget refuses to
    enqueue lands in ``engine.truncated`` — never a false ``unresolved_rid``
    gap; ``cap_hit`` is the explanation."""
    ml = FakeML()
    ds_root, consumer, binder = _ds(1), _ex(1), _ex(2)

    ml.add_execution(binder, description="binder refused for budget")
    ml.add_execution(consumer, description="consumer")
    ml.add_dataset(ds_root, description="root", producer=consumer)
    ml.add_version_row(ds_root, "0.1.0", consumer, rct="2025-01-01T00:00:00Z")
    ml.set_snapshot_available(ds_root, "0.1.0", True)
    ml.set_snapshot_version_rows(ds_root, "0.1.0", [_snapshot_row(ds_root, "0.1.0", consumer, "2025-01-01T00:00:00Z")])
    ml.set_binding_scan(ds_root, "0.1.0", [_binding_record(binder)], [])

    # Budget of one: the consumer fills it, so the binder's arc is recorded
    # but the binder itself is never expanded.
    closure = ml.lookup_provenance(ds_root, version="0.1.0", max_executions=1)

    assert set(closure.executions) == {consumer}
    assert binder not in closure.executions
    assert closure.cap_hit is True
    assert closure.traversal_complete is False
    assert _gaps_for(closure, GapKind.unresolved_rid, binder) == []
    assert _gaps_for(closure, GapKind.unresolved_rid) == []


# ---------------------------------------------------------------------------
# Containment is NOT provenance (ruling 8, #389).
#
# The closure is execution-mediated: consumed inputs, version authors,
# binding writers, and their recursive inputs. ``Dataset_Dataset``
# containment is structure — redundant under proper capture (a split
# execution's consumption arc already records the parent, version-pinned
# and causally), forbidden as legacy compensation (ruling 2), and
# directionally unreliable (a collection dataset inverts the edge).
# ``list_dataset_parents`` remains the structural query.
# ---------------------------------------------------------------------------


def _facts(closure: ProvenanceClosure, dataset_rid: str, version: str):
    return closure.datasets[dataset_rid].versions[version]


def _walkable_dataset(
    ml: FakeML,
    dataset_rid: str,
    version: str,
    *,
    author: str | None = None,
) -> None:
    """Script one dataset version the closure's dataset legs can walk."""
    ml.add_dataset(dataset_rid, description=f"dataset {dataset_rid}", producer=None)
    ml.add_version_row(dataset_rid, version, author, rct="2025-01-01T00:00:00Z")
    ml.set_snapshot_available(dataset_rid, version, True)
    ml.set_snapshot_version_rows(
        dataset_rid, version, [_snapshot_row(dataset_rid, version, author, "2025-01-01T00:00:00Z")]
    )


def test_containment_parents_are_not_walked():
    """The negative half of ruling 8: a walked dataset whose
    ``Dataset_Dataset`` parent exists in the catalog does NOT pull that
    parent into the closure, makes no parent-related seam call, and reports
    no gap about it.

    The parent here is a fully walkable dataset with its own author — under
    the old ancestry leg both the parent version and that author would have
    become closure members. Neither may appear now: nothing *caused* the
    child from the parent as far as the schema records, only *contains* it.
    """
    ml = FakeML()
    child, parent = _ds(1), _ds(2)
    child_author, parent_author = _ex(1), _ex(2)
    ml.add_execution(child_author, description="authored the child version")
    ml.add_execution(parent_author, description="authored the parent version")

    _walkable_dataset(ml, child, "1.0.0", author=child_author)
    _walkable_dataset(ml, parent, "0.1.0", author=parent_author)
    # The containment edge exists in the catalog...
    ml.set_dataset_parents(child, [parent])
    ml.calls.clear()

    closure = ml.lookup_provenance(child, version="1.0.0")

    # ...and the closure ignores it entirely.
    assert parent not in closure.datasets
    assert parent_author not in closure.executions
    assert not [g for g in closure.gaps if g.subject_rid == parent]
    assert not [g for g in closure.gaps if g.subject_rid == parent_author]

    # No parent-shaped seam was consulted at all — not even to read and
    # discard the rows. Containment simply is not on the walk's path.
    assert not [c for c in ml.calls if c[0] == "Dataset.list_dataset_parents"]

    # The child's own legs still ran normally.
    assert child_author in closure.executions
    assert _facts(closure, child, "1.0.0").origin_recorded is True


def test_split_parent_enters_through_the_split_executions_consumption_arc():
    """The positive half of ruling 8: the parent is not lost — it arrives
    through the execution that actually made the child.

    ``split_exec`` CONSUMED ``parent@0.1.0`` and authored ``child@1.0.0``.
    Walking ``child@1.0.0`` finds ``split_exec`` on the authorship arc,
    expands it, and its consumption arc brings ``parent@0.1.0`` into the
    closure — version-pinned by the ``Dataset_Execution`` row, exactly as
    ruling 8's redundancy argument claims. No containment edge is needed
    or consulted.
    """
    ml = FakeML()
    child, parent = _ds(1), _ds(2)
    split_exec, parent_author = _ex(1), _ex(2)

    ml.add_execution(parent_author, description="authored the parent version")
    ml.add_execution(
        split_exec,
        description="split execution: consumed the parent, authored the child",
        input_datasets=[StubDataset(parent, "parent", "0.1.0", consumed_version="0.1.0")],
    )

    _walkable_dataset(ml, child, "1.0.0", author=split_exec)
    _walkable_dataset(ml, parent, "0.1.0", author=parent_author)
    # Containment ALSO exists here — and is still irrelevant to the answer.
    ml.set_dataset_parents(child, [parent])

    closure = ml.lookup_provenance(child, version="1.0.0")

    # The split execution is in via version_authorship on the child...
    assert split_exec in closure.executions
    authorship = _authorship_arcs(closure, split_exec)
    assert [(a.input_rid, a.input_version) for a in authorship] == [(child, "1.0.0")]

    # ...and the parent is in via that execution's CONSUMPTION arc, pinned
    # to the version the Dataset_Execution row recorded.
    assert parent in closure.datasets
    assert "0.1.0" in closure.datasets[parent].versions

    # The parent's own author rides in on the parent version's authorship
    # leg, which only ran because the consumption arc walked there.
    assert parent_author in closure.executions
    parent_arcs = _authorship_arcs(closure, parent_author)
    assert [(a.input_rid, a.input_version) for a in parent_arcs] == [(parent, "0.1.0")]

    # Not vacuous: the containment edge is scripted and was never read.
    assert not [c for c in ml.calls if c[0] == "Dataset.list_dataset_parents"]


# ---------------------------------------------------------------------------
# Ruling 9 (#391) — binding evidence is monotone across dataset versions, so
# the binding scan runs ONCE PER DATASET, at the MAXIMUM walked snaptime.
#
# Dataset semantics guarantee that a newer version only ADDS feature values.
# The bindings visible at an older walked pin's snaptime are therefore a
# subset of those at any newer walked pin's snaptime, so per-(dataset,
# version) scans are redundant: the newest-walked scan subsumes every older
# one. Evidence is reported "as of" that snapshot, and every
# ``member_binding`` arc carries the SCANNED version label — older pins get
# no separate binding arcs of their own.
#
# The authorship leg is unaffected: it stays per walked pin (it is bounded
# BY the pin, not monotone in it) and is cheap.
# ---------------------------------------------------------------------------


def _binding_scan_calls(ml: FakeML, dataset_rid: str | None = None):
    """Every ``_find_feature_producers_impl`` call the harness recorded."""
    return [
        c
        for c in ml.calls
        if c[0] == "_find_feature_producers_impl" and (dataset_rid is None or c[1][0] == dataset_rid)
    ]


def _two_pin_consumers(ml: FakeML, dataset_rid: str, older: str, newer: str) -> tuple[str, str]:
    """Script two executions consuming the SAME dataset at two pins.

    Both pins are walkable (resolvable strict snapshot, snapshot-scoped
    version rows); the live version history records ``older`` before
    ``newer`` in RCT order, which is what makes ``newer`` the maximum.
    """
    older_consumer, newer_consumer = _ex(31), _ex(32)
    for consumer, pin in ((older_consumer, older), (newer_consumer, newer)):
        ml.add_execution(
            consumer,
            description=f"consumer of {dataset_rid}@{pin}",
            input_datasets=[StubDataset(dataset_rid, "shared", pin, consumed_version=pin)],
        )
    ml.add_dataset(dataset_rid, description="shared input", producer=None)
    ml.add_version_row(dataset_rid, older, None, rct="2025-01-01T00:00:00Z")
    ml.add_version_row(dataset_rid, newer, None, rct="2025-06-01T00:00:00Z")
    for pin in (older, newer):
        ml.set_snapshot_available(dataset_rid, pin, True)
        ml.set_snapshot_version_rows(dataset_rid, pin, [_snapshot_row(dataset_rid, pin, None, "2025-01-01T00:00:00Z")])
    return older_consumer, newer_consumer


def test_two_walked_pins_scan_once_at_the_maximum_snaptime():
    """A dataset walked at two pins runs exactly ONE binding scan, at the
    newer pin — the max-snaptime view (ruling 9)."""
    ml = FakeML()
    ds_root, ds_shared = _ds(1), _ds(2)
    binder, top = _ex(1), _ex(2)

    ml.add_execution(binder, description="bound feature values")
    older_consumer, newer_consumer = _two_pin_consumers(ml, ds_shared, "0.1.0", "0.2.0")
    # Both pins have scripted scans; only the newer one may ever be read.
    ml.set_binding_scan(ds_shared, "0.1.0", [_binding_record(binder, feature_name="Stale")], [])
    ml.set_binding_scan(ds_shared, "0.2.0", [_binding_record(binder, feature_name="Annotation")], [])

    ml.add_execution(top, description="top")
    ml.add_dataset(ds_root, description="root", producer=top)
    ml.set_member_producers(ds_root, {older_consumer, newer_consumer})

    closure = ml.lookup_provenance(ds_root)

    scans = _binding_scan_calls(ml, ds_shared)
    assert len(scans) == 1
    assert scans[0][1] == (ds_shared, "0.2.0")

    # Both pins are still walked closure members (the authorship leg ran on
    # each) — only the BINDING scan collapsed.
    assert set(closure.datasets[ds_shared].versions) == {"0.1.0", "0.2.0"}

    # The arc carries the SCANNED version, and there is exactly one.
    arcs = _binding_arcs(closure, binder)
    assert [(a.input_rid, a.input_version) for a in arcs] == [(ds_shared, "0.2.0")]
    assert [r.feature_name for r in arcs[0].evidence] == ["Annotation"]


def test_older_pin_gets_no_separate_binding_arc():
    """The as-of semantics: an older walked pin contributes no binding arc
    of its own, even when it has its own scripted scan result naming a
    DIFFERENT execution.

    Under the pre-ruling-9 per-pin behavior ``stale_binder`` would be a
    closure member. Ruling 9 says the newest-walked scan is the
    authoritative view of this dataset's bindings for this closure.
    """
    ml = FakeML()
    ds_root, ds_shared = _ds(1), _ds(2)
    current_binder, stale_binder, top = _ex(1), _ex(3), _ex(2)

    ml.add_execution(current_binder, description="binder visible at the newer pin")
    ml.add_execution(stale_binder, description="only in the older pin's scripted scan")
    older_consumer, newer_consumer = _two_pin_consumers(ml, ds_shared, "0.1.0", "0.2.0")
    ml.set_binding_scan(ds_shared, "0.1.0", [_binding_record(stale_binder)], [])
    ml.set_binding_scan(ds_shared, "0.2.0", [_binding_record(current_binder)], [])

    ml.add_execution(top, description="top")
    ml.add_dataset(ds_root, description="root", producer=top)
    ml.set_member_producers(ds_root, {older_consumer, newer_consumer})

    closure = ml.lookup_provenance(ds_root)

    assert current_binder in closure.executions
    assert stale_binder not in closure.executions
    assert [a.input_version for a in _binding_arcs(closure, current_binder)] == ["0.2.0"]


def test_max_snaptime_scan_finds_what_two_scans_would_under_monotone_data():
    """Under genuinely monotone data — the newer scan's records are a
    SUPERSET of the older scan's — the one max-snaptime scan discovers
    exactly the executions two per-pin scans would have."""
    ml = FakeML()
    ds_root, ds_shared = _ds(1), _ds(2)
    early_binder, late_binder, top = _ex(1), _ex(3), _ex(2)

    ml.add_execution(early_binder, description="bound values before the older pin")
    ml.add_execution(late_binder, description="bound values between the two pins")
    older_consumer, newer_consumer = _two_pin_consumers(ml, ds_shared, "0.1.0", "0.2.0")
    early = _binding_record(early_binder, feature_name="Annotation")
    late = _binding_record(late_binder, feature_name="Label")
    ml.set_binding_scan(ds_shared, "0.1.0", [early], [])
    # Monotone: everything the older snaptime saw, plus what came after.
    ml.set_binding_scan(ds_shared, "0.2.0", [early, late], [])

    ml.add_execution(top, description="top")
    ml.add_dataset(ds_root, description="root", producer=top)
    ml.set_member_producers(ds_root, {older_consumer, newer_consumer})

    closure = ml.lookup_provenance(ds_root)

    assert {early_binder, late_binder} <= set(closure.executions)
    assert len(_binding_scan_calls(ml, ds_shared)) == 1
    for binder in (early_binder, late_binder):
        assert [a.input_version for a in _binding_arcs(closure, binder)] == ["0.2.0"]


def test_deferred_scan_discovering_a_new_dataset_runs_a_further_round():
    """A binding scan can discover an execution that consumes a dataset
    nothing else walked — so scanning must run in ROUNDS until no pending
    scan is left, not once at the end of a single drain."""
    ml = FakeML()
    ds_root, ds_second = _ds(1), _ds(2)
    binder, second_binder = _ex(1), _ex(2)

    # The root's binder consumes a SECOND dataset, whose own binding scan
    # names another execution. That second scan can only happen in a
    # later round.
    ml.add_execution(
        binder,
        description="binder that also consumes a second dataset",
        input_datasets=[StubDataset(ds_second, "second", "1.0.0", consumed_version="1.0.0")],
    )
    ml.add_execution(second_binder, description="binder of the second dataset")
    _walkable_dataset(ml, ds_second, "1.0.0")
    ml.set_binding_scan(ds_second, "1.0.0", [_binding_record(second_binder, feature_name="Label")], [])
    _dataset_root_with_bindings(ml, ds_root, "1.0.0", [_binding_record(binder)])

    closure = ml.lookup_provenance(ds_root, version="1.0.0")

    assert {binder, second_binder} <= set(closure.executions)
    assert [a.input_version for a in _binding_arcs(closure, second_binder)] == ["1.0.0"]
    assert len(_binding_scan_calls(ml, ds_second)) == 1


def test_deferred_scan_gaps_carry_the_scanned_version_context():
    """``null_binding_execution`` and ``binding_scan_failed`` gaps from a
    deferred, deduped scan still land — attributed to the scanned version."""
    ml = FakeML()
    ds_root = _ds(1)
    diagnostic = BindingDiagnostic(kind="ambiguous_hop", subject="Annotation", detail="ambiguous target link")
    _dataset_root_with_bindings(
        ml,
        ds_root,
        "1.0.0",
        [_binding_record(None, feature_name="Annotation", element_type="Image")],
        [diagnostic],
    )

    closure = ml.lookup_provenance(ds_root, version="1.0.0")

    null_gaps = _gaps_for(closure, GapKind.null_binding_execution, ds_root)
    assert len(null_gaps) == 1
    assert "Annotation" in null_gaps[0].detail
    scan_gaps = _gaps_for(closure, GapKind.binding_scan_failed, "Annotation")
    assert len(scan_gaps) == 1
    assert "ambiguous_hop" in scan_gaps[0].detail


# ---------------------------------------------------------------------------
# #391 C3 — the per-dataset scans in a round are independent, so they run on
# a bounded worker pool. Every RESULT is applied to the (single-threaded)
# ClosureBuilder afterwards, in sorted dataset order, so the closure stays
# byte-deterministic regardless of which scan finished first.
# ---------------------------------------------------------------------------


def test_parallel_round_applies_every_scans_result():
    """Three datasets scanned in one round: all three results are applied,
    each binder entering with an arc naming its own dataset."""
    ml = FakeML()
    ds_root = _ds(1)
    inputs = [_ds(n) for n in (10, 11, 12)]
    binders = [_ex(n) for n in (10, 11, 12)]
    consumer = _ex(1)

    for binder in binders:
        ml.add_execution(binder, description=f"binder {binder}")
    ml.add_execution(
        consumer,
        description="consumer of three inputs",
        input_datasets=[StubDataset(d, f"input {d}", "1.0.0", consumed_version="1.0.0") for d in inputs],
    )
    for dataset_rid, binder in zip(inputs, binders, strict=True):
        _walkable_dataset(ml, dataset_rid, "1.0.0")
        ml.set_binding_scan(dataset_rid, "1.0.0", [_binding_record(binder)], [])
    ml.add_dataset(ds_root, description="root", producer=consumer)

    closure = ml.lookup_provenance(ds_root)

    assert set(binders) <= set(closure.executions)
    for dataset_rid, binder in zip(inputs, binders, strict=True):
        arcs = _binding_arcs(closure, binder)
        assert [(a.input_rid, a.input_version) for a in arcs] == [(dataset_rid, "1.0.0")]
    # Each dataset scanned exactly once, whichever order the pool ran them.
    for dataset_rid in inputs:
        assert len(_binding_scan_calls(ml, dataset_rid)) == 1


def test_parallel_round_result_is_order_independent():
    """A scan that finishes LAST must not change the closure: the same
    scenario with the workers' completion order inverted (by making the
    lexicographically-first dataset the slow one) is byte-identical."""
    import time

    def build(slow_dataset_index: int):
        ml = FakeML()
        ds_root = _ds(1)
        inputs = [_ds(n) for n in (10, 11, 12)]
        binders = [_ex(n) for n in (10, 11, 12)]
        consumer = _ex(1)
        for binder in binders:
            ml.add_execution(binder, description=f"binder {binder}")
        ml.add_execution(
            consumer,
            description="consumer",
            input_datasets=[StubDataset(d, f"input {d}", "1.0.0", consumed_version="1.0.0") for d in inputs],
        )
        for dataset_rid, binder in zip(inputs, binders, strict=True):
            _walkable_dataset(ml, dataset_rid, "1.0.0")
            ml.set_binding_scan(dataset_rid, "1.0.0", [_binding_record(binder)], [])
        ml.add_dataset(ds_root, description="root", producer=consumer)

        slow = inputs[slow_dataset_index]
        base = ml._find_feature_producers_impl

        def delayed(dataset_rid, version=None):
            if dataset_rid == slow:
                time.sleep(0.05)
            return base(dataset_rid, version)

        ml._find_feature_producers_impl = delayed  # type: ignore[method-assign]
        return ml, ds_root

    ml_a, root_a = build(0)
    ml_b, root_b = build(2)
    dump_a = canonical(ml_a.lookup_provenance(root_a).model_dump(mode="json"))
    dump_b = canonical(ml_b.lookup_provenance(root_b).model_dump(mode="json"))

    assert dump_a == dump_b
    # Not vacuous: the scenario really did produce binding arcs.
    assert any(
        arc.kind == ArcKind.member_binding
        for member in ml_a.lookup_provenance(root_a).executions.values()
        for arc in member.arcs
    )


def test_scan_failure_in_one_worker_does_not_lose_the_others():
    """One dataset's scan raising must not abort the round: the other
    datasets' results are still applied, and the failure is an honest
    ``binding_scan_failed`` gap rather than a crash out of the walk."""
    ml = FakeML()
    ds_root = _ds(1)
    good, bad = _ds(10), _ds(11)
    binder, consumer = _ex(10), _ex(1)

    ml.add_execution(binder, description="binder of the good dataset")
    ml.add_execution(
        consumer,
        description="consumer",
        input_datasets=[StubDataset(d, f"input {d}", "1.0.0", consumed_version="1.0.0") for d in (good, bad)],
    )
    for dataset_rid in (good, bad):
        _walkable_dataset(ml, dataset_rid, "1.0.0")
    ml.set_binding_scan(good, "1.0.0", [_binding_record(binder)], [])
    ml.add_dataset(ds_root, description="root", producer=consumer)

    base = ml._find_feature_producers_impl

    def exploding(dataset_rid, version=None):
        if dataset_rid == bad:
            raise RuntimeError("scan exploded")
        return base(dataset_rid, version)

    ml._find_feature_producers_impl = exploding  # type: ignore[method-assign]

    closure = ml.lookup_provenance(ds_root)

    assert binder in closure.executions
    assert [a.input_rid for a in _binding_arcs(closure, binder)] == [good]
    failures = _gaps_for(closure, GapKind.binding_scan_failed, bad)
    assert len(failures) == 1
    assert "scan exploded" in failures[0].detail


# ---------------------------------------------------------------------------
# #391 C4 — public arc gating. ``arcs=`` exposes the engine's existing gate
# so a caller can take a fast STRUCTURAL pass, skipping the expensive
# snapshot-dependent legs. ``None`` (the default) keeps every leg on.
# ---------------------------------------------------------------------------


def _arc_gating_scenario() -> tuple[FakeML, str, str, str]:
    """Root dataset consumed by an execution, with a binder on its input."""
    ml = FakeML()
    ds_root, ds_input = _ds(1), _ds(2)
    consumer, binder, author = _ex(1), _ex(2), _ex(3)

    ml.add_execution(binder, description="binder")
    ml.add_execution(author, description="author of the input version")
    ml.add_execution(
        consumer,
        description="consumer",
        input_datasets=[StubDataset(ds_input, "input", "1.0.0", consumed_version="1.0.0")],
    )
    _walkable_dataset(ml, ds_input, "1.0.0", author=author)
    ml.set_binding_scan(ds_input, "1.0.0", [_binding_record(binder)], [])
    ml.add_dataset(ds_root, description="root", producer=consumer)
    return ml, ds_root, binder, author


def test_arcs_none_is_the_full_walk():
    """The default keeps every leg: both the binder and the version author
    are closure members."""
    ml, ds_root, binder, author = _arc_gating_scenario()

    closure = ml.lookup_provenance(ds_root)

    assert {binder, author} <= set(closure.executions)


def test_arcs_excluding_member_binding_runs_no_binding_scan():
    """Gating ``member_binding`` off provably skips the binding scan
    entirely — the expensive leg — while the structural result stands."""
    ml, ds_root, binder, author = _arc_gating_scenario()
    structural = frozenset(
        {
            ArcKind.consumption,
            ArcKind.version_authorship,
            ArcKind.member_production,
        }
    )

    closure = ml.lookup_provenance(ds_root, arcs=structural)

    assert not _binding_scan_calls(ml)
    assert binder not in closure.executions
    # The structural legs still ran.
    assert author in closure.executions
    assert _authorship_arcs(closure, author)
    assert closure.traversal_complete is True


def test_arcs_root_is_always_included_even_when_omitted():
    """``ArcKind.root`` is implicit: a caller that lists only the legs it
    wants still gets the root arc, so the seed is never left unexplained."""
    ml, ds_root, _binder, _author = _arc_gating_scenario()

    closure = ml.lookup_provenance(ds_root, arcs=frozenset({ArcKind.consumption}))

    root_arcs = [arc for member in closure.executions.values() for arc in member.arcs if arc.kind == ArcKind.root]
    assert root_arcs
    assert all(arc.depth == 0 for arc in root_arcs)


def test_arcs_excluding_consumption_is_allowed_and_narrows_the_walk():
    """Consumption may be excluded: the closure is then the root plus the
    requested legs only. Documented, not forbidden."""
    ml, ds_root, _binder, _author = _arc_gating_scenario()

    closure = ml.lookup_provenance(ds_root, arcs=frozenset({ArcKind.version_authorship}))

    # The root's producer is still the seed (root arc), but nothing is
    # reached THROUGH a consumption edge.
    consumption_arcs = [
        arc for member in closure.executions.values() for arc in member.arcs if arc.kind == ArcKind.consumption
    ]
    assert consumption_arcs == []
    assert closure.traversal_complete is True


def test_arcs_rejects_an_unknown_member():
    """Validation happens at the call boundary, via the enum."""
    ml, ds_root, _binder, _author = _arc_gating_scenario()

    with pytest.raises(ValidationError):
        ml.lookup_provenance(ds_root, arcs=frozenset({"not_an_arc_kind"}))


def test_multi_version_discovery_still_charges_the_dataset_budget():
    """The dataset budget stays meaningful without ancestry: several
    (dataset, version) pairs still arise from execution-mediated discovery,
    so a small budget still stops the walk honestly.

    Here one execution consumes four distinct dataset versions. With
    ``max_executions=1`` the internal budget is 4 pairs; the root pin takes
    one, leaving three consumed pins walkable and the fourth refused.
    """
    ml = FakeML()
    ds_root, consumer = _ds(1), _ex(1)
    inputs = [_ds(n) for n in range(10, 14)]

    ml.add_execution(
        consumer,
        description="consumer of four pinned inputs",
        input_datasets=[StubDataset(d, f"input {d}", "0.1.0", consumed_version="0.1.0") for d in inputs],
    )
    for d in inputs:
        _walkable_dataset(ml, d, "0.1.0")
    _walkable_dataset(ml, ds_root, "1.0.0")
    # Re-point the root at its producer (``_walkable_dataset`` registers it
    # producer-less) so the consumer is reached and its four pins walked.
    ml.add_dataset(ds_root, description="root", producer=consumer)
    ml.add_version_row(ds_root, "1.0.0", consumer, rct="2025-01-01T00:00:00Z")
    ml.set_snapshot_available(ds_root, "1.0.0", True)
    ml.set_snapshot_version_rows(ds_root, "1.0.0", [_snapshot_row(ds_root, "1.0.0", consumer, "2025-01-01T00:00:00Z")])

    closure = ml.lookup_provenance(ds_root, version="1.0.0", max_executions=1)

    assert closure.cap_hit is True
    assert closure.traversal_complete is False
    assert closure.datasets_visited == 4
    # An honest stop, not a false "could not resolve".
    assert _gaps_for(closure, GapKind.unresolved_rid) == []


# ---------------------------------------------------------------------------
# Gap-coverage checklist (Task 14) — every GapKind member must be reachable.
#
# Each builder below is a minimal, self-contained scenario dedicated to
# producing ONE GapKind (some incidentally produce a second — noted where it
# happens). This is a coverage floor, not a re-test of any single gap's
# detailed shape; the shape assertions live with each gap's dedicated test
# above. A GapKind with no builder here (or whose builder's closure doesn't
# actually carry that kind) fails the parametrized test below by name, so a
# future GapKind addition can't silently ship without suite coverage.
# ---------------------------------------------------------------------------


def _gap_scenario_sentinel_origin() -> ProvenanceClosure:
    ml = FakeML()
    ds_root, ds_in, consumer, sentinel = _ds(1), _ds(2), _ex(1), _ex(66)
    ml.add_execution(sentinel, description="unknown provenance")
    ml.add_dataset(ds_in, description="input", producer=sentinel)
    ml.set_versioned_producer(ds_in, "1.0.0", sentinel)
    ml.add_execution(consumer, description="consumer", input_datasets=[StubDataset(ds_in, consumed_version="1.0.0")])
    ml.add_dataset(ds_root, producer=consumer)
    ml._sentinel_execution_rid_or_none = lambda: sentinel  # type: ignore[method-assign]
    return ml.lookup_provenance(ds_root)


def _gap_scenario_origin_unrecorded() -> ProvenanceClosure:
    ml = FakeML()
    ds, later = _ds(1), _ex(1)
    ml.add_execution(later, description="later toucher")
    rows = [
        _snapshot_row(ds, "0.1.0", None, "2025-01-01T00:00:00Z"),
        _snapshot_row(ds, "0.2.0", later, "2025-02-01T00:00:00Z"),
    ]
    _dataset_root_with_snapshot_authors(ml, ds, "0.2.0", rows)
    return ml.lookup_provenance(ds, version="0.2.0")


def _gap_scenario_null_binding_execution() -> ProvenanceClosure:
    ml = FakeML()
    ds_root = _ds(1)
    record = _binding_record(None, feature_name="Annotation", element_type="Image")
    _dataset_root_with_bindings(ml, ds_root, "1.0.0", [record])
    return ml.lookup_provenance(ds_root, version="1.0.0")


def _gap_scenario_no_workflow() -> ProvenanceClosure:
    ml = FakeML()
    exa, ds_root = _ex(1), _ds(1)
    ml.add_execution(exa, description="no workflow", workflow=None)
    ml.add_dataset(ds_root, producer=exa)
    return ml.lookup_provenance(ds_root)


def _gap_scenario_snapshot_chain_break() -> ProvenanceClosure:
    ml = FakeML()
    ds, author = _ds(1), _ex(1)
    ml.add_execution(author, description="author")
    ml.add_dataset(ds, description="root", producer=None)
    ml.add_version_row(ds, "0.1.0", author, rct="2025-01-01T00:00:00Z")
    ml.set_snapshot_available(ds, "0.1.0", False)
    ml.set_snapshot_version_rows(ds, "0.1.0", [_snapshot_row(ds, "0.1.0", author, "2025-01-01T00:00:00Z")])
    return ml.lookup_provenance(ds, version="0.1.0")


def _gap_scenario_unpinned_input() -> ProvenanceClosure:
    ml = FakeML()
    ds_root, ds_unpinned, consumer = _ds(1), _ds(2), _ex(1)
    ml.add_dataset(ds_unpinned, description="unpinned input", producer=None)
    ml.add_execution(
        consumer,
        description="consumer",
        input_datasets=[StubDataset(ds_unpinned, "unpinned input", "1.0.0", consumed_version=None)],
    )
    ml.add_dataset(ds_root, producer=consumer)
    return ml.lookup_provenance(ds_root)


def _gap_scenario_version_unresolvable() -> ProvenanceClosure:
    ml = FakeML()
    ds, other = _ds(1), _ex(1)
    ml.add_execution(other, description="author of some other version")
    ml.add_dataset(ds, description="root", producer=None)
    ml.add_version_row(ds, "0.2.0", other, rct="2025-02-01T00:00:00Z")
    ml.set_snapshot_available(ds, "0.2.0", True)
    ml.set_snapshot_version_rows(ds, "0.2.0", [_snapshot_row(ds, "0.1.0", other, "2025-01-01T00:00:00Z")])
    return ml.lookup_provenance(ds, version="0.2.0")


def _gap_scenario_no_version_author() -> ProvenanceClosure:
    ml = FakeML()
    ds, later = _ds(1), _ex(1)
    ml.add_execution(later, description="later toucher")
    rows = [
        _snapshot_row(ds, "0.1.0", None, "2025-01-01T00:00:00Z"),
        _snapshot_row(ds, "0.2.0", later, "2025-02-01T00:00:00Z"),
    ]
    _dataset_root_with_snapshot_authors(ml, ds, "0.2.0", rows)
    return ml.lookup_provenance(ds, version="0.2.0")


def _gap_scenario_no_asset_producer() -> ProvenanceClosure:
    ml = FakeML()
    asset = _as(1)
    ml.add_asset(asset, "Execution_Asset", filename="orphan.csv", producers=[])
    return ml.lookup_provenance(asset)


def _gap_scenario_multiple_asset_producers() -> ProvenanceClosure:
    ml = FakeML()
    asset, prod_a, prod_b = _as(1), _ex(1), _ex(2)
    ml.add_asset(asset, "Execution_Asset", filename="w.pt", producers=[prod_b, prod_a])
    ml.add_execution(prod_a, description="a")
    ml.add_execution(prod_b, description="b")
    return ml.lookup_provenance(asset)


def _gap_scenario_unresolved_rid() -> ProvenanceClosure:
    ml = FakeML()
    ds_root, ds_in, good, ghost = _ds(1), _ds(2), _ex(1), _ex(99)
    ml.add_dataset(ds_in, description="input", producer=ghost)
    ml.set_versioned_producer(ds_in, "1.0.0", ghost)
    ml.add_execution(good, description="good", input_datasets=[StubDataset(ds_in, consumed_version="1.0.0")])
    ml.add_dataset(ds_root, producer=good)
    return ml.lookup_provenance(ds_root)


def _gap_scenario_binding_scan_failed() -> ProvenanceClosure:
    ml = FakeML()
    ds_root = _ds(1)
    binder = _ex(1)
    ml.add_execution(binder, description="bound some features despite partial failure")
    record = _binding_record(binder, feature_name="Label", element_type="Image")
    diagnostic = BindingDiagnostic(kind="ambiguous_hop", subject="Annotation", detail="ambiguous target link")
    _dataset_root_with_bindings(ml, ds_root, "1.0.0", [record], [diagnostic])
    return ml.lookup_provenance(ds_root, version="1.0.0")


# One builder per GapKind member; the coverage test fails naming any member
# with no builder here, or whose builder's closure doesn't actually carry it.
_GAP_SCENARIOS: dict[GapKind, "callable[[], ProvenanceClosure]"] = {
    GapKind.sentinel_origin: _gap_scenario_sentinel_origin,
    GapKind.origin_unrecorded: _gap_scenario_origin_unrecorded,
    GapKind.null_binding_execution: _gap_scenario_null_binding_execution,
    GapKind.no_workflow: _gap_scenario_no_workflow,
    GapKind.snapshot_chain_break: _gap_scenario_snapshot_chain_break,
    GapKind.unpinned_input: _gap_scenario_unpinned_input,
    GapKind.version_unresolvable: _gap_scenario_version_unresolvable,
    GapKind.no_version_author: _gap_scenario_no_version_author,
    GapKind.no_asset_producer: _gap_scenario_no_asset_producer,
    GapKind.multiple_asset_producers: _gap_scenario_multiple_asset_producers,
    GapKind.unresolved_rid: _gap_scenario_unresolved_rid,
    GapKind.binding_scan_failed: _gap_scenario_binding_scan_failed,
}


@pytest.mark.parametrize("kind", sorted(GapKind, key=str))
def test_every_gap_kind_is_producible_by_the_suite(kind: GapKind):
    """Every one of the 12 ``GapKind`` members must be reachable by at least
    one scenario in this file. A member with no entry in ``_GAP_SCENARIOS``
    (or whose scenario's closure doesn't actually carry it) fails by name —
    a hole in the suite, not a hole in the engine."""
    assert kind in _GAP_SCENARIOS, f"GapKind.{kind.name} has no coverage scenario in this suite"
    closure = _GAP_SCENARIOS[kind]()
    kinds_produced = {g.kind for g in closure.gaps}
    assert kind in kinds_produced, (
        f"GapKind.{kind.name}'s dedicated scenario produced gaps {sorted(k.value for k in kinds_produced)}, "
        f"but not {kind.name} itself"
    )


def test_gap_scenarios_cover_every_gap_kind_member():
    """Belt-and-suspenders: the registry itself must have exactly the 12
    members, so adding a 13th ``GapKind`` without a builder fails loudly
    even if a parametrize ID gets skipped by a test-selection filter."""
    assert set(_GAP_SCENARIOS) == set(GapKind)


# ---------------------------------------------------------------------------
# Serialization.
# ---------------------------------------------------------------------------


def test_closure_round_trips_through_model_dump():
    import json

    ml = FakeML()
    ds_root, exa = _ds(1), _ex(1)
    ml.add_execution(exa, description="make", workflow=StubWorkflow(workflow_rid=_wf(1), name="w"))
    ml.add_dataset(ds_root, producer=exa)

    closure = ml.lookup_provenance(ds_root)
    dumped = closure.model_dump(mode="json")

    assert isinstance(json.dumps(dumped), str)
    assert ProvenanceClosure.model_validate(dumped) == closure


def test_public_exports_from_execution_package():
    """The provenance names mirror the lineage export block in
    ``deriva_ml.execution.__init__`` (Task 14 deliverable)."""
    from deriva_ml.execution import (  # noqa: F401
        ArcInputType,
        ArcKind,
        DatasetVersionFacts,
        GapKind,
        ProvenanceArc,
        ProvenanceAsset,
        ProvenanceClosure,
        ProvenanceDataset,
        ProvenanceExecution,
        ProvenanceGap,
        RootType,
    )


# ---------------------------------------------------------------------------
# Determinism (Task 14) — shuffled insertion order produces byte-identical
# output.
# ---------------------------------------------------------------------------


def _shuffled_determinism_scenario(*, reversed_order: bool):
    """Build one rich scenario twice: forward and with every insertion order
    reversed, including a dataset walked at TWO distinct versions — once as
    ``root_producer``'s consumed input (``ds_shared@0.2.0``) and once as the
    consumed input of ``ds_root``'s own version author's upstream
    (``ds_shared@0.5.0``, reached through ``later_consumer``'s consumption
    arc).

    Returns ``(ml, root_rid, kwargs)`` so ``canonical`` can compare the two
    runs' ``model_dump()`` byte-for-byte regardless of which order things were constructed in.
    """
    ml = FakeML()

    ds_shared = _ds(1)  # walked at TWO versions below.
    ds_root = _ds(2)
    asset = _as(1)

    author_early, author_late = _ex(1), _ex(2)
    prod_a, prod_b = _ex(4), _ex(5)
    root_producer = _ex(6)
    binder = _ex(7)
    later_consumer = _ex(8)

    authors = (author_early, author_late) if not reversed_order else (author_late, author_early)
    for author in authors:
        ml.add_execution(author, description=f"authored by {author}")

    # ds_shared walked at "0.2.0" (root_producer's consumed input) AND at
    # "0.5.0" (later_consumer's consumed input) — two distinct versions of
    # the SAME dataset RID entering the closure, exercising
    # ProvenanceDataset.versions' per-version-label sort.
    ml.add_dataset(ds_shared, description="shared", producer=None)
    version_rows = [
        ("0.2.0", author_early, "2025-01-01T00:00:00Z"),
        ("0.5.0", author_late, "2025-02-01T00:00:00Z"),
    ]
    for version, author, rct in reversed(version_rows) if reversed_order else version_rows:
        ml.add_version_row(ds_shared, version, author, rct=rct)
    ml.set_snapshot_available(ds_shared, "0.2.0", True)
    ml.set_snapshot_available(ds_shared, "0.5.0", True)
    ml.set_snapshot_version_rows(
        ds_shared, "0.2.0", [_snapshot_row(ds_shared, "0.2.0", author_early, "2025-01-01T00:00:00Z")]
    )
    ml.set_snapshot_version_rows(
        ds_shared,
        "0.5.0",
        [
            _snapshot_row(ds_shared, "0.2.0", author_early, "2025-01-01T00:00:00Z"),
            _snapshot_row(ds_shared, "0.5.0", author_late, "2025-02-01T00:00:00Z"),
        ],
    )
    ml.set_versioned_producer(ds_shared, "0.2.0", author_early)

    # A multi-producer asset (order shuffled between runs) consumed by the
    # root producer.
    producer_pair = (prod_b, prod_a) if not reversed_order else (prod_a, prod_b)
    ml.add_asset(asset, "Execution_Asset", filename="w.pt", producers=list(producer_pair))
    for prod in (prod_a, prod_b):
        ml.add_execution(prod, description=f"producer {prod}")

    # root_producer consumes BOTH the multi-producer asset AND ds_shared at
    # its earlier version.
    ml.add_execution(
        root_producer,
        description="root producer",
        input_assets=[StubAsset(asset, "w.pt", "Execution_Asset")],
        input_datasets=[StubDataset(ds_shared, "shared", "0.2.0", consumed_version="0.2.0")],
    )

    # A binding leg on the root pin, so an arc's `evidence` list also gets
    # exercised under reversed construction.
    ml.add_execution(binder, description="binder")
    records = [
        _binding_record(binder, feature_name="Label", element_type="Image"),
        _binding_record(binder, feature_name="Annotation", element_type="Study"),
    ]
    if reversed_order:
        records = list(reversed(records))

    # A second consumer reaching ds_shared at its LATER version, discovered
    # as a member-producer of ds_root. This is what puts two distinct
    # versions of one dataset in the closure now that containment is not
    # walked (ruling 8, #389) — execution-mediated, as the ruling requires.
    ml.add_execution(
        later_consumer,
        description="later consumer",
        input_datasets=[StubDataset(ds_shared, "shared", "0.5.0", consumed_version="0.5.0")],
    )

    ml.add_dataset(ds_root, description="root", producer=root_producer)
    ml.set_member_producers(ds_root, {later_consumer})
    ml.add_version_row(ds_root, "1.0.0", root_producer, rct="2025-03-01T00:00:00Z")
    ml.set_snapshot_available(ds_root, "1.0.0", True)
    ml.set_snapshot_version_rows(
        ds_root, "1.0.0", [_snapshot_row(ds_root, "1.0.0", root_producer, "2025-03-01T00:00:00Z")]
    )
    ml.set_binding_scan(ds_root, "1.0.0", records, [])

    return ml, ds_root, {"version": "1.0.0"}


def test_shuffled_insertion_order_yields_byte_identical_closure():
    """The same scenario built with every insertion order reversed —
    including the shared dataset walked at TWO versions inserted in
    reverse — produces byte-identical ``model_dump()`` output. This is
    ``ClosureBuilder.finalize()``'s determinism contract (spec §4)."""
    ml_forward, root_forward, kwargs_forward = _shuffled_determinism_scenario(reversed_order=False)
    ml_reversed, root_reversed, kwargs_reversed = _shuffled_determinism_scenario(reversed_order=True)

    closure_forward = ml_forward.lookup_provenance(root_forward, **kwargs_forward)
    closure_reversed = ml_reversed.lookup_provenance(root_reversed, **kwargs_reversed)

    got_forward = canonical(closure_forward.model_dump(mode="json"))
    got_reversed = canonical(closure_reversed.model_dump(mode="json"))

    assert got_forward == got_reversed
    # Not a vacuous comparison: the scenario actually produced non-trivial
    # content in every collection finalize() sorts.
    ds_shared_rid = _ds(1)
    assert set(closure_forward.datasets[ds_shared_rid].versions) == {"0.2.0", "0.5.0"}
    assert len(closure_forward.assets[_as(1)].producers) == 2
    binding_arcs = [a for e in closure_forward.executions.values() for a in e.arcs if a.kind == ArcKind.member_binding]
    assert any(len(a.evidence) >= 1 for a in binding_arcs)


# ---------------------------------------------------------------------------
# Codex review fixes.
# ---------------------------------------------------------------------------


def test_pinned_root_attribution_is_snapshot_faithful_not_live():
    """P1-1: for a version-pinned Dataset root whose strict snapshot
    resolves, ``root.producing_execution`` and ``root.version_history`` come
    from the SNAPSHOT rows, not the live ones.

    ``_classify_rid`` derives both from the live ``Dataset_Version`` rows. If
    an old row's ``Execution`` was rewritten after the pin, the live-derived
    author would leak into a pinned closure's root attribution — and
    ``version_history`` would expose live rows the pin must not see.
    """
    ml = FakeML()
    ds = _ds(1)
    snapshot_origin, live_rewrite = _ex(1), _ex(2)
    ml.add_execution(snapshot_origin, description="origin as recorded at the snapshot")
    ml.add_execution(live_rewrite, description="rewritten author, live only")

    # Live history names the rewrite AND carries a later row the pin predates.
    live_rows = [
        _snapshot_row(ds, "1.0.0", live_rewrite, "2025-01-01T00:00:00Z"),
        _snapshot_row(ds, "2.0.0", live_rewrite, "2025-06-01T00:00:00Z"),
    ]
    snapshot_rows = [_snapshot_row(ds, "1.0.0", snapshot_origin, "2025-01-01T00:00:00Z")]
    _dataset_root_with_snapshot_authors(ml, ds, "1.0.0", snapshot_rows, live_rows=live_rows)

    closure = ml.lookup_provenance(ds, version="1.0.0")

    # The root's attribution is the SNAPSHOT's.
    assert closure.root.producing_execution is not None
    assert closure.root.producing_execution.rid == snapshot_origin
    assert [va.execution_rid for va in closure.root.version_history] == [snapshot_origin]
    assert closure.root.origin_recorded is True

    # The live rewrite contributes no ATTRIBUTION: it authors nothing in the
    # root's history and holds no version_authorship arc. (It still carries a
    # root arc — it was the live-derived seed the walk started from, which is
    # an honest record of why the walk began there, not an authorship claim.)
    assert snapshot_origin in closure.executions
    assert not [a for a in _arcs_of(closure, live_rewrite) if a.kind == ArcKind.version_authorship]
    assert len(_authorship_arcs(closure, snapshot_origin)) == 1

    # And the walked version's facts agree with the root descriptor.
    facts = closure.datasets[ds].versions["1.0.0"]
    assert [va.execution_rid for va in facts.version_authors] == [snapshot_origin]


def test_unpinned_root_keeps_live_derived_attribution():
    """P1-1 boundary: an unpinned/latest root keeps the live-derived
    descriptor — the snapshot rebuild applies only to a resolved pin."""
    ml = FakeML()
    ds, origin = _ds(1), _ex(1)
    ml.add_execution(origin, description="origin")
    ml.add_dataset(ds, description="root", producer=origin)
    ml.add_version_row(ds, "1.0.0", origin, rct="2025-01-01T00:00:00Z")
    # Deliberately NO snapshot scripted: the strict resolve fails, so the
    # live descriptor must stand (the chain-break gap reports the hole).

    closure = ml.lookup_provenance(ds)

    assert closure.root.producing_execution is not None
    assert closure.root.producing_execution.rid == origin
    assert [va.execution_rid for va in closure.root.version_history] == [origin]
    assert _gaps_for(closure, GapKind.snapshot_chain_break, ds)


def test_root_member_scan_failure_is_a_gap_not_a_crash():
    """P1-2: an unreadable snapshot escaping the ROOT member scan degrades to
    a ``snapshot_chain_break`` gap; the closure still returns."""
    ml = FakeML()
    ds, origin = _ds(1), _ex(1)
    ml.add_execution(origin, description="origin")
    ml.add_dataset(ds, description="root", producer=origin)
    ml.add_version_row(ds, "1.0.0", origin, rct="2025-01-01T00:00:00Z", snapshot="snap")
    ml.set_snapshot_version_rows(ds, "1.0.0", [_snapshot_row(ds, "1.0.0", origin, "2025-01-01T00:00:00Z")])

    def _boom(dataset_rid, version=None):
        ml.calls.append(("_producers_of_dataset_members", (dataset_rid, version)))
        raise KeyError("Dataset_Image")

    ml._producers_of_dataset_members = _boom  # type: ignore[method-assign]

    closure = ml.lookup_provenance(ds, version="1.0.0")

    scan_gaps = [g for g in _gaps_for(closure, GapKind.snapshot_chain_break, ds) if "member-producer scan" in g.detail]
    assert scan_gaps, f"expected a member-scan gap, got {[(g.kind, g.detail) for g in closure.gaps]}"
    # The walk still ran: the origin author is in the closure.
    assert origin in closure.executions


def test_midwalk_member_scan_failure_is_a_gap_not_a_crash():
    """P1-2: the same degrade applies to the ENGINE's mid-walk member scan of
    a consumed dataset, which also goes through the non-strict snapshot."""
    ml = FakeML()
    ds_root, ds_consumed = _ds(1), _ds(2)
    consumer, origin = _ex(1), _ex(2)

    ml.add_dataset(ds_consumed, description="consumed", producer=origin)
    ml.add_execution(origin, description="origin of the consumed dataset")
    ml.add_execution(
        consumer,
        description="consumer",
        input_datasets=[StubDataset(ds_consumed, "consumed", "1.0.0", consumed_version="1.0.0")],
    )
    ml.add_dataset(ds_root, description="root", producer=consumer)
    ml.add_version_row(ds_root, "1.0.0", consumer, rct="2025-01-01T00:00:00Z", snapshot="snap")
    ml.set_snapshot_version_rows(ds_root, "1.0.0", [_snapshot_row(ds_root, "1.0.0", consumer, "2025-01-01T00:00:00Z")])

    real_scan = ml._producers_of_dataset_members

    def _boom_on_consumed(dataset_rid, version=None):
        if dataset_rid == ds_consumed:
            ml.calls.append(("_producers_of_dataset_members", (dataset_rid, version)))
            raise KeyError("Image_Execution")
        return real_scan(dataset_rid, version=version)

    ml._producers_of_dataset_members = _boom_on_consumed  # type: ignore[method-assign]

    closure = ml.lookup_provenance(ds_root, version="1.0.0")

    scan_gaps = [
        g for g in _gaps_for(closure, GapKind.snapshot_chain_break, ds_consumed) if "member-producer scan" in g.detail
    ]
    assert scan_gaps, f"expected a mid-walk member-scan gap, got {[(g.kind, g.detail) for g in closure.gaps]}"
    # The walk continued past the failing scan.
    assert consumer in closure.executions


def test_member_scan_snapshot_unavailable_is_a_gap():
    """P1-2: ``SnapshotUnavailable`` from the member scan degrades the same
    way the raw errors do."""
    ml = FakeML()
    ds, origin = _ds(1), _ex(1)
    ml.add_execution(origin, description="origin")
    ml.add_dataset(ds, description="root", producer=origin)
    ml.add_version_row(ds, "1.0.0", origin, rct="2025-01-01T00:00:00Z", snapshot="snap")
    ml.set_snapshot_version_rows(ds, "1.0.0", [_snapshot_row(ds, "1.0.0", origin, "2025-01-01T00:00:00Z")])

    def _unavailable(dataset_rid, version=None):
        raise SnapshotUnavailable("snapshot was garbage-collected")

    ml._producers_of_dataset_members = _unavailable  # type: ignore[method-assign]

    closure = ml.lookup_provenance(ds, version="1.0.0")

    assert [g for g in _gaps_for(closure, GapKind.snapshot_chain_break, ds) if "member-producer scan" in g.detail]
    assert origin in closure.executions


def test_asset_root_closure_carries_producing_execution():
    """P2-1: ``closure.root.producing_execution`` is filled for a non-Dataset
    root, matching the shared ``RootDescriptor`` contract lookup_lineage
    already honors."""
    ml = FakeML()
    asset, producer = _as(1), _ex(1)
    ml.add_execution(producer, description="the producing execution")
    ml.add_asset(asset, "Execution_Asset", filename="model.pt", producer=producer)

    closure = ml.lookup_provenance(asset)

    assert closure.root.producing_execution is not None
    assert closure.root.producing_execution.rid == producer
    assert closure.root.producing_execution.description == "the producing execution"


def test_execution_root_closure_carries_producing_execution():
    """P2-1: the same copy-back for an Execution root."""
    ml = FakeML()
    execution = _ex(1)
    ml.add_execution(execution, description="the root execution")

    closure = ml.lookup_provenance(execution)

    assert closure.root.producing_execution is not None
    assert closure.root.producing_execution.rid == execution


class _FkeySet(list):
    """Minimal stand-in for the model's ``other_fkeys`` set.

    ``_producers_of_dataset_members`` calls ``.pop()`` on it; a real ``set``
    cannot hold ``SimpleNamespace`` stubs (unhashable), and a list's ``pop()``
    has the same "take one" meaning here because these stubs carry exactly one
    foreign key.
    """


def test_versioned_member_scan_uses_the_snapshot_bound_model():
    """P2-2 (#385 discipline): in versioned mode, the Dataset association
    topology and the asset classification come from the SNAPSHOT-bound
    model handle, not the live one.

    Asserted by identity: the live model classifies the member table as an
    asset and the snapshot model does not. If discovery consulted the live
    model, the scan would join a table the snapshot's data path cannot serve.
    """
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from deriva_ml.core.mixins.execution import ExecutionMixin

    member_table = SimpleNamespace(name="Image", schema=SimpleNamespace(name="domain"))
    membership_table = SimpleNamespace(name="Dataset_Image", schema=SimpleNamespace(name="domain"))
    other_fkey = SimpleNamespace(
        pk_table=member_table,
        foreign_key_columns=[SimpleNamespace(name="Image")],
        referenced_columns=[SimpleNamespace(name="RID")],
    )
    # other_fkeys is a set on the real model; _FkeySet gives the one
    # operation the scan uses (pop()) without needing hashable stubs.
    assoc = SimpleNamespace(table=membership_table, other_fkeys=_FkeySet([other_fkey]))

    live_dataset_table = SimpleNamespace(find_associations=lambda: [])
    snapshot_dataset_table = SimpleNamespace(find_associations=lambda: [assoc])

    live_model = MagicMock(name="live_model")
    live_model.is_asset = lambda table: True
    snapshot_model = MagicMock(name="snapshot_model")
    snapshot_model.is_asset = lambda table: True

    seen: dict = {}

    ml = ExecutionMixin.__new__(ExecutionMixin)
    ml.model = live_model

    snapshot_source = SimpleNamespace(
        pathBuilder=lambda: "<snapshot-pb>",
        model=snapshot_model,
        lookup_dataset=lambda rid: SimpleNamespace(_dataset_table=snapshot_dataset_table),
    )
    dataset_rid = _ds(1)
    live_dataset = SimpleNamespace(
        dataset_rid=dataset_rid,
        _dataset_table=live_dataset_table,
        _version_snapshot_catalog=lambda version: snapshot_source,
    )
    ml.lookup_dataset = lambda rid: live_dataset  # type: ignore[method-assign]

    def _capture(snapshot_pb, mt, member, link_col, target_col, ds_rid, model=None):
        seen["model"] = model
        seen["snapshot_pb"] = snapshot_pb
        seen["member"] = member
        return {_ex(1)}

    ml._distinct_member_output_producers = _capture  # type: ignore[method-assign]

    producers = ml._producers_of_dataset_members(dataset_rid, version="1.0.0")

    assert producers == {_ex(1)}
    # The association walk came from the SNAPSHOT dataset table (the live one
    # yields no associations at all, so a live walk would have found nothing).
    assert seen["member"] is member_table
    # And the model handed to the data query is the snapshot's, by identity.
    assert seen["model"] is snapshot_model
    assert seen["model"] is not live_model
    assert seen["snapshot_pb"] == "<snapshot-pb>"


def test_unversioned_member_scan_uses_the_live_model():
    """P2-2 boundary: the unversioned path still discovers against the live
    model — snapshot-binding applies to versioned reads only."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from deriva_ml.core.mixins.execution import ExecutionMixin

    member_table = SimpleNamespace(name="Image", schema=SimpleNamespace(name="domain"))
    membership_table = SimpleNamespace(name="Dataset_Image", schema=SimpleNamespace(name="domain"))
    other_fkey = SimpleNamespace(
        pk_table=member_table,
        foreign_key_columns=[SimpleNamespace(name="Image")],
        referenced_columns=[SimpleNamespace(name="RID")],
    )
    # other_fkeys is a set on the real model; _FkeySet gives the one
    # operation the scan uses (pop()) without needing hashable stubs.
    assoc = SimpleNamespace(table=membership_table, other_fkeys=_FkeySet([other_fkey]))

    live_model = MagicMock(name="live_model")
    live_model.is_asset = lambda table: True

    seen: dict = {}

    ml = ExecutionMixin.__new__(ExecutionMixin)
    ml.model = live_model

    dataset_rid = _ds(1)
    live_dataset = SimpleNamespace(
        dataset_rid=dataset_rid,
        _dataset_table=SimpleNamespace(find_associations=lambda: [assoc]),
        _version_snapshot_catalog=lambda version: SimpleNamespace(pathBuilder=lambda: "<live-pb>"),
    )
    ml.lookup_dataset = lambda rid: live_dataset  # type: ignore[method-assign]

    def _capture(snapshot_pb, mt, member, link_col, target_col, ds_rid, model=None):
        seen["model"] = model
        return set()

    ml._distinct_member_output_producers = _capture  # type: ignore[method-assign]

    ml._producers_of_dataset_members(dataset_rid)

    assert seen["model"] is live_model


# ---------------------------------------------------------------------------
# Parallel frontier expansion (#391b).
#
# The change under test restructured the CLOSURE walk's read side: a
# frontier of queued executions has its catalog reads fetched CONCURRENTLY
# (asyncio.gather under a Semaphore, the existing sync mixin seams offloaded
# via run_in_executor onto per-worker catalog handles), while every piece of
# engine and builder mutation stays single-threaded and in queue order.
#
# The whole point is that NOTHING observable changed, so these tests are all
# equivalence pins: same closure, same bytes, same cap honesty. Lineage is
# untouched by construction (the prefetch is closure-mode only) and its
# goldens are what pin that.
# ---------------------------------------------------------------------------


def _multi_level_chain_scenario() -> tuple[FakeML, str, list[str]]:
    """Build a chain deep and WIDE enough to produce multi-entry frontiers.

    ``ds_root`` has four member-producing executions; each consumes its own
    dataset, whose producer consumes a shared upstream dataset. That gives a
    frontier of four at one level and a converging diamond below it — so a
    round genuinely has several independent executions to fetch at once,
    which a one-node-per-round chain would not.

    Returns ``(ml, root_dataset_rid, expected_execution_rids)``.
    """
    ml = FakeML()
    ds_root = _ds(1)
    ds_upstream = _ds(2)
    root_producer = _ex(1)
    upstream_producer = _ex(2)

    ml.add_execution(upstream_producer, description="upstream producer")
    ml.add_dataset(ds_upstream, description="upstream", producer=upstream_producer)
    ml.set_versioned_producer(ds_upstream, "1.0.0", upstream_producer)

    expected = [root_producer, upstream_producer]
    consumers = []
    for index in range(4):
        mid_dataset = _ds(10 + index)
        mid_producer = _ex(10 + index)
        leaf_consumer = _ex(20 + index)
        # mid_producer consumes the SHARED upstream dataset -> a diamond
        # that converges on one execution from four independent branches.
        ml.add_execution(
            mid_producer,
            description=f"mid producer {index}",
            input_datasets=[StubDataset(ds_upstream, "upstream", "1.0.0", consumed_version="1.0.0")],
        )
        ml.add_dataset(mid_dataset, description=f"mid {index}", producer=mid_producer)
        ml.set_versioned_producer(mid_dataset, "1.0.0", mid_producer)
        ml.add_execution(
            leaf_consumer,
            description=f"leaf consumer {index}",
            input_datasets=[StubDataset(mid_dataset, f"mid {index}", "1.0.0", consumed_version="1.0.0")],
        )
        consumers.append(leaf_consumer)
        expected.extend([mid_producer, leaf_consumer])

    ml.add_dataset(ds_root, description="root", producer=root_producer)
    ml.add_execution(root_producer, description="root producer")
    ml.set_member_producers(ds_root, set(consumers))
    return ml, ds_root, sorted(expected)


def test_parallel_expansion_matches_sequential_byte_for_byte():
    """A multi-level, multi-branch closure expands IDENTICALLY with the
    concurrent frontier prefetch on and off — same ``model_dump()`` bytes.

    Built as an equivalence pin against a scenario whose expected content is
    asserted independently below, not against a captured snapshot of the old
    implementation.
    """
    ml_sequential, root_sequential, expected = _multi_level_chain_scenario()
    ml_parallel, root_parallel, _ = _multi_level_chain_scenario()
    ml_parallel.enable_parallel_expansion(True)

    closure_sequential = ml_sequential.lookup_provenance(root_sequential)
    closure_parallel = ml_parallel.lookup_provenance(root_parallel)

    assert canonical(closure_parallel.model_dump(mode="json")) == canonical(closure_sequential.model_dump(mode="json"))

    # Non-vacuous: the scenario really is multi-level and wide, and the
    # closure really did reach every execution in the chain.
    assert sorted(closure_parallel.executions) == expected
    assert closure_parallel.executions_visited == len(expected)
    assert closure_parallel.traversal_complete is True
    # The converging upstream producer is reached from four branches and
    # still appears exactly once, at its minimum discovery depth.
    upstream_arcs = _arcs_of(closure_parallel, _ex(2))
    assert min(a.depth for a in upstream_arcs) == min(a.depth for a in _arcs_of(closure_sequential, _ex(2)))


def test_parallel_expansion_actually_prefetched_a_multi_entry_frontier():
    """The equivalence test above would pass vacuously if the prefetch never
    ran, so pin that a frontier of more than one execution was genuinely
    fetched concurrently."""
    from deriva_ml.core.mixins._provenance_engine import WalkEngine

    ml, root, _ = _multi_level_chain_scenario()
    ml.enable_parallel_expansion(True)

    frontier_sizes: list[int] = []
    original = WalkEngine.prefetch_executions

    def _recording(self, candidates) -> int:
        count = original(self, candidates)
        frontier_sizes.append(count)
        return count

    WalkEngine.prefetch_executions = _recording  # type: ignore[method-assign]
    try:
        ml.lookup_provenance(root)
    finally:
        WalkEngine.prefetch_executions = original  # type: ignore[method-assign]

    assert max(frontier_sizes, default=0) >= 2, (
        f"no multi-entry frontier was prefetched (sizes={frontier_sizes}); the equivalence pin above would be vacuous"
    )


def test_worker_count_one_equals_default_byte_for_byte(monkeypatch):
    """``DERIVA_ML_PROVENANCE_WORKERS=1`` forces the fully sequential read
    path and must produce byte-identical output to the default.

    This is the cheap sequential-equivalence control: the knob tunes HOW the
    walk talks to the catalog, never WHAT it finds, so if these two ever
    diverge the concurrency has leaked into the semantics.
    """
    ml_default, root_default, _ = _multi_level_chain_scenario()
    ml_default.enable_parallel_expansion(True)
    closure_default = ml_default.lookup_provenance(root_default)

    monkeypatch.setenv("DERIVA_ML_PROVENANCE_WORKERS", "1")
    ml_single, root_single, _ = _multi_level_chain_scenario()
    ml_single.enable_parallel_expansion(True)
    closure_single = ml_single.lookup_provenance(root_single)

    assert canonical(closure_single.model_dump(mode="json")) == canonical(closure_default.model_dump(mode="json"))


def test_frontier_honors_the_remaining_execution_budget():
    """A frontier is bounded by the REMAINING execution budget, and the
    closure a capped walk produces is IDENTICAL to the sequential one.

    What "no over-fetch" can and cannot mean here is worth stating
    precisely, because the parallel walk is a read-AHEAD:

    - **Guaranteed.** No frontier is larger than the remaining budget, and
      in-flight readouts are charged against that budget, so total reads
      stay bounded by ``max_executions`` — the walk can never run away.
    - **Not guaranteed, by construction.** A frontier's *siblings* are
      fetched before the first sibling's own subtree has consumed its
      budget, so a capped walk may read a bounded handful of executions it
      then declines to expand. That is the price of any read-ahead; the
      alternative (fetch one, expand it fully, then decide) is exactly the
      sequential walk this change exists to replace.

    Cap honesty — which executions END UP in the closure, ``cap_hit``,
    ``traversal_complete``, and the absence of false ``unresolved_rid``
    gaps — is unaffected either way, and that is what this pins.
    """
    cap = 4
    ml_sequential, root_sequential, expected = _multi_level_chain_scenario()
    closure_sequential = ml_sequential.lookup_provenance(root_sequential, max_executions=cap)

    ml, root, _ = _multi_level_chain_scenario()
    ml.enable_parallel_expansion(True)
    closure = ml.lookup_provenance(root, max_executions=cap)

    assert len(expected) > cap, "scenario must be bigger than the cap for this to bite"
    assert closure.cap_hit is True
    assert closure.traversal_complete is False
    assert closure.executions_visited <= cap
    assert len(closure.executions) <= cap

    # The closure a capped parallel walk produces is byte-identical to the
    # capped sequential one: read-ahead changes what is fetched, never what
    # is expanded or recorded.
    assert canonical(closure.model_dump(mode="json")) == canonical(closure_sequential.model_dump(mode="json"))

    # The budget stop must not manufacture "unresolved" holes for
    # executions that are perfectly resolvable and were merely truncated.
    unresolved = _gaps_for(closure, GapKind.unresolved_rid)
    assert unresolved == [], f"budget truncation reported false unresolved gaps: {unresolved}"

    # Total reads stay bounded: at most one frontier's worth of speculative
    # siblings beyond what the sequential walk read, never the whole graph.
    # ``2 * cap`` is the bound that follows from "no frontier exceeds the
    # remaining budget" — it is an assertion about the algorithm, not a
    # tolerance fudged to fit the current numbers.
    sequential_reads = {c[1][0] for c in ml_sequential.calls if c[0] == "_input_dataset_pairs"}
    looked_up = {c[1][0] for c in ml.calls if c[0] == "_input_dataset_pairs"}
    assert len(sequential_reads) <= cap
    assert len(looked_up) <= 2 * cap, f"read-ahead fetched {len(looked_up)} executions under a cap of {cap}"
    assert len(looked_up) < len(expected), "a capped walk must not read the whole graph"


def test_in_flight_readouts_are_charged_against_the_remaining_budget():
    """A frontier's width never exceeds the budget slots that are actually
    free — i.e. remaining budget MINUS readouts already fetched and not yet
    applied.

    Each in-flight readout will consume a slot when it is applied, so a
    frontier that ignores them measures the budget as if they did not exist
    and reads further ahead than the cap allows. This asserts the width
    against free slots at each fetch, which is what makes the charge
    load-bearing: deleting ``- len(self._readouts)`` from ``frontier_rids``
    makes this test fail (verified by mutate-and-revert), where the coarser
    "total reads <= 2*cap" bound did not bite.
    """
    from deriva_ml.core.mixins._provenance_engine import WalkEngine

    cap = 6
    # Each seed has its OWN distinct parents, so expanding seed #1 offers a
    # NEW parent frontier while seeds #2..#N are still sitting unapplied in
    # the readout cache. That is the only regime where the charge matters:
    # a scenario whose later frontiers are all already-prefetched RIDs is
    # filtered to empty by ``_prefetchable`` and would pass either way.
    ml, root, expected = _wide_frontier_scenario_with_parents(width=12, parents_each=4)
    ml.enable_parallel_expansion(True)

    observations: list[tuple[int, int]] = []
    original = WalkEngine.frontier_rids

    def _recording(self, candidates=None):
        # Free slots BEFORE this fetch: what the walk may still expand,
        # less what it has already fetched and not yet applied.
        free = self.max_executions - len(self.visited_global) - len(self._readouts)
        out = original(self, candidates)
        observations.append((len(out), free))
        return out

    WalkEngine.frontier_rids = _recording  # type: ignore[method-assign]
    try:
        closure = ml.lookup_provenance(root, max_executions=cap)
    finally:
        WalkEngine.frontier_rids = original  # type: ignore[method-assign]

    assert len(expected) > cap, "scenario must exceed the cap for this to bite"
    assert closure.cap_hit is True

    for taken, free in observations:
        assert taken <= max(free, 0), (
            f"fetched a frontier of {taken} with only {free} free budget slots — "
            "in-flight readouts are not being charged against the budget"
        )

    # Non-vacuous: at least one fetch happened while readouts were in
    # flight, which is the only regime where the charge matters at all.
    assert any(free < cap for _taken, free in observations), (
        "no fetch was observed with readouts already in flight; the charge was never exercised"
    )


def test_parallel_expansion_preserves_shuffled_determinism():
    """The existing shuffled-insertion determinism scenario stays
    byte-identical under concurrent expansion — including across a shuffled
    construction order, which is what makes it a real determinism pin rather
    than a same-input repeat."""
    ml_forward, root_forward, kwargs_forward = _shuffled_determinism_scenario(reversed_order=False)
    ml_reversed, root_reversed, kwargs_reversed = _shuffled_determinism_scenario(reversed_order=True)
    ml_forward.enable_parallel_expansion(True)
    ml_reversed.enable_parallel_expansion(True)

    got_forward = canonical(ml_forward.lookup_provenance(root_forward, **kwargs_forward).model_dump(mode="json"))
    got_reversed = canonical(ml_reversed.lookup_provenance(root_reversed, **kwargs_reversed).model_dump(mode="json"))

    assert got_forward == got_reversed

    # And identical to the SEQUENTIAL result for the same scenario, so the
    # prefetch did not merely become self-consistently wrong.
    ml_sequential, root_sequential, kwargs_sequential = _shuffled_determinism_scenario(reversed_order=False)
    got_sequential = canonical(
        ml_sequential.lookup_provenance(root_sequential, **kwargs_sequential).model_dump(mode="json")
    )
    assert got_forward == got_sequential


def test_prefetch_bridge_works_inside_a_running_event_loop():
    """``lookup_provenance`` stays callable from a notebook.

    The prefetch bridges async back to sync through ``run_async``, which
    re-enters an already-running loop via ``nest_asyncio`` instead of
    raising ``asyncio.run() cannot be called from a running event loop``.
    Calling the sync API from inside ``asyncio.run`` is the smoke check that
    the bridge does not deadlock — the failure mode this guards is a hang or
    a RuntimeError, not a wrong answer.
    """
    import asyncio

    ml_direct, root_direct, _ = _multi_level_chain_scenario()
    ml_direct.enable_parallel_expansion(True)
    expected = canonical(ml_direct.lookup_provenance(root_direct).model_dump(mode="json"))

    ml_loop, root_loop, _ = _multi_level_chain_scenario()
    ml_loop.enable_parallel_expansion(True)

    async def _inside_a_loop():
        # Deliberately the SYNC public API, called from inside a running
        # loop — exactly what a Jupyter cell does.
        return ml_loop.lookup_provenance(root_loop)

    closure = asyncio.run(asyncio.wait_for(_inside_a_loop(), timeout=60))
    assert canonical(closure.model_dump(mode="json")) == expected


def test_read_execution_never_mutates_engine_or_visitor():
    """``read_execution`` is the method workers run concurrently, so it must
    be provably read-only: no engine state, no visitor events.

    Pinned structurally rather than by review, because a future edit that
    slips one ``visitor.on_gap`` into the read side would be a data race the
    equivalence tests could pass through by luck.
    """
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder, WalkEngine

    ml, _root, _expected = _multi_level_chain_scenario()
    builder = ClosureBuilder()
    engine: WalkEngine = WalkEngine(ml, builder, closure_mode=True)

    before = (
        set(engine.visited_global),
        set(engine.in_progress),
        set(engine.truncated),
        set(engine.datasets_expanded),
        engine.cap_hit,
        dict(engine.flags),
    )

    readout = engine.read_execution(_ex(1))

    assert readout.rid == _ex(1)
    assert readout.lookup_error is None
    assert (
        set(engine.visited_global),
        set(engine.in_progress),
        set(engine.truncated),
        set(engine.datasets_expanded),
        engine.cap_hit,
        dict(engine.flags),
    ) == before
    # Visitor untouched: nothing accumulated at all.
    assert builder.finalize() == ({}, {}, {}, [])


def _wide_frontier_scenario(*, width: int) -> tuple[FakeML, str, list[str]]:
    """A root whose seed frontier is ``width`` independent executions.

    Deliberately WIDER than the handle pool (8), so leases must be recycled
    while other reads are still in flight — the regime where a routing
    scheme (``hash(rid) % len(pool)``) collides and a lease queue does not.

    Returns ``(ml, root_dataset_rid, expected_execution_rids)``.
    """
    ml = FakeML()
    ds_root = _ds(1)
    root_producer = _ex(1)

    ml.add_dataset(ds_root, description="root", producer=root_producer)
    ml.add_execution(root_producer, description="root producer")

    members = set()
    expected = [root_producer]
    for index in range(width):
        member_producer = _ex(100 + index)
        ml.add_execution(member_producer, description=f"member producer {index}")
        members.add(member_producer)
        expected.append(member_producer)

    ml.set_member_producers(ds_root, members)
    return ml, ds_root, sorted(expected)


def _wide_frontier_scenario_with_parents(*, width: int, parents_each: int) -> tuple[FakeML, str, list[str]]:
    """A wide seed frontier where each seed has its OWN distinct parents.

    Expanding the first seed therefore offers a brand-new parent frontier
    while the other seeds are still sitting unapplied in the readout cache
    — the regime that exercises the in-flight budget charge. (In
    ``_wide_frontier_scenario`` every later frontier consists of RIDs that
    are already cached, so ``_prefetchable`` filters them to empty and the
    charge is never consulted.)

    Returns ``(ml, root_dataset_rid, expected_execution_rids)``.
    """
    ml = FakeML()
    ds_root = _ds(1)
    root_producer = _ex(1)

    ml.add_dataset(ds_root, description="root", producer=root_producer)
    ml.add_execution(root_producer, description="root producer")

    members = set()
    expected = [root_producer]
    for index in range(width):
        seed = _ex(100 + index)
        parent_datasets = []
        for parent_index in range(parents_each):
            parent_dataset = _ds(200 + index * parents_each + parent_index)
            parent_execution = _ex(300 + index * parents_each + parent_index)
            ml.add_execution(parent_execution, description=f"parent {index}.{parent_index}")
            ml.add_dataset(parent_dataset, description=f"ds {index}.{parent_index}", producer=parent_execution)
            ml.set_versioned_producer(parent_dataset, "1.0.0", parent_execution)
            parent_datasets.append(
                StubDataset(parent_dataset, f"ds {index}.{parent_index}", "1.0.0", consumed_version="1.0.0")
            )
            expected.append(parent_execution)
        ml.add_execution(seed, description=f"seed {index}", input_datasets=parent_datasets)
        members.add(seed)
        expected.append(seed)

    ml.set_member_producers(ds_root, members)
    return ml, ds_root, sorted(expected)


def test_no_worker_handle_is_ever_entered_concurrently():
    """Handles are LEASED, not routed: no handle is ever in use by two
    reads at once.

    This is the pin the earlier ``hash(rid) % len(handles)`` scheme failed.
    Hash-mod is a routing scheme, not exclusion — with N concurrent tasks
    over N handles, collisions are near-certain — and every collision
    silently shares an unsynchronized ``requests.Session`` and the
    ``_snapshot_cache`` dict on that handle's ``DerivaML``.

    The harness mints a DISTINCT ``_HandleProbe`` per handle, each counting
    its own occupancy, so a shared handle is observable. Verified to FAIL
    against the hash-mod implementation (mutate-and-revert), which is what
    makes it a real pin rather than a tautology.

    Since #394 the frontier's ROW reads are batched per table on the main
    thread and the concurrent leg is the per-``(dataset, version)``
    member-producer scan, so the scenario gives every seed its own consumed
    dataset — 24 independent scans over a pool of 8, the contended regime
    this pin exists for. A parentless wide frontier would now issue no
    concurrent read at all and make the pin vacuous.
    """
    from deriva_ml.core.mixins._provenance_engine import WalkEngine

    ml, root, _ = _wide_frontier_scenario_with_parents(width=24, parents_each=1)
    ml.enable_parallel_expansion(True)
    # Hold each handle long enough that concurrent reads genuinely overlap.
    # Without this the scripted seams return in microseconds and a sharing
    # bug is missed by timing luck rather than absent by design.
    ml._handle_hold_seconds = 0.002

    widths: list[int] = []
    original = WalkEngine.frontier_rids

    def _recording(self, candidates=None):
        out = original(self, candidates)
        if out:
            widths.append(len(out))
        return out

    WalkEngine.frontier_rids = _recording  # type: ignore[method-assign]
    try:
        ml.lookup_provenance(root)
    finally:
        WalkEngine.frontier_rids = original  # type: ignore[method-assign]

    assert list(ml.handle_violations) == [], (
        f"a worker handle was entered concurrently {len(ml.handle_violations)} time(s): "
        f"{list(ml.handle_violations)[:5]} — handles are being SHARED, not leased"
    )
    # Non-vacuous on both axes: a real pool was built, and the frontier was
    # wider than the pool, so leases genuinely had to be recycled (which is
    # where a routing scheme collides and a lease does not).
    assert ml._handle_serial >= 2, "no handle pool was built, so the pin is vacuous"
    assert max(widths, default=0) > ml._handle_serial, (
        f"widest frontier {max(widths, default=0)} did not exceed the pool size "
        f"{ml._handle_serial}; leases were never contended"
    )


def test_worker_pool_bounds_concurrency_so_leases_never_starve():
    """Concurrency is bounded BY the pool, so a lease is always available.

    The lease queue's depth is the only concurrency bound. If any other
    bound were larger than the pool, tasks would block forever waiting for
    a handle; if it were smaller, the pool would be under-used. Reaching a
    finished closure at all is the liveness half of that invariant, and the
    peak-occupancy check is the safety half.
    """
    ml, root, expected = _multi_level_chain_scenario()
    ml.enable_parallel_expansion(True)

    closure = ml.lookup_provenance(root)

    assert sorted(closure.executions) == expected
    assert list(ml.handle_violations) == []


@pytest.mark.parametrize(
    "error, degrades",
    [
        (DerivaMLException("scripted deriva failure"), True),
        (SnapshotUnavailable("scripted snapshot failure"), True),
        (KeyError("scripted key failure"), True),
        (ValueError("scripted value failure"), True),
        (RuntimeError("scripted runtime failure"), False),
    ],
    ids=["deriva", "snapshot", "keyerror", "valueerror", "runtimeerror"],
)
def test_read_failures_classify_identically_parallel_and_sequential(error, degrades):
    """A read-side failure is handled identically whether it happened on a
    worker or inline.

    The parallel path CAPTURES the exception into the readout and classifies
    it on the main thread (``member_producers_from``); the sequential path
    raises it from the inline read. Those are different code paths, so the
    equivalence has to be pinned per exception KIND, not assumed:

    - the four kinds a broken snapshot can produce degrade to the same
      ``snapshot_chain_break`` gap, and the whole closure must come out
      byte-identical to the ``workers=1`` closure;
    - ``RuntimeError`` is NOT one of those kinds and must propagate in both
      — a walk must not silently swallow an unexpected failure just because
      it happened on a worker.
    """

    def _build(parallel: bool):
        ml, root, _ = _multi_level_chain_scenario()
        ml.enable_parallel_expansion(parallel)
        # Fail the scan of the shared upstream dataset, which every branch
        # reaches — so the failure is hit from several expansions.
        ml.set_member_scan_failure(_ds(2), error)
        return ml, root

    if not degrades:
        ml_parallel, root_parallel = _build(True)
        with pytest.raises(type(error)):
            ml_parallel.lookup_provenance(root_parallel)
        ml_sequential, root_sequential = _build(False)
        with pytest.raises(type(error)):
            ml_sequential.lookup_provenance(root_sequential)
        return

    ml_parallel, root_parallel = _build(True)
    ml_sequential, root_sequential = _build(False)

    closure_parallel = ml_parallel.lookup_provenance(root_parallel)
    closure_sequential = ml_sequential.lookup_provenance(root_sequential)

    assert canonical(closure_parallel.model_dump(mode="json")) == canonical(closure_sequential.model_dump(mode="json"))

    # Non-vacuous: the failure really did produce the degrade gap, rather
    # than the scenario never reaching the scripted dataset.
    chain_breaks = _gaps_for(closure_parallel, GapKind.snapshot_chain_break, _ds(2))
    assert chain_breaks, "scripted read failure produced no snapshot_chain_break gap"


def test_capped_walk_releases_the_budget_charge_it_will_never_apply():
    """When a walk stops for budget, readouts it will never apply are
    released, so the charge they held does not outlive them.

    ``frontier_rids`` charges every in-flight readout against the remaining
    budget (it will consume a slot when applied). A readout that is never
    applied — the capped-termination path — would otherwise hold that
    charge forever, and any later round would compute a smaller remaining
    budget than it actually has and under-fetch or stop fetching entirely.
    """
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder, WalkEngine

    ml, root, expected = _wide_frontier_scenario_with_parents(width=12, parents_each=4)
    ml.enable_parallel_expansion(True)

    cap = 6
    closure = ml.lookup_provenance(root, max_executions=cap)

    assert len(expected) > cap
    assert closure.cap_hit is True
    assert closure.traversal_complete is False

    # Directly: an engine whose drain terminated on the cap holds no
    # unapplied readouts, so the accounting is back to "visited only".
    builder = ClosureBuilder()
    engine: WalkEngine = WalkEngine(ml, builder, closure_mode=True, max_executions=cap)
    engine.enqueue_execution(_ex(100), depth=0)
    engine.enqueue_execution(_ex(101), depth=0)
    engine._readouts[_ex(101)] = engine.read_execution(_ex(101))
    engine.visited_global |= {_ex(900 + n) for n in range(cap)}

    engine.drain(depth_remaining=None)

    assert engine.cap_hit is True
    assert engine._readouts == {}, "capped termination left an unapplied readout holding a budget charge"
    assert engine.release_unapplied_readouts() == 0


# ---------------------------------------------------------------------------
# Codex stack review (#391 round 2).
# ---------------------------------------------------------------------------


def _pin_advance_scenario(*, advance: bool) -> tuple[FakeML, str, str, str, str]:
    """A dataset whose MAXIMUM walked pin advances in a LATER round.

    Round 1 walks ``ds_shared@1.0.0`` (the root's consumed input) and scans
    it there. That scan discovers ``binder``, whose expansion consumes
    ``ds_shared`` at ``2.0.0`` — a HIGHER pin than the one already scanned.
    Ruling 9 promises evidence as of the MAXIMUM walked snaptime, so the
    dataset must be rescanned at ``2.0.0``.

    With ``advance=False`` the discovered execution consumes the SAME pin,
    so no rescan is warranted and exactly one scan must happen.

    Returns ``(ml, root_dataset, ds_shared, binder, v2_only_binder)``.
    """
    ml = FakeML()
    ds_root, ds_shared = _ds(1), _ds(2)
    root_producer, binder, v2_only_binder = _ex(1), _ex(2), _ex(3)

    later_pin = "2.0.0" if advance else "1.0.0"

    # binder is discovered BY the v1 scan, and itself consumes ds_shared at
    # the later pin — which is what advances the maximum walked pin.
    ml.add_execution(
        binder,
        description="binder discovered by the first scan",
        input_datasets=[StubDataset(ds_shared, "shared", later_pin, consumed_version=later_pin)],
    )
    ml.add_execution(v2_only_binder, description="binds only at the higher pin")

    ml.add_dataset(ds_shared, description="shared", producer=None)
    for version, rct in (("1.0.0", "2025-01-01T00:00:00Z"), ("2.0.0", "2025-02-01T00:00:00Z")):
        ml.add_version_row(ds_shared, version, None, rct=rct)
        ml.set_snapshot_available(ds_shared, version, True)
        ml.set_snapshot_version_rows(ds_shared, version, [_snapshot_row(ds_shared, version, None, rct)])

    # v1 sees only `binder`; v2 additionally sees `v2_only_binder` — the
    # monotone superset ruling 9 relies on.
    v1_record = _binding_record(binder, feature_name="Label", element_type="Image")
    v2_extra = _binding_record(v2_only_binder, feature_name="Grade", element_type="Image")
    ml.set_binding_scan(ds_shared, "1.0.0", [v1_record], [])
    ml.set_binding_scan(ds_shared, "2.0.0", [v1_record, v2_extra], [])

    ml.add_dataset(ds_root, description="root", producer=root_producer)
    ml.add_execution(
        root_producer,
        description="root producer",
        input_datasets=[StubDataset(ds_shared, "shared", "1.0.0", consumed_version="1.0.0")],
    )
    return ml, ds_root, ds_shared, binder, v2_only_binder


def test_binding_rescan_when_the_max_walked_pin_advances():
    """A dataset whose maximum walked pin ADVANCES in a later round is
    rescanned at the new maximum, and the older as-of view is REPLACED.

    Ruling 9 reports binding evidence as of the maximum walked snaptime. The
    first implementation marked a dataset scanned FOREVER, so when a
    scan-discovered execution walked a higher pin the closure kept reporting
    the older view — silently missing bindings that exist only at the higher
    pin, while claiming the max-snaptime contract.

    Replacement (not merge) is the other half: monotonicity makes the newer
    view a superset, so two as-of views would duplicate every surviving
    record and leave arcs carrying two different ``input_version`` labels
    for one dataset.
    """
    ml, root, ds_shared, binder, v2_only_binder = _pin_advance_scenario(advance=True)

    closure = ml.lookup_provenance(root)

    scans = [c for c in ml.calls if c[0] == "_find_feature_producers_impl" and c[1][0] == ds_shared]
    scanned_versions = sorted(c[1][1] for c in scans)
    assert scanned_versions == ["1.0.0", "2.0.0"], (
        f"expected exactly two scans (v1 then a rescan at the advanced pin), got {scanned_versions}"
    )

    # The execution that binds ONLY at the higher pin is now in the closure
    # — it was invisible to the v1-only scan.
    assert v2_only_binder in closure.executions, "a binding visible only at the advanced pin was missed"

    # Every surviving member_binding arc for this dataset carries the HIGHER
    # version: the older as-of view was replaced, not kept alongside.
    binding_arcs = [
        arc
        for execution in closure.executions.values()
        for arc in execution.arcs
        if arc.kind == ArcKind.member_binding and arc.input_rid == ds_shared
    ]
    assert binding_arcs, "no member_binding arcs survived the rescan"
    assert {arc.input_version for arc in binding_arcs} == {"2.0.0"}, (
        f"stale as-of view survived the rescan: {sorted({a.input_version for a in binding_arcs})}"
    )

    # And replaced, not duplicated: the binder present in BOTH scans has
    # exactly one arc for this dataset.
    binder_arcs = [
        a for a in _arcs_of(closure, binder) if a.kind == ArcKind.member_binding and a.input_rid == ds_shared
    ]
    assert len(binder_arcs) == 1, f"rescan duplicated the arc instead of replacing it: {binder_arcs}"


def test_no_rescan_when_the_max_walked_pin_does_not_advance():
    """The control: a discovered execution consuming the SAME pin warrants
    no rescan, so the dataset is scanned exactly once.

    Without this, "rescan on advance" could degenerate into "rescan every
    round", which would be a silent performance regression and would defeat
    ruling 9's whole purpose.
    """
    ml, root, ds_shared, binder, _ = _pin_advance_scenario(advance=False)

    closure = ml.lookup_provenance(root)

    scans = [c for c in ml.calls if c[0] == "_find_feature_producers_impl" and c[1][0] == ds_shared]
    assert len(scans) == 1, f"dataset was rescanned without a pin advance: {[c[1] for c in scans]}"
    assert binder in closure.executions


def _many_scanned_datasets_scenario(*, count: int) -> tuple[FakeML, str, list[str]]:
    """A root whose single round scans ``count`` distinct datasets.

    Each member-producing execution consumes its own bindable dataset, so
    one binding-scan round has ``count`` independent scans to run — wider
    than the handle pool, which is the regime that exposes handle sharing.

    Returns ``(ml, root_dataset_rid, scanned_dataset_rids)``.
    """
    ml = FakeML()
    ds_root = _ds(1)
    root_producer = _ex(1)

    ml.add_dataset(ds_root, description="root", producer=root_producer)
    ml.add_execution(root_producer, description="root producer")

    members = set()
    scanned = []
    for index in range(count):
        dataset = _ds(400 + index)
        consumer = _ex(400 + index)
        binder = _ex(500 + index)
        ml.add_execution(binder, description=f"binder {index}")
        ml.add_dataset(dataset, description=f"bindable {index}", producer=None)
        ml.add_version_row(dataset, "1.0.0", None, rct="2025-01-01T00:00:00Z")
        ml.set_snapshot_available(dataset, "1.0.0", True)
        ml.set_snapshot_version_rows(dataset, "1.0.0", [_snapshot_row(dataset, "1.0.0", None, "2025-01-01T00:00:00Z")])
        ml.set_binding_scan(dataset, "1.0.0", [_binding_record(binder, feature_name="Label", element_type="Image")], [])
        ml.add_execution(
            consumer,
            description=f"consumer {index}",
            input_datasets=[StubDataset(dataset, f"bindable {index}", "1.0.0", consumed_version="1.0.0")],
        )
        members.add(consumer)
        scanned.append(dataset)

    ml.set_member_producers(ds_root, members)
    return ml, ds_root, sorted(scanned)


def test_binding_scan_workers_also_lease_handles():
    """Binding scans go through the SAME leased pool as expansion reads.

    The scan pool (#392) called seams on ``self.ml`` from a
    ``ThreadPoolExecutor`` — the identical unsynchronized
    ``requests.Session`` / ``_snapshot_cache`` hazard the expansion lease
    eliminated, just on the other leg. Both legs now draw from one queue of
    handles, so the pool depth is the single global concurrency bound.

    Verified by mutate-and-revert: reverting the scan runner to a shared-
    ``self.ml`` ThreadPoolExecutor makes this fail.
    """
    ml, root, scanned = _many_scanned_datasets_scenario(count=24)
    ml.enable_parallel_expansion(True)
    ml._handle_hold_seconds = 0.002

    closure = ml.lookup_provenance(root)

    assert list(ml.handle_violations) == [], (
        f"a handle was entered concurrently {len(ml.handle_violations)} time(s) during binding scans: "
        f"{list(ml.handle_violations)[:5]} — scans are bypassing the lease"
    )
    # Non-vacuous: the scans really ran, and there were more of them than
    # handles, so leases genuinely had to be recycled.
    scans = [c for c in ml.calls if c[0] == "_find_feature_producers_impl"]
    assert len(scans) == len(scanned) > ml._handle_serial
    assert len(closure.executions) > len(scanned)


def test_workers_one_serializes_binding_scans_too(monkeypatch):
    """``DERIVA_ML_PROVENANCE_WORKERS=1`` serializes BOTH legs.

    The knob is documented as a sequential-equivalence control; that claim
    is only true if it covers binding scans as well as expansion. Pins both
    that the closure is byte-identical and that no handle is ever shared
    (trivially true when nothing runs concurrently).
    """
    ml_default, root_default, _ = _many_scanned_datasets_scenario(count=8)
    ml_default.enable_parallel_expansion(True)
    closure_default = ml_default.lookup_provenance(root_default)

    monkeypatch.setenv("DERIVA_ML_PROVENANCE_WORKERS", "1")
    ml_single, root_single, _ = _many_scanned_datasets_scenario(count=8)
    ml_single.enable_parallel_expansion(True)
    closure_single = ml_single.lookup_provenance(root_single)

    assert canonical(closure_single.model_dump(mode="json")) == canonical(closure_default.model_dump(mode="json"))
    assert list(ml_single.handle_violations) == []


def test_consumption_gated_closure_still_carries_dataset_descriptions():
    """Excluding ``ArcKind.consumption`` narrows what is RECORDED, not what
    the closure knows about its members.

    The gated branch registered assets but not datasets, so a
    consumption-gated closure reported every consumed dataset with
    ``description=None``. A description is a property of the dataset being
    a member — which it still is — not of the consumption arc.
    """
    ml, root, ds_shared, _binder, _ = _pin_advance_scenario(advance=False)

    gated = frozenset({ArcKind.version_authorship, ArcKind.member_binding, ArcKind.member_production})
    closure = ml.lookup_provenance(root, arcs=gated)

    assert ds_shared in closure.datasets, "consumed dataset is still a closure member when the arc is gated"
    assert closure.datasets[ds_shared].description == "shared", (
        "consumption-gated closure blanked the consumed dataset's description"
    )
    # The gate really was applied: no consumption arc was recorded.
    consumption_arcs = [
        arc for execution in closure.executions.values() for arc in execution.arcs if arc.kind == ArcKind.consumption
    ]
    assert consumption_arcs == []


def test_worker_handles_pin_the_callers_schema_without_refetching():
    """Worker handles reuse the caller's parsed schema VERBATIM.

    ``reuse_schema_json`` alone does not pin anything: ``_init_online``
    re-fetches ``/schema`` to validate it, and on any difference replaces it.
    That is right for ``catalog_snapshot`` (a pre-migration snapshot must not
    build a model its catalog cannot serve) but wrong for a worker handle on
    the SAME live catalog: every handle would re-fetch, and a catalog that
    changed mid-walk would leave workers reading against a different model
    than the caller — one walk, two model identities.

    ``_provenance_worker_handle`` therefore passes ``trust_schema_json=True``.
    This pins that it does, and that the flag actually suppresses the fetch.
    """
    import inspect

    from deriva_ml.core.base import DerivaML

    source = inspect.getsource(DerivaML._provenance_worker_handle)
    assert "trust_schema_json=True" in source, (
        "worker handles must pin the caller's schema, or they can diverge from its model mid-walk"
    )

    # And the flag is honored: with it set, the validating getCatalogSchema()
    # call is skipped entirely.
    init_source = inspect.getsource(DerivaML._init_online)
    assert "if reuse_schema_json is not None and trust_schema_json:" in init_source
    trusted_branch = init_source.split("if reuse_schema_json is not None and trust_schema_json:")[1].split("elif")[0]
    assert "getCatalogSchema" not in trusted_branch, (
        "the trusted branch must not re-fetch /schema; that is the whole point of the pin"
    )

    # The default stays validating, so catalog_snapshot's safety is intact.
    assert inspect.signature(DerivaML.__init__).parameters["trust_schema_json"].default is False
    assert "trust_schema_json=True" not in inspect.getsource(DerivaML.catalog_snapshot)


def test_rescan_replaces_binding_gaps_not_just_arcs():
    """A rescan at an advanced pin replaces the dataset's binding GAPS too.

    The arc fix alone left the stale-as-of bug alive in the gap stream: a
    binding-leg ``sentinel_origin`` whose detail embedded ``{dataset}@{pin}``
    produced TWO gaps for one fact under two as-of labels on the ordinary
    monotone rescan — exactly the two-version-labels violation the arc fix
    exists to prevent. One as-of view per dataset has to hold across arcs
    AND gaps.

    Two things are pinned here: the gap count (one fact, one gap) and the
    absence of any pin label in a version-independent detail.
    """
    ml, root, ds_shared, binder, _v2_only = _pin_advance_scenario(advance=True)
    sentinel = _ex(90)
    ml.add_execution(sentinel, description="unknown-provenance sentinel")
    ml._sentinel_execution_rid_or_none = lambda: sentinel  # type: ignore[method-assign]

    # The sentinel binds at BOTH pins — the monotone case, where a naive
    # implementation emits one gap per scan.
    sentinel_record = _binding_record(sentinel, feature_name="Annotation", element_type="Image")
    v1_record = _binding_record(binder, feature_name="Label", element_type="Image")
    v2_extra = _binding_record(_ex(3), feature_name="Grade", element_type="Image")
    ml.set_binding_scan(ds_shared, "1.0.0", [v1_record, sentinel_record], [])
    ml.set_binding_scan(ds_shared, "2.0.0", [v1_record, sentinel_record, v2_extra], [])

    closure = ml.lookup_provenance(root)

    # The rescan really happened (otherwise this pin is vacuous).
    scans = sorted(c[1][1] for c in ml.calls if c[0] == "_find_feature_producers_impl" and c[1][0] == ds_shared)
    assert scans == ["1.0.0", "2.0.0"]

    sentinel_gaps = _gaps_for(closure, GapKind.sentinel_origin, sentinel)
    assert len(sentinel_gaps) == 1, (
        f"one fact produced {len(sentinel_gaps)} gaps across two as-of views: {[g.detail for g in sentinel_gaps]}"
    )
    # And no gap carries a stale pin label for this dataset.
    assert not [g for g in closure.gaps if f"{ds_shared}@1.0.0" in g.detail], (
        "a stale as-of label survived the rescan in the gap stream"
    )


def test_transient_scan_failure_does_not_survive_a_clean_rescan():
    """A ``binding_scan_failed`` from a transient earlier failure is dropped
    when the dataset rescans cleanly at an advanced pin.

    Otherwise the closure permanently reports a failure that no longer
    applies — the walk claiming a hole it can now see through.
    """
    ml, root, ds_shared, binder, v2_only_binder = _pin_advance_scenario(advance=True)

    # v1's scan fails transiently but STILL discovers `binder` — whose own
    # inputs walk the higher pin, which is what triggers the rescan. (A scan
    # that both fails and returns nothing discovers no one, so the pin never
    # advances and there is no rescan to test.) Degrade-with-honesty: a
    # partial scan reports both its diagnostic and what it found.
    ml.set_binding_scan(
        ds_shared,
        "1.0.0",
        [_binding_record(binder, feature_name="Label", element_type="Image")],
        [BindingDiagnostic(kind="query_failed", subject=ds_shared, detail="transient v1 failure")],
    )

    closure = ml.lookup_provenance(root)

    scans = sorted(c[1][1] for c in ml.calls if c[0] == "_find_feature_producers_impl" and c[1][0] == ds_shared)
    assert scans == ["1.0.0", "2.0.0"], f"expected a rescan at the advanced pin, got {scans}"

    failures = [g for g in _gaps_for(closure, GapKind.binding_scan_failed) if ds_shared in (g.subject_rid, g.detail)]
    assert failures == [], (
        f"a transient failure survived a clean rescan: {[(g.subject_rid, g.detail) for g in failures]}"
    )

    # The clean rescan's findings are present, so this is not "everything
    # was dropped" passing by accident.
    assert v2_only_binder in closure.executions
    assert binder in closure.executions


def test_rescan_gap_drop_is_scoped_to_the_rescanned_dataset():
    """Dropping a rescanned dataset's gaps must not disturb anyone else's.

    Only gaps the binding scan of THIS dataset emitted are dropped — an
    authorship-leg sentinel gap, or another dataset's scan gaps, survive
    even when they name the same subject.
    """
    ml, root, ds_shared, _binder, _v2 = _pin_advance_scenario(advance=True)

    # A second, unrelated dataset whose scan reports a failure and which
    # never rescans. Reached as a member-producer's consumed input.
    ds_other = _ds(50)
    other_consumer = _ex(50)
    ml.add_dataset(ds_other, description="other", producer=None)
    ml.add_version_row(ds_other, "1.0.0", None, rct="2025-01-01T00:00:00Z")
    ml.set_snapshot_available(ds_other, "1.0.0", True)
    ml.set_snapshot_version_rows(ds_other, "1.0.0", [_snapshot_row(ds_other, "1.0.0", None, "2025-01-01T00:00:00Z")])
    ml.set_binding_scan(
        ds_other,
        "1.0.0",
        [],
        [BindingDiagnostic(kind="query_failed", subject=ds_other, detail="unrelated failure")],
    )
    ml.add_execution(
        other_consumer,
        description="other consumer",
        input_datasets=[StubDataset(ds_other, "other", "1.0.0", consumed_version="1.0.0")],
    )
    ml.set_member_producers(_ds(1), {other_consumer})

    closure = ml.lookup_provenance(root)

    # ds_shared rescanned...
    scans = sorted(c[1][1] for c in ml.calls if c[0] == "_find_feature_producers_impl" and c[1][0] == ds_shared)
    assert scans == ["1.0.0", "2.0.0"]
    # ...and the OTHER dataset's failure gap is untouched by that drop.
    survivors = [g for g in _gaps_for(closure, GapKind.binding_scan_failed) if g.subject_rid == ds_other]
    assert len(survivors) == 1, "an unrelated dataset's scan gap was collaterally dropped by the rescan"


# ---------------------------------------------------------------------------
# Batched frontier reads (#394).
#
# The change under test replaced the closure walk's PER-NODE frontier reads
# with per-TABLE chunked ``RID=any(...)`` batches: one query per table for
# the whole frontier instead of one query per execution. The readout
# dataclass and the apply path are untouched, so these tests are of two
# kinds — REQUEST-COUNT pins (the point of the change) and EQUIVALENCE pins
# (that the point was reached without changing the answer).
# ---------------------------------------------------------------------------


def _batch_calls(ml: FakeML, seam: str) -> list:
    """Every recorded invocation of one batch seam, in call order."""
    return [c for c in ml.calls if c[0] == seam]


def _wide_consumer_frontier(*, width: int, shared_input: bool = False) -> tuple[FakeML, str, list[str]]:
    """A root whose seed frontier is ``width`` executions that each consume.

    Every seed is a member-producer of the root dataset (so they form ONE
    frontier) and consumes a dataset of its own — or, with
    ``shared_input=True``, the SAME dataset as every other seed, which is
    the fan-in shape that exercises member-scan dedup.

    Returns ``(ml, root_dataset_rid, seed_execution_rids)``.
    """
    ml = FakeML()
    ds_root = _ds(1)
    root_producer = _ex(1)
    ml.add_dataset(ds_root, description="root", producer=root_producer)
    ml.add_execution(root_producer, description="root producer")

    seeds = []
    members = set()
    for index in range(width):
        seed = _ex(100 + index)
        input_dataset = _ds(2) if shared_input else _ds(200 + index)
        input_producer = _ex(300 + index)
        ml.add_execution(input_producer, description=f"input producer {index}")
        if input_dataset not in ml._dataset_producers:
            ml.add_dataset(input_dataset, description=f"input {index}", producer=input_producer)
            ml.set_versioned_producer(input_dataset, "1.0.0", input_producer)
        ml.add_execution(
            seed,
            description=f"seed {index}",
            input_datasets=[StubDataset(input_dataset, f"input {index}", "1.0.0", consumed_version="1.0.0")],
        )
        members.add(seed)
        seeds.append(seed)

    ml.set_member_producers(ds_root, members)
    return ml, ds_root, sorted(seeds)


def test_frontier_input_rows_are_read_in_one_batched_call_not_one_per_node():
    """A 5-wide frontier issues ONE input-rows read, not five.

    This is the #394 claim in its most direct form: the walk's guiding
    principle is that fewer queries is the win, and the per-node read side
    asked every question once per execution. The batch seam records one
    call per CHUNK, so a frontier well under the chunk size records exactly
    one — and the per-node seam it replaced must not be called at all for
    those executions.

    Mutation-verified: reverting ``read_frontier`` to a per-node loop makes
    the first assertion fail with five calls.
    """
    ml, root, seeds = _wide_consumer_frontier(width=5)

    ml.lookup_provenance(root)

    seed_batches = [c for c in _batch_calls(ml, "_input_dataset_pairs_batch") if set(seeds) <= set(c[1][0])]
    assert len(seed_batches) == 1, (
        f"the 5-wide seed frontier issued {len(seed_batches)} input-rows batches, expected exactly one: "
        f"{[c[1] for c in seed_batches]}"
    )
    # One call carries all five seeds together (the root's own producer
    # rides along in the same frontier, which is the point — one query).
    assert set(seeds) <= set(seed_batches[0][1][0])
    # The per-node seam is not used for a batched frontier at all.
    per_node = [c for c in ml.calls if c[0] == "_input_dataset_pairs" and c[1][0] in set(seeds)]
    assert per_node == [], f"batched frontier still issued per-node input reads: {per_node}"


def test_frontier_execution_rows_and_asset_rows_are_batched_too():
    """Execution rows and input-asset rows batch on the same frontier.

    Batching only the dataset edges would leave the walk paying per-node
    for the Execution row (four-ish round trips each) and for the asset
    association scan — the two other legs #394 collapses.
    """
    ml, root, seeds = _wide_consumer_frontier(width=5)

    ml.lookup_provenance(root)

    for seam in ("_execution_records_batch", "_input_assets_batch"):
        batches = [c for c in _batch_calls(ml, seam) if set(seeds) <= set(c[1][0])]
        assert len(batches) == 1, f"{seam} issued {len(batches)} batches for the 5-wide frontier, expected one"

    # And the per-node execution read is bypassed for those RIDs.
    assert [c for c in ml.calls if c[0] == "lookup_execution" and c[1][0] in set(seeds)] == []


def test_frontier_wider_than_the_chunk_size_splits_into_chunks():
    """A frontier past ``_SUMMARY_CHUNK_SIZE`` chunks rather than issuing
    one unbounded ``RID=any(...)``.

    tk-023: an unbounded RID disjunction is a URL-length hazard, so the
    batch is chunked at 25 exactly as ``_execution_summaries`` is. A
    26-wide frontier must therefore show TWO chunks — not one giant query,
    and not 26 per-node reads.
    """
    from deriva_ml.core.mixins.execution import _SUMMARY_CHUNK_SIZE

    width = _SUMMARY_CHUNK_SIZE + 1
    ml, root, seeds = _wide_consumer_frontier(width=width)

    ml.lookup_provenance(root)

    seed_chunks = [c for c in _batch_calls(ml, "_input_dataset_pairs_batch") if set(c[1][0]) & set(seeds)]
    assert len(seed_chunks) == 2, (
        f"a {width}-wide frontier produced {len(seed_chunks)} chunks, expected 2 "
        f"(sizes {[len(c[1][0]) for c in seed_chunks]})"
    )
    assert [len(c[1][0]) for c in seed_chunks][0] == _SUMMARY_CHUNK_SIZE
    assert all(len(c[1][0]) <= _SUMMARY_CHUNK_SIZE for c in _batch_calls(ml, "_input_dataset_pairs_batch")), (
        "a batch exceeded the chunk size, which is the URL-length hazard tk-023 forbids"
    )


def test_batched_readouts_equal_per_node_readouts_field_for_field():
    """A batch-assembled readout IS the per-node readout.

    The apply path (and therefore every semantic pin over it) reads only
    the ``ExecutionReadout``, so "the batch changed nothing" is exactly the
    claim that the two readouts are equal field for field — record identity
    aside, which is a fresh object either way.
    """
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder, WalkEngine

    ml, _root, seeds = _wide_consumer_frontier(width=4)
    engine: WalkEngine = WalkEngine(ml, ClosureBuilder(), closure_mode=True)

    batched = engine.read_frontier(list(seeds))
    per_node = {rid: engine.read_execution(rid) for rid in seeds}

    assert sorted(batched) == sorted(per_node)
    for rid in seeds:
        left, right = batched[rid], per_node[rid]
        assert left.rid == right.rid
        assert left.lookup_error is None and right.lookup_error is None
        assert [(d.dataset_rid, v, p, sorted(m), e) for d, v, p, m, e in left.dataset_inputs] == [
            (d.dataset_rid, v, p, sorted(m), e) for d, v, p, m, e in right.dataset_inputs
        ]
        assert [(a.asset_rid, a.asset_table, a.filename, pr, f) for a, pr, f in left.asset_inputs] == [
            (a.asset_rid, a.asset_table, a.filename, pr, f) for a, pr, f in right.asset_inputs
        ]
        # The record the apply path actually reads.
        assert (left.record.description, left.record.status) == (right.record.description, right.record.status)


def test_batched_closure_is_byte_identical_to_the_per_node_closure():
    """Whole-closure equivalence between the batched and per-node read paths.

    The per-node path is reached by hiding the batch seams from the engine
    (the same all-or-nothing detection a stubbed ``ml`` or an older
    subclass hits), so this compares two genuinely different read
    implementations over the same scripted catalog.
    """
    ml_batched, root_batched, _ = _wide_consumer_frontier(width=6)
    ml_per_node, root_per_node, _ = _wide_consumer_frontier(width=6)
    for seam in ("_execution_records_batch", "_input_dataset_pairs_batch", "_input_assets_batch"):
        setattr(ml_per_node, seam, None)

    closure_batched = ml_batched.lookup_provenance(root_batched)
    closure_per_node = ml_per_node.lookup_provenance(root_per_node)

    assert canonical(closure_batched.model_dump(mode="json")) == canonical(closure_per_node.model_dump(mode="json"))
    # Non-vacuous on both sides: one path batched, the other did not.
    assert _batch_calls(ml_batched, "_input_dataset_pairs_batch")
    assert _batch_calls(ml_per_node, "_input_dataset_pairs_batch") == []
    assert [c for c in ml_per_node.calls if c[0] == "_input_dataset_pairs"] != []


def test_batched_closure_equals_the_workers_one_closure(monkeypatch):
    """``DERIVA_ML_PROVENANCE_WORKERS=1`` still produces the same closure.

    The batched path's only concurrency is the member-scan round, so the
    sequential-equivalence control has to keep working across it.
    """
    ml_default, root_default, _ = _wide_consumer_frontier(width=6)
    ml_default.enable_parallel_expansion(True)
    default = canonical(ml_default.lookup_provenance(root_default).model_dump(mode="json"))

    monkeypatch.setenv("DERIVA_ML_PROVENANCE_WORKERS", "1")
    ml_single, root_single, _ = _wide_consumer_frontier(width=6)
    ml_single.enable_parallel_expansion(True)
    single = canonical(ml_single.lookup_provenance(root_single).model_dump(mode="json"))

    assert single == default


def test_member_scan_runs_once_per_dataset_version_across_the_frontier():
    """A ``(dataset, version)`` consumed by the whole frontier is scanned ONCE.

    Member-producer scans are the one frontier leg that cannot collapse
    into a ``RID=any(...)`` query — they are per-``(dataset, version)``
    membership JOINs — so what #394 buys there is dedup: six executions
    consuming the same ``dataset@version`` used to pay for six identical
    joins.

    Two mechanisms have to hold for that, and this pins both:

    - WITHIN one frontier, the distinct pairs are collapsed before the
      scan round runs (mutation: dropping the distinctness makes this
      report six scans);
    - ACROSS frontiers, ``_member_scan_cache`` remembers the answer, so a
      later round that re-consumes the pair pays nothing (mutation:
      dropping the cache lookup makes this report two).
    """
    ml, root, seeds = _wide_consumer_frontier(width=6, shared_input=True)
    # A LATER frontier that re-consumes the same pair: the shared input's
    # own producer consumes it too, so it is walked in a second round.
    ml._executions[_ex(300)]._input_datasets = [StubDataset(_ds(2), "input 0", "1.0.0", consumed_version="1.0.0")]

    ml.lookup_provenance(root)

    scans = [c for c in ml.calls if c[0] == "_producers_of_dataset_members" and c[1] == (_ds(2), "1.0.0")]
    assert len(scans) == 1, f"the shared (dataset, version) was scanned {len(scans)} times, expected once"
    # Non-vacuous: every seed really did consume it, and the later
    # re-consumer was itself expanded (so its frontier really ran).
    assert len(seeds) == 6


def test_width_one_frontier_still_batches_without_special_casing():
    """A frontier of one takes the batched path too.

    A one-element ``any()`` disjunction is still fewer requests than the
    per-node reads it replaces (one Execution scan instead of resolve +
    retrieve + workflow + types), and the post-#391b profile says the
    reference root's walk is mostly width-1 chains — so special-casing
    width 1 back to the per-node path would forfeit the change's main
    target.
    """
    ml = FakeML()
    ds_root, ds_input = _ds(1), _ds(2)
    root_producer, upstream = _ex(1), _ex(2)
    ml.add_execution(upstream, description="upstream")
    ml.add_dataset(ds_input, description="input", producer=upstream)
    ml.set_versioned_producer(ds_input, "1.0.0", upstream)
    ml.add_execution(
        root_producer,
        description="root producer",
        input_datasets=[StubDataset(ds_input, "input", "1.0.0", consumed_version="1.0.0")],
    )
    ml.add_dataset(ds_root, description="root", producer=root_producer)

    closure = ml.lookup_provenance(ds_root)

    assert sorted(closure.executions) == sorted([root_producer, upstream])
    singleton = [c for c in _batch_calls(ml, "_execution_records_batch") if c[1][0] == (upstream,)]
    assert singleton, (
        "a width-1 frontier fell back to the per-node read; "
        f"batches seen: {[c[1] for c in _batch_calls(ml, '_execution_records_batch')]}"
    )
    assert [c for c in ml.calls if c[0] == "lookup_execution" and c[1][0] == upstream] == []


def test_unresolvable_frontier_rid_falls_back_to_the_per_node_read():
    """A RID the batch cannot resolve keeps its historical error path.

    The batch reports absence, never an error of its own — inventing one
    would change the ``unresolved_rid`` gap text that a closure consumer
    reads. So an absent RID falls back to ``read_execution``, which raises
    (and captures) exactly the ``DerivaMLException`` it always did.
    """
    ml = FakeML()
    ds_root = _ds(1)
    ghost = _ex(99)
    ml.add_dataset(ds_root, description="root", producer=ghost)
    ml.add_version_row(ds_root, "1.0.0", ghost, rct="2025-01-01T00:00:00Z")

    closure = ml.lookup_provenance(ds_root)

    unresolved = _gaps_for(closure, GapKind.unresolved_rid, ghost)
    assert unresolved, "an unresolvable frontier RID produced no unresolved_rid gap"
    assert "could not be resolved" in unresolved[0].detail
    # It really did try the batch first (and got nothing back), then fell
    # back to the per-node read that raises the historical exception.
    attempted = [c for c in _batch_calls(ml, "_execution_records_batch") if ghost in c[1][0]]
    assert attempted, "the ghost RID never reached the batched reader"


def test_member_scan_failure_is_replayed_to_every_consumer_of_the_pair():
    """A cached member-scan failure classifies identically for each consumer.

    The memo caches ``(producers, error)``, so a broken snapshot consumed
    by several frontier executions replays the same exception to each and
    every consumer's ``member_producers_from`` emits the gap it always
    emitted — one deduped ``snapshot_chain_break``, not a hole for the
    first consumer and silence for the rest.
    """
    ml, root, _ = _wide_consumer_frontier(width=4, shared_input=True)
    ml.set_member_scan_failure(_ds(2), SnapshotUnavailable("scripted snapshot failure"))

    closure = ml.lookup_provenance(root)

    breaks = [g for g in _gaps_for(closure, GapKind.snapshot_chain_break, _ds(2)) if "member-producer scan" in g.detail]
    assert len(breaks) == 1, f"expected one deduped member-scan chain-break gap, got {[g.detail for g in breaks]}"
    assert "scripted snapshot failure" in breaks[0].detail


# ---------------------------------------------------------------------------
# Pooled dataset legs (#394, change 2).
#
# ``expand_dataset``'s reads — the strict snapshot resolution, the
# snapshot-scoped Dataset_Version rows, and the author-summary fetch — ran
# strictly sequentially between frontier rounds (~24s over 43 pairs on the
# reference root, the largest un-parallelized leg after #391b). They now go
# through the SAME leased handle pool as the expansion reads and the binding
# scans, applied single-threaded in sorted pair order.
# ---------------------------------------------------------------------------


def _many_walked_pins_scenario(*, count: int) -> tuple[FakeML, str, list[str]]:
    """A root whose one frontier walks ``count`` distinct ``(dataset, version)``.

    Each member-producer of the root consumes its own pinned, snapshot-
    resolvable dataset with a recorded authoring execution — so one round
    has ``count`` independent dataset legs to read, wider than the handle
    pool, which is the contended regime a lease has to survive.

    Returns ``(ml, root_dataset_rid, walked_dataset_rids)``.
    """
    ml = FakeML()
    ds_root = _ds(1)
    root_producer = _ex(1)
    ml.add_dataset(ds_root, description="root", producer=root_producer)
    ml.add_execution(root_producer, description="root producer")

    members = set()
    walked = []
    for index in range(count):
        dataset = _ds(600 + index)
        consumer = _ex(600 + index)
        author = _ex(700 + index)
        rct = f"2025-01-{(index % 28) + 1:02d}T00:00:00Z"
        ml.add_execution(author, description=f"author {index}")
        ml.add_dataset(dataset, description=f"walked {index}", producer=author)
        ml.add_version_row(dataset, "1.0.0", author, rct=rct)
        ml.set_snapshot_available(dataset, "1.0.0", True)
        ml.set_snapshot_version_rows(dataset, "1.0.0", [_snapshot_row(dataset, "1.0.0", author, rct)])
        ml.set_versioned_producer(dataset, "1.0.0", author)
        ml.add_execution(
            consumer,
            description=f"consumer {index}",
            input_datasets=[StubDataset(dataset, f"walked {index}", "1.0.0", consumed_version="1.0.0")],
        )
        members.add(consumer)
        walked.append(dataset)

    ml.set_member_producers(ds_root, members)
    return ml, ds_root, sorted(walked)


def test_dataset_legs_never_share_a_worker_handle():
    """Pooled dataset legs are LEASED like every other concurrent read.

    The legs' reads are ``lookup_dataset(...).strict_version_snapshot_catalog``,
    ``_dataset_version_rows_at`` and ``_execution_summaries`` — all
    session-bound, all now running concurrently — so sharing a handle
    between two of them is the same unsynchronized ``requests.Session`` /
    ``_snapshot_cache`` hazard the expansion lease and the scan lease each
    had to fix on their own leg.

    The harness had to be extended for this pin to be able to FAIL: the
    probe now instruments those three seams, and the handle travels with the
    Dataset object ``lookup_dataset`` returns, so the snapshot resolution
    reached through it is attributed to the leased handle rather than
    escaping unobserved. Mutation-verified: running the legs on a plain
    thread pool over ``self.ml`` reports concurrent unleased use.
    """
    from deriva_ml.core.mixins._provenance_engine import WalkEngine

    ml, root, walked = _many_walked_pins_scenario(count=24)
    ml.enable_parallel_expansion(True)
    ml._handle_hold_seconds = 0.002

    leg_rounds: list[int] = []
    original = WalkEngine.prefetch_dataset_legs

    def _recording(self, pairs):
        count = original(self, pairs)
        if count:
            leg_rounds.append(count)
        return count

    WalkEngine.prefetch_dataset_legs = _recording  # type: ignore[method-assign]
    try:
        closure = ml.lookup_provenance(root)
    finally:
        WalkEngine.prefetch_dataset_legs = original  # type: ignore[method-assign]

    assert list(ml.handle_violations) == [], (
        f"a handle was entered concurrently {len(ml.handle_violations)} time(s) during the dataset legs: "
        f"{list(ml.handle_violations)[:5]} — legs are bypassing the lease"
    )
    # Non-vacuous on both axes: a pooled round really ran, and it was wider
    # than the pool, so leases genuinely had to be recycled.
    assert max(leg_rounds, default=0) > ml._handle_serial >= 2, (
        f"widest leg round {max(leg_rounds, default=0)} vs pool {ml._handle_serial}; leases were never contended"
    )
    # And the legs actually produced their arcs.
    assert len(closure.datasets) >= len(walked)


def test_pooled_dataset_legs_equal_the_sequential_legs(monkeypatch):
    """A pooled-leg closure is byte-identical to a ``WORKERS=1`` one.

    ``DERIVA_ML_PROVENANCE_WORKERS=1`` serializes ``_run_leased``, which is
    the single primitive the legs go through — so it is a true
    sequential-equivalence control for this leg, not just for expansion and
    scans.
    """
    ml_pooled, root_pooled, _ = _many_walked_pins_scenario(count=12)
    ml_pooled.enable_parallel_expansion(True)
    pooled = canonical(ml_pooled.lookup_provenance(root_pooled).model_dump(mode="json"))

    monkeypatch.setenv("DERIVA_ML_PROVENANCE_WORKERS", "1")
    ml_serial, root_serial, _ = _many_walked_pins_scenario(count=12)
    ml_serial.enable_parallel_expansion(True)
    serial = canonical(ml_serial.lookup_provenance(root_serial).model_dump(mode="json"))

    assert pooled == serial
    # Non-vacuous: the authorship leg really ran and recorded arcs.
    authorship = [
        arc
        for execution in ml_pooled.lookup_provenance(root_pooled).executions.values()
        for arc in execution.arcs
        if arc.kind == ArcKind.version_authorship
    ]
    assert authorship, "no version_authorship arc was recorded, so the leg equivalence pin is vacuous"


def test_pooled_dataset_legs_equal_the_unprefetched_legs():
    """A prefetched leg produces the same closure as an inline-read leg.

    The prefetch is a pure read-ahead: ``expand_dataset`` consumes a cached
    leg on a hit and reads inline on a miss. Disabling the prefetch
    entirely therefore has to leave the closure untouched — which is the
    property that let this land without editing a single existing
    dataset-leg test.
    """
    from deriva_ml.core.mixins._provenance_engine import WalkEngine

    ml_prefetched, root_prefetched, _ = _many_walked_pins_scenario(count=8)
    prefetched = canonical(ml_prefetched.lookup_provenance(root_prefetched).model_dump(mode="json"))

    ml_inline, root_inline, _ = _many_walked_pins_scenario(count=8)
    original = WalkEngine.prefetch_dataset_legs
    WalkEngine.prefetch_dataset_legs = lambda self, pairs: 0  # type: ignore[method-assign]
    try:
        inline = canonical(ml_inline.lookup_provenance(root_inline).model_dump(mode="json"))
    finally:
        WalkEngine.prefetch_dataset_legs = original  # type: ignore[method-assign]

    assert prefetched == inline


def test_dataset_leg_prefetch_skips_pins_it_must_not_read():
    """The prefetch never reads a pin the expansion would refuse to walk.

    It mirrors ``expand_dataset``'s own pre-I/O guards: unpinned edges (a
    quarantine, never a snapshot read), already-walked pairs, and a walk
    with no snapshot-dependent arc enabled. Reading any of those would be a
    request bought for nothing — and, for the unpinned case, would violate
    the §6.1 quarantine the walk exists to enforce.
    """
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder, WalkEngine

    ml, _root, walked = _many_walked_pins_scenario(count=3)
    builder = ClosureBuilder()
    engine: WalkEngine = WalkEngine(ml, builder, arcs=_ALL_ARC_KINDS, closure_mode=True)

    # Unpinned pairs are filtered out entirely.
    assert engine.prefetch_dataset_legs([(walked[0], None)]) == 0
    # Already-walked pairs are not re-read.
    engine.datasets_expanded.add((walked[0], "1.0.0"))
    assert engine.prefetch_dataset_legs([(walked[0], "1.0.0")]) == 0
    # A fresh pin IS read...
    assert engine.prefetch_dataset_legs([(walked[1], "1.0.0")]) == 1
    # ...but only once: the second offer finds it cached.
    assert engine.prefetch_dataset_legs([(walked[1], "1.0.0")]) == 0

    # A walk with no snapshot-dependent arc reads nothing at all.
    structural: WalkEngine = WalkEngine(
        ml, ClosureBuilder(), arcs=frozenset({ArcKind.root, ArcKind.consumption}), closure_mode=True
    )
    assert structural.prefetch_dataset_legs([(walked[2], "1.0.0")]) == 0


def test_dataset_leg_read_never_mutates_engine_or_visitor():
    """``read_dataset_leg`` is what workers run, so it must be read-only.

    Pinned structurally rather than by review, for the same reason
    ``read_execution``'s equivalent pin exists: one stray ``visitor.on_gap``
    on the read side would be a data race the equivalence tests could pass
    through by luck.
    """
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder, WalkEngine

    ml, _root, walked = _many_walked_pins_scenario(count=2)
    builder = ClosureBuilder()
    engine: WalkEngine = WalkEngine(ml, builder, arcs=_ALL_ARC_KINDS, closure_mode=True)

    before = (
        set(engine.visited_global),
        set(engine.datasets_expanded),
        engine.cap_hit,
        dict(engine.flags),
    )

    leg = engine.read_dataset_leg(walked[0], "1.0.0", ml)

    assert leg.dataset_rid == walked[0] and leg.version == "1.0.0"
    assert leg.snapshot is not None and leg.snapshot_error is None
    assert leg.rows, "the leg read no version rows, so the pin is vacuous"
    assert (
        set(engine.visited_global),
        set(engine.datasets_expanded),
        engine.cap_hit,
        dict(engine.flags),
    ) == before
    assert builder.finalize() == ({}, {}, {}, [])


def test_unresolvable_snapshot_in_a_pooled_leg_still_emits_the_chain_break():
    """A leg whose snapshot does not resolve reports the SAME gap it always did.

    The failure is captured on the read side and classified on the main
    thread by ``_snapshot_from_leg``, whose wording mirrors
    the pre-#394 inline resolver's verbatim — so moving the read onto a worker
    cannot change gap text, gap identity, or gap dedup.
    """
    ml, root, walked = _many_walked_pins_scenario(count=3)
    ml.enable_parallel_expansion(True)
    ml.set_snapshot_available(walked[0], "1.0.0", False)

    closure = ml.lookup_provenance(root)

    breaks = _gaps_for(closure, GapKind.snapshot_chain_break, walked[0])
    assert len(breaks) == 1, f"expected one chain-break gap, got {[g.detail for g in breaks]}"
    assert "has no resolvable catalog snapshot" in breaks[0].detail
    # The other pins are unaffected — one broken leg never poisons a round.
    for dataset in walked[1:]:
        assert _gaps_for(closure, GapKind.snapshot_chain_break, dataset) == []


# ---------------------------------------------------------------------------
# Non-asset ``*_Execution`` tables (#394 live-A/B finding).
# ---------------------------------------------------------------------------


class _StubFKey:
    """One association foreign key: its columns and the table it targets."""

    def __init__(self, column_name: str, pk_table: Any) -> None:
        from unittest.mock import MagicMock

        column = MagicMock()
        column.name = column_name
        self.foreign_key_columns = [column]
        self.pk_table = pk_table


class _BatchAssetModel:
    """Model stub for ``_input_assets_batch``.

    Carries three tables and their association FKs:

    - ``domain:Image`` — a real asset table;
    - ``deriva-ml:File`` — has a ``File_Execution`` association but is NOT
      asset-shaped (the eye-ai case the live A/B surfaced);
    - ``other:Image`` — a SECOND, same-named asset table in another schema,
      which is what makes bare-name resolution ambiguous.

    ``name_to_table`` deliberately reproduces the real model's
    "domain schemas in sorted order, first match wins" behavior, so a
    name-only resolution picks ``domain:Image`` — the WRONG table when the
    association actually targets ``other:Image``.
    """

    def __init__(self, *, ambiguous: bool = False) -> None:
        from unittest.mock import MagicMock

        self.ambiguous = ambiguous
        self._tables: dict[tuple[str, str], Any] = {}
        for schema, name in (("domain", "Image"), ("deriva-ml", "File"), ("other", "Image")):
            table = MagicMock()
            table.name = name
            table.schema.name = schema
            self._tables[(schema, name)] = table

        # ``model.model.schemas[s].tables[t]`` — the association lookup path.
        self.model = MagicMock()
        self.model.schemas = {}
        assoc_targets = {
            ("deriva-ml", "File_Execution"): ("deriva-ml", "File"),
            # The association under test targets the OTHER schema's Image
            # when ambiguous, so name-first resolution lands on the wrong one.
            ("domain", "Image_Execution"): ("other", "Image") if ambiguous else ("domain", "Image"),
        }
        for (schema, assoc_name), target in assoc_targets.items():
            assoc = MagicMock()
            assoc.name = assoc_name
            assoc.foreign_keys = [
                _StubFKey(assoc_name.replace("_Execution", ""), self._tables[target]),
                _StubFKey("Execution", MagicMock()),
            ]
            schema_stub = self.model.schemas.setdefault(schema, MagicMock())
            if not isinstance(getattr(schema_stub, "tables", None), dict):
                schema_stub.tables = {}
            schema_stub.tables[assoc_name] = assoc

    def find_asset_execution_tables(self):
        return [("deriva-ml", "File_Execution"), ("domain", "Image_Execution")]

    def name_to_table(self, name):
        """First match in sorted-schema order — the real model's behavior."""
        for schema in sorted({s for s, _t in self._tables}):
            if (schema, name) in self._tables:
                return self._tables[(schema, name)]
        raise KeyError(name)

    def is_asset(self, table):
        return table.name == "Image"


class _AnyColumns(dict):
    """``columns[name]`` for any name — the batch builds predicates from it."""

    def __missing__(self, key):
        from unittest.mock import MagicMock

        return MagicMock()


class _BatchAssetPath:
    """Datapath stub recording which tables the batch actually queried."""

    def __init__(self, rows, queried, key, raises: bool = False):
        self._rows = rows
        self._queried = queried
        self._key = key
        self._raises = raises
        # ``_rid_any`` builds ``columns[name] == value`` predicates; any
        # object that supports ``==`` and ``|`` will do, since this stub
        # ignores predicates and returns its scripted rows.
        self.columns = _AnyColumns()

    def filter(self, _pred):
        return self

    def entities(self):
        return self

    def fetch(self):
        self._queried.append(self._key)
        if self._raises:
            raise DerivaMLException(f"scripted catalog failure on {self._key}")
        return list(self._rows)

    def __getattr__(self, name):
        from unittest.mock import MagicMock

        return MagicMock()


def _batch_asset_host(*, ambiguous: bool = False, failing_groups: "set[str] | None" = None) -> Any:
    """Build an ``ExecutionMixin`` host over the batch-asset stubs.

    Rows are keyed by ``(schema, table)`` — NOT by bare table name — so a
    resolution that lands in the wrong schema fetches nothing, which is
    exactly the production failure mode being pinned. The asset row for
    ``Image`` lives only in whichever schema the association targets.

    Args:
        ambiguous: Point ``Image_Execution`` at ``other:Image`` while a
            same-named ``domain:Image`` also exists.
        failing_groups: Association table names whose asset-row fetch raises.
    """
    from deriva_ml.core.mixins.execution import ExecutionMixin

    image_schema = "other" if ambiguous else "domain"
    rows_by_key = {
        ("deriva-ml", "File_Execution"): [{"Execution": "2-0001", "File": "6-FILE"}],
        ("domain", "Image_Execution"): [{"Execution": "2-0001", "Image": "4-IMG1"}],
        (image_schema, "Image"): [{"RID": "4-IMG1", "Filename": "x.png", "URL": "u", "Length": 1, "MD5": "m"}],
        ("deriva-ml", "File"): [{"RID": "6-FILE", "Filename": "src.py"}],
    }

    class _Host(ExecutionMixin):
        def __init__(self):
            self.model = _BatchAssetModel(ambiguous=ambiguous)
            self.ml_schema = "deriva-ml"
            self.queried: list[str] = []

        def pathBuilder(self):
            host = self

            class _Schemas(dict):
                def __missing__(self, schema):
                    return _Schema(schema)

            class _Schema:
                def __init__(self, schema):
                    self.schema = schema
                    self.tables = _Tables(schema)

            class _Tables(dict):
                def __init__(self, schema):
                    super().__init__()
                    self.schema = schema

                def __missing__(self, table):
                    return _BatchAssetPath(
                        rows_by_key.get((self.schema, table), []),
                        host.queried,
                        table,
                        raises=table in (failing_groups or set()),
                    )

            pb = type("PB", (), {})()
            pb.schemas = _Schemas()
            return pb

    return _Host()


class _BatchAssetHost:
    """Default (non-ambiguous, non-failing) batch-asset host."""

    def __new__(cls):
        return _batch_asset_host()


def test_batched_input_assets_skip_non_asset_execution_tables():
    """A ``*_Execution`` table whose base table is not asset-shaped is skipped.

    ``File`` on eye-ai carries a ``File_Execution`` association (source
    files registered BY REFERENCE) but is not an asset table, so
    ``lookup_asset`` refuses it and the per-node path drops the row with a
    debug log. The batched reader never calls ``lookup_asset``, so without
    an explicit ``is_asset`` guard it would start reporting File rows as
    closure assets — which the live A/B caught as a one-asset, one-gap
    divergence from ``main`` on ``lookup_provenance("7-ZW3P")``.

    Pinned here rather than through ``FakeML`` because the scripted
    harness has no way to express "associated to an execution but not
    asset-shaped": its ``add_asset`` registers the table as an asset by
    construction, so the divergence is invisible to it.
    """
    host = _BatchAssetHost()

    assets = host._input_assets_batch(["2-0001"])

    assert [a.asset_rid for a in assets["2-0001"]] == ["4-IMG1"], (
        "a non-asset ``*_Execution`` table leaked into the batched input assets; "
        "the per-node path drops it, so the batch must too"
    )
    # Non-vacuous: the File association WAS queried and then discarded on
    # the is_asset guard, rather than never being reached at all.
    assert "File_Execution" in host.queried
    assert "File" not in host.queried, "the non-asset table's rows were fetched before the guard ran"


def test_handle_pool_is_sized_to_demand_not_built_eagerly():
    """The pool never exceeds what a round actually asks for.

    A handle is a whole extra catalog connection (a ``DerivaML``
    construction with its own session), so building the full worker count
    for a round of three is a real cost paid for nothing. The live A/B
    measured it: after #394's batching shrank the reference root's
    structural-pass rounds, an eagerly-built pool of 8 turned a 5.4s walk
    into 13.5s while issuing the same 95 requests — all of the regression
    was connection setup.

    Growth is monotone across rounds and handles are reused, never rebuilt.
    """
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder, WalkEngine

    ml, _root, _ = _many_walked_pins_scenario(count=24)
    ml.enable_parallel_expansion(True)
    engine: WalkEngine = WalkEngine(ml, ClosureBuilder(), arcs=_ALL_ARC_KINDS, closure_mode=True)

    # A round of three builds three handles, not eight.
    engine._run_leased([1, 2, 3], lambda item, handle: item)
    assert ml._handle_serial == 3, f"a 3-item round built {ml._handle_serial} handles, expected 3"

    # A wider round grows the pool to the worker cap, reusing what exists.
    engine._run_leased(list(range(24)), lambda item, handle: item)
    assert ml._handle_serial == 8, f"pool grew to {ml._handle_serial}, expected the worker cap of 8"

    # A later narrow round rebuilds nothing.
    engine._run_leased([1, 2], lambda item, handle: item)
    assert ml._handle_serial == 8, "a narrow round rebuilt handles instead of reusing the pool"


def test_absent_handle_factory_is_not_retried_every_round():
    """A factory that cannot produce a handle is asked once, then latched.

    Without the latch, every round of a walk on an offline (or stubbed)
    instance would re-attempt the construction — cheap in the harness,
    a repeated failed connection attempt in the field.

    The autouse fixture clears ``DERIVA_ML_PROVENANCE_WORKERS``: with the
    knob at 1, ``_worker_handles`` returns at the ``workers < 2`` guard
    *before* the factory is ever consulted, so there would be no
    construction attempt to latch.
    """
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder, WalkEngine

    ml, _root, _ = _many_walked_pins_scenario(count=4)
    # Parallel expansion disabled: ``_provenance_worker_handle`` returns None.
    attempts = {"n": 0}
    original = ml._provenance_worker_handle

    def counting():
        attempts["n"] += 1
        return original()

    ml._provenance_worker_handle = counting  # type: ignore[method-assign]
    engine: WalkEngine = WalkEngine(ml, ClosureBuilder(), arcs=_ALL_ARC_KINDS, closure_mode=True)

    for _ in range(5):
        engine._run_leased([1, 2, 3], lambda item, handle: item)

    assert attempts["n"] == 1, f"a refusing handle factory was retried {attempts['n']} times, expected once"


def test_narrow_member_scan_rounds_run_sequentially_not_pooled():
    """A small member-scan round is NOT pooled — concurrency loses there.

    A member-producer scan is a server-side membership JOIN the server does
    not parallelize. Measured on eye-ai: the ``Image_Execution`` join costs
    ~2.1s run alone and ~5.7s when three run at once, so pooling a round of
    three turned the structural pass from a 5.5s median walk into 12.1s at
    an unchanged request count (93 vs 95).

    So the leg pools only at ``_MEMBER_SCAN_POOL_THRESHOLD`` or above.
    Pinned by handle construction, which is the observable consequence:
    a narrow round leases nothing and reads on the caller's own handle.

    This is deliberately a DIFFERENT judgment from the binding scans, which
    measured a 4.5x win from the same pool (#391 C3) — see
    ``_member_scans_should_pool``.
    """
    from deriva_ml.core.mixins._provenance_engine import (
        _MEMBER_SCAN_POOL_THRESHOLD,
        ClosureBuilder,
        WalkEngine,
    )

    narrow = _MEMBER_SCAN_POOL_THRESHOLD - 1
    ml, _root, walked = _many_walked_pins_scenario(count=_MEMBER_SCAN_POOL_THRESHOLD + 4)
    ml.enable_parallel_expansion(True)
    engine: WalkEngine = WalkEngine(ml, ClosureBuilder(), arcs=_ALL_ARC_KINDS, closure_mode=True)

    engine._run_member_scans([(walked[i], "1.0.0") for i in range(narrow)])
    assert ml._handle_serial == 0, (
        f"a {narrow}-pair member-scan round leased {ml._handle_serial} handles; "
        "narrow rounds must run sequentially on the caller's handle"
    )
    # It really did scan them — sequentially, not by skipping the work.
    scans = [c for c in ml.calls if c[0] == "_producers_of_dataset_members"]
    assert len(scans) == narrow

    # At the threshold the round DOES pool. Fresh engine so every pair is
    # uncached — ``pending`` is what the threshold is measured against, and
    # re-offering already-scanned pairs would leave it below the line.
    wide: WalkEngine = WalkEngine(ml, ClosureBuilder(), arcs=_ALL_ARC_KINDS, closure_mode=True)
    wide._run_member_scans([(dataset, "1.0.0") for dataset in walked[:_MEMBER_SCAN_POOL_THRESHOLD]])
    assert ml._handle_serial > 0, "a round at the threshold did not pool"


# ---------------------------------------------------------------------------
# Codex review round (#394): budget-bound leg prefetch, and batched-path
# parity on failure and cross-schema shapes.
# ---------------------------------------------------------------------------


def test_dataset_leg_prefetch_is_bounded_by_the_remaining_dataset_budget():
    """The leg prefetch never reads more legs than the budget can accept.

    ``expand_dataset`` refuses a new pin once ``dataset_budget`` is spent, so
    a frontier offering more new pinned datasets than there are remaining
    slots must not have EVERY leg read: those reads are a strict-snapshot
    resolution plus a version-history fetch plus an author-summary batch
    apiece, and a tightly capped walk would issue hundreds of them only to
    throw the answers away.

    The bound mirrors the execution side's ``frontier_rids`` rule — never
    fetch past what the walk can actually spend.

    Mutation-verified: restoring the unbounded comprehension reads all 12
    legs under a budget of 3.
    """
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder, WalkEngine

    ml, _root, walked = _many_walked_pins_scenario(count=12)
    budget = 3
    engine: WalkEngine = WalkEngine(ml, ClosureBuilder(), arcs=_ALL_ARC_KINDS, closure_mode=True, dataset_budget=budget)

    read = engine.prefetch_dataset_legs([(dataset, "1.0.0") for dataset in walked])

    assert read <= budget, f"prefetched {read} legs with only {budget} dataset slots remaining"
    # And it really was bounded rather than empty — the walk still gets the
    # legs it can spend.
    assert read == budget
    leg_reads = [c for c in ml.calls if c[0] == "_dataset_version_rows_at"]
    assert len(leg_reads) == budget, f"issued {len(leg_reads)} leg reads for {budget} slots"

    # Slots already spent are charged: with the budget exhausted, nothing is
    # prefetched at all.
    engine.datasets_expanded |= {(dataset, "1.0.0") for dataset in walked[:budget]}
    assert engine.prefetch_dataset_legs([(dataset, "2.0.0") for dataset in walked]) == 0


def test_capped_dataset_walk_is_identical_with_and_without_the_leg_prefetch():
    """Bounding the prefetch changes what is READ, never what is WALKED.

    The budget interacts with truncation bookkeeping (``cap_hit``,
    ``datasets_visited``), so the bound has to be provably invisible in the
    result: a capped closure must be byte-identical to the same capped
    closure with the prefetch disabled entirely.
    """
    from deriva_ml.core.mixins._provenance_engine import WalkEngine

    ml_prefetched, root_prefetched, _ = _many_walked_pins_scenario(count=12)
    prefetched = ml_prefetched.lookup_provenance(root_prefetched, max_executions=3)

    ml_inline, root_inline, _ = _many_walked_pins_scenario(count=12)
    original = WalkEngine.prefetch_dataset_legs
    WalkEngine.prefetch_dataset_legs = lambda self, pairs: 0  # type: ignore[method-assign]
    try:
        inline = ml_inline.lookup_provenance(root_inline, max_executions=3)
    finally:
        WalkEngine.prefetch_dataset_legs = original  # type: ignore[method-assign]

    assert canonical(prefetched.model_dump(mode="json")) == canonical(inline.model_dump(mode="json"))
    # Non-vacuous: the cap really did bite.
    assert prefetched.cap_hit is True


def test_batched_asset_table_resolves_by_fk_not_by_ambiguous_name():
    """Two same-named asset tables: the association's FK decides, not the name.

    ``name_to_table`` searches domain schemas in sorted order and returns
    the FIRST match, so with an ``Image`` in two schemas a name-only
    resolution picks ``domain:Image`` even when ``Image_Execution`` actually
    targets ``other:Image``. The subsequent row fetch then matches none of
    the association's RIDs and **every asset in the group vanishes from the
    closure with no error at all** — a silent wrong answer, the worst kind.

    Identity is ``(schema, table)``, never a bare name (#385).

    Mutation-verified: resolving by name drops the asset entirely.
    """
    host = _batch_asset_host(ambiguous=True)

    assets = host._input_assets_batch(["2-0001"])

    assert [a.asset_rid for a in assets["2-0001"]] == ["4-IMG1"], (
        "the ambiguous asset-table name resolved to the wrong schema, so the "
        "association's assets silently vanished from the batch"
    )
    assert assets["2-0001"][0].filename == "x.png"
    # It read the table the FK names, not the one the name-sort picks first.
    assert "Image" in host.queried


def test_batched_asset_producers_survive_a_failing_sibling_group():
    """One asset table's failure does not poison the whole frontier's assets.

    The per-node path degraded per read: one asset's producer lookup raising
    left every other asset's producers intact. The batched path grouped all
    asset tables into one call, so a single group's failure marked EVERY
    asset in the frontier ``resolution_failed`` — turning one table's
    outage into a frontier-wide loss of producer facts.

    Mutation-verified: reverting to a whole-batch except-clause wipes the
    healthy group's producers too.
    """
    from deriva_ml.core.mixins._provenance_engine import ClosureBuilder, WalkEngine

    ml = FakeML()
    ds_root = _ds(1)
    consumer, healthy_producer = _ex(1), _ex(2)
    healthy_asset, failing_asset = _as(1), _as(2)

    ml.add_execution(healthy_producer, description="produced the healthy asset")
    ml.add_asset(healthy_asset, "Image", filename="ok.png", producer=healthy_producer)
    ml.add_asset(failing_asset, "Broken", filename="bad.bin", producer=None)
    ml.add_execution(
        consumer,
        description="consumer",
        input_assets=[
            StubAsset(healthy_asset, "ok.png", "Image"),
            StubAsset(failing_asset, "bad.bin", "Broken"),
        ],
    )
    ml.add_dataset(ds_root, description="root", producer=consumer)

    # Only the Broken group's producer batch fails.
    original = ml._producers_of_assets_batch

    def failing_group(items):
        if any(table.name == "Broken" for _rid, table in items):
            raise DerivaMLException("scripted producer failure for the Broken table")
        return original(items)

    ml._producers_of_assets_batch = failing_group  # type: ignore[method-assign]

    engine: WalkEngine = WalkEngine(ml, ClosureBuilder(), arcs=_ALL_ARC_KINDS, closure_mode=True)
    readout = engine.read_frontier([consumer])[consumer]

    by_rid = {asset.asset_rid: (producers, failed) for asset, producers, failed in readout.asset_inputs}
    assert by_rid[healthy_asset] == ((healthy_producer,), False), (
        f"a sibling group's failure wiped the healthy asset's producers: {by_rid[healthy_asset]}"
    )
    assert by_rid[failing_asset][1] is True, "the failing group was not marked as failed"


def test_hidden_workflow_row_reports_unresolved_not_no_workflow():
    """An Execution whose Workflow row is unreadable stays UNRESOLVED.

    ``lookup_execution`` calls ``lookup_workflow``, which raises when the
    Workflow row is missing or hidden by ACL — so the per-node path reports
    the execution as ``unresolved_rid``. The batched path fetched workflow
    rows separately, so a Workflow RID absent from the batch results simply
    produced ``workflow=None`` and a ``no_workflow`` gap: it masked a
    *reference the walk could not read* as a *reference that was never
    recorded*, which are different provenance facts.

    Mutation-verified: substituting None yields a ``no_workflow`` gap and no
    ``unresolved_rid``.
    """
    ml = FakeML()
    ds_root = _ds(1)
    hidden_workflow_user = _ex(1)

    ml.add_dataset(ds_root, description="root", producer=hidden_workflow_user)
    ml.add_execution(
        hidden_workflow_user,
        description="carries a Workflow RID whose row cannot be read",
        workflow=StubWorkflow(workflow_rid=_wf(9), name="hidden"),
    )
    # The Execution row references the workflow, but the batched workflow
    # fetch cannot see it (ACL-hidden / deleted row).
    ml.set_hidden_workflow(_wf(9))

    closure = ml.lookup_provenance(ds_root)

    assert _gaps_for(closure, GapKind.unresolved_rid, hidden_workflow_user), (
        "an unreadable Workflow row was masked as a resolved execution; "
        f"gaps were {[(g.kind, g.subject_rid) for g in closure.gaps]}"
    )
    assert not _gaps_for(closure, GapKind.no_workflow, hidden_workflow_user), (
        "an unreadable Workflow reference was reported as 'no workflow recorded', which is a different provenance fact"
    )
    assert hidden_workflow_user not in closure.executions


def test_batch_read_failure_falls_back_to_per_node_reads():
    """A failed BATCH request degrades to per-node reads, never aborts.

    The per-node path degraded per read: one execution's failing lookup left
    the rest of the walk intact. Batching made a single failed request the
    failure of a whole frontier — and, because the frontier is a read-AHEAD,
    of executions the walk had not even reached yet. A transient 503 on one
    chunked query would take down a closure that the sequential walk would
    have completed.

    Leaving the readouts unassembled sends them down the historical per-node
    path during expansion, so the closure completes and equals the
    all-per-node closure.

    Mutation-verified: removing the guard propagates the exception out of
    ``lookup_provenance``.
    """
    ml_failing, root_failing, _ = _wide_consumer_frontier(width=3)
    ml_failing.set_batch_failure("_execution_records_batch", DerivaMLException("scripted batch outage"))

    closure = ml_failing.lookup_provenance(root_failing)

    # The per-node fallback really ran (the batch was attempted and failed).
    assert _batch_calls(ml_failing, "_execution_records_batch"), "the batch was never attempted"
    assert [c for c in ml_failing.calls if c[0] == "_input_dataset_pairs"], (
        "the batch failed but no per-node fallback read was issued"
    )

    # And the result equals the all-per-node closure.
    ml_per_node, root_per_node, _ = _wide_consumer_frontier(width=3)
    for seam in ("_execution_records_batch", "_input_dataset_pairs_batch", "_input_assets_batch"):
        setattr(ml_per_node, seam, None)
    per_node = ml_per_node.lookup_provenance(root_per_node)

    assert canonical(closure.model_dump(mode="json")) == canonical(per_node.model_dump(mode="json"))
    assert closure.executions, "the closure came back empty, so the fallback pin is vacuous"


def test_batched_execution_records_omit_unreadable_workflow_rows():
    """The batch OMITS a record whose Workflow row it could not read.

    Seam-level companion to
    ``test_hidden_workflow_row_reports_unresolved_not_no_workflow``. That
    test pins the closure-level verdict but cannot mutation-verify the
    production guard, because ``FakeML`` overrides
    ``_execution_records_batch`` wholesale and mirrors the guard in the
    harness — a probe can only see what routes through it. This exercises
    the real implementation.

    A record substituted with ``workflow=None`` would report ``no_workflow``
    ("code identity is unrecorded") where the per-node ``lookup_execution``
    raises and yields ``unresolved_rid`` ("a recorded reference could not be
    read"). Omitting it routes the RID to the per-node path, which produces
    the historical verdict.

    Mutation-verified: dropping the guard returns the record with a null
    workflow.
    """
    from deriva_ml.core.mixins.execution import ExecutionMixin

    readable, hidden = _ex(1), _ex(2)
    rows = {
        "Execution": [
            {"RID": readable, "Workflow": _wf(1), "Status": "Uploaded", "Description": "ok"},
            # References a Workflow row the Workflow fetch cannot see.
            {"RID": hidden, "Workflow": _wf(9), "Status": "Uploaded", "Description": "hidden wf"},
        ],
        "Workflow": [{"RID": _wf(1), "Name": "trainer", "URL": "u", "Version": "1", "Checksum": "c"}],
        "Workflow_Workflow_Type": [],
    }

    class _Host(ExecutionMixin):
        def __init__(self):
            from unittest.mock import MagicMock

            self.model = MagicMock()
            self.ml_schema = "deriva-ml"
            self.queried: list[str] = []

        def pathBuilder(self):
            host = self

            class _Tables(dict):
                def __missing__(self, table):
                    return _BatchAssetPath(rows.get(table, []), host.queried, table)

            class _Schema:
                tables = _Tables()

            pb = type("PB", (), {})()
            pb.schemas = {"deriva-ml": _Schema()}
            return pb

    records = _Host()._execution_records_batch([readable, hidden])

    assert readable in records, "a readable execution was dropped"
    assert records[readable].workflow is not None
    assert hidden not in records, (
        "an execution whose Workflow row could not be read was returned with a "
        "substituted workflow; it must be omitted so the per-node path reports "
        "it unresolved rather than reporting 'no workflow recorded'"
    )
