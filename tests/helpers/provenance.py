"""Shared fakes for the provenance and lineage unit tests.

``FakeML`` is a bare ``ExecutionMixin`` host that scripts the catalog
primitives ``lookup_lineage`` and ``lookup_provenance`` depend on, with the
stub records and per-worker handle probes the walk tests need. It lives here
so ``test_lookup_lineage_unit`` and ``test_lookup_provenance_unit`` share
one harness without importing each other.

Note on test RIDs: the ``RID`` Pydantic type validates against ERMrest's RID
pattern, so scenarios build RIDs with ``tests.helpers.rids.rid``.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock

from deriva_ml.core.exceptions import DerivaMLException, SnapshotUnavailable
from deriva_ml.core.mixins.execution import _SUMMARY_CHUNK_SIZE, BindingDiagnostic, ExecutionMixin
from deriva_ml.execution.state_store import ExecutionStatus


def canonical(dump: dict) -> bytes:
    """Serialize a model dump to canonical JSON bytes for equality checks.

    Args:
        dump: A JSON-compatible dict, e.g. ``result.model_dump(mode="json")``.

    Returns:
        Indented, key-sorted UTF-8 JSON ending in a newline.

    Example:
        >>> canonical({"b": 1, "a": 2}).decode().split()
        ['{', '"a":', '2,', '"b":', '1', '}']
    """
    return (json.dumps(dump, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


class _ThreadSafeCalls(list):
    """A ``list`` whose ``append`` is safe to call from worker threads.

    Binding scans run on a bounded worker pool (#391 C3), and every seam
    override records into one shared call log. CPython's list append is
    already atomic under the GIL, but the lock makes the intent explicit
    and keeps the harness correct if a seam ever records more than one
    entry per call. Assertions on this log must be order-insensitive
    (membership or count), because concurrent scans interleave.
    """

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()

    def append(self, item: Any) -> None:
        with self._lock:
            super().append(item)


class _HandleProbe:
    """One DISTINCT stand-in for a per-worker ``DerivaML`` catalog handle.

    The real ``DerivaML._provenance_worker_handle`` returns a separate
    connection whose ``requests.Session`` and ``_snapshot_cache`` are
    unsynchronized, so the walk must lease each handle to ONE reader at a
    time. A harness that hands out the same object N times cannot observe a
    violation of that rule — every collision looks like normal reuse — so
    each probe is its own object and records its own occupancy.

    ``enter``/``exit`` bracket every attribute access routed through this
    handle. If two threads are ever inside the same probe at once, the
    probe records a ``concurrent_entry`` violation (rather than raising, so
    the walk still finishes and the test reports how many collisions
    happened, not just the first).

    Attribute reads delegate to the ONE shared ``FakeML`` that owns the
    scripted state, guarded by a shared lock — the probe models the handle's
    isolation, not a second copy of the catalog.
    """

    def __init__(self, owner: "FakeML", index: int, shared_lock: threading.Lock) -> None:
        self._owner = owner
        self._index = index
        self._shared_lock = shared_lock
        self._occupancy_lock = threading.Lock()
        self._occupants = 0

    # The seams a read side calls. Only these are instrumented; everything
    # else (``model``, plain attributes, dunder lookups) passes through
    # untouched. Wrapping by "is it callable" was WRONG: ``FakeML.model``
    # is a MagicMock, which is callable, so it got wrapped into a function
    # and the asset branch's ``ml.model.name_to_table(...)`` raised
    # AttributeError — swallowed as ``resolution_failed``, silently losing
    # every asset producer. An explicit list cannot drift that way.
    _PROXIED_SEAMS = frozenset(
        {
            "lookup_execution",
            "_input_dataset_pairs",
            "_producer_of_dataset",
            "_producers_of_dataset_members",
            "_producers_of_asset",
            # Binding scans are leased through the SAME pool as expansion
            # reads (#391 round-2 review), so this seam must be instrumented
            # too — otherwise a scan bypassing the lease is invisible.
            "_find_feature_producers_impl",
            # Dataset legs (#394) are the third leg leased through that
            # pool: the strict snapshot resolution (reached through
            # ``lookup_dataset``), the snapshot-scoped version-row read, and
            # the author-summary fetch. Un-instrumented, a leg bypassing the
            # lease would be invisible for exactly the reason the round-2
            # review recorded — a probe can only see what routes through it.
            "lookup_dataset",
            "_dataset_version_rows_at",
            "_execution_summaries",
        }
    )

    def __getattr__(self, name: str) -> Any:
        target = getattr(self._owner, name)
        if name not in self._PROXIED_SEAMS:
            return target

        def proxied(*args: Any, **kwargs: Any) -> Any:
            with self._occupancy_lock:
                self._occupants += 1
                collided = self._occupants > 1
            if collided:
                self._owner.handle_violations.append(("concurrent_entry", self._index))
            # Hold the handle briefly so concurrent reads genuinely OVERLAP.
            # Without this the scripted seams return in microseconds and a
            # sharing bug is invisible by luck rather than absent by design —
            # which is exactly how the hash-mod scheme passed review.
            if self._owner._handle_hold_seconds:
                time.sleep(self._owner._handle_hold_seconds)
            try:
                # The scripted state behind every probe is one dict-based
                # FakeML, so serialize access to it. This models a real
                # handle's OWN session being used by one reader at a time;
                # it is not what the test is measuring (the occupancy
                # counter above is).
                with self._shared_lock:
                    result = target(*args, **kwargs)
            finally:
                with self._occupancy_lock:
                    self._occupants -= 1
            if name == "lookup_dataset":
                # ``strict_version_snapshot_catalog`` is reached THROUGH the
                # handle returned here, so the handle it belongs to has to
                # travel with it — otherwise the snapshot resolution (a real
                # catalog read on the leg's critical path) would run outside
                # any probe and a lease bypass there would be unobservable.
                result = _ProbedDatasetHandle(result, self)
            return result

        return proxied

    def _bracket(self, seam: str) -> Any:
        """Occupancy bracket for a read reached through this handle.

        Returns:
            A context manager recording concurrent entry, holding the handle
            for the configured interval, and serializing scripted state.
        """
        return _ProbeOccupancy(self, seam)


class _ProbeOccupancy:
    """Context manager entering one ``_HandleProbe``'s occupancy.

    Extracted so a read reached INDIRECTLY through a handle (the strict
    snapshot resolution, reached via ``lookup_dataset(...)``) is counted the
    same way a direct seam call is. Without it a leg could bypass the lease
    on that read and no probe would see it — the round-2 harness lesson
    ("a probe can only see what routes through it") applied to the #394
    dataset leg.
    """

    def __init__(self, probe: "_HandleProbe", seam: str) -> None:
        self._probe = probe
        self._seam = seam

    def __enter__(self) -> "_ProbeOccupancy":
        probe = self._probe
        with probe._occupancy_lock:
            probe._occupants += 1
            collided = probe._occupants > 1
        if collided:
            probe._owner.handle_violations.append(("concurrent_entry", probe._index))
        if probe._owner._handle_hold_seconds:
            time.sleep(probe._owner._handle_hold_seconds)
        probe._shared_lock.acquire()
        return self

    def __exit__(self, *exc: Any) -> None:
        probe = self._probe
        probe._shared_lock.release()
        with probe._occupancy_lock:
            probe._occupants -= 1


class _ProbedDatasetHandle:
    """A ``StubDatasetHandle`` whose reads run inside its probe's occupancy.

    ``lookup_dataset`` through a leased handle returns this, so the strict
    snapshot resolution it fronts is attributed to the handle that was
    leased — making a lease bypass on the dataset leg observable.
    """

    def __init__(self, inner: "StubDatasetHandle", probe: "_HandleProbe") -> None:
        self._inner = inner
        self._probe = probe
        self.dataset_rid = inner.dataset_rid

    def strict_version_snapshot_catalog(self, version: Any) -> Any:
        with self._probe._bracket("strict_version_snapshot_catalog"):
            return self._inner.strict_version_snapshot_catalog(version)

    def list_dataset_parents(self) -> list[str]:
        with self._probe._bracket("list_dataset_parents"):
            return self._inner.list_dataset_parents()


@dataclass
class StubColumn:
    name: str


@dataclass
class StubTable:
    name: str
    columns: list[StubColumn]


@dataclass
class StubResolved:
    table: StubTable


@dataclass
class StubWorkflow:
    workflow_rid: str
    name: str
    url: str | None = None
    version: str | None = None
    checksum: str | None = None


@dataclass
class StubAsset:
    asset_rid: str
    filename: str
    asset_table: str


class StubDataset:
    """Minimal Dataset stand-in for list_input_datasets()."""

    def __init__(
        self,
        dataset_rid: str,
        description: str = "",
        version: str = "0.1.0",
        consumed_version: str | None = None,
    ) -> None:
        self.dataset_rid = dataset_rid
        self.description = description
        self._version = version
        # The version recorded on the Dataset_Execution edge (what was consumed).
        # None means "no pin" -> the walk falls back to current_version.
        self.consumed_version = consumed_version

    @property
    def current_version(self) -> str:
        return self._version


class StubExecutionRecord:
    """Stand-in for ExecutionRecord with the methods _walk_node calls."""

    def __init__(
        self,
        execution_rid: str,
        description: str | None = None,
        workflow: StubWorkflow | None = None,
        status: ExecutionStatus = ExecutionStatus.Uploaded,
        input_datasets: list[StubDataset] | None = None,
        input_assets: list[StubAsset] | None = None,
    ) -> None:
        self.execution_rid = execution_rid
        self.description = description
        self.workflow = workflow
        self.status = status
        self._input_datasets = input_datasets or []
        self._input_assets = input_assets or []

    def list_input_datasets(self) -> list[StubDataset]:
        return list(self._input_datasets)

    def list_assets(self, asset_role: str | None = None) -> list[StubAsset]:
        if asset_role and asset_role != "Input":
            return []
        return list(self._input_assets)


class StubDatasetHandle:
    """Minimal ``Dataset`` stand-in for ``lookup_dataset(rid)`` (Task 8).

    Carries ONLY what the closure-tests engine calls on the object returned
    by ``ExecutionMixin.lookup_dataset``: ``dataset_rid`` and
    ``strict_version_snapshot_catalog(version)``. The method records its
    invocation into the OWNING ``FakeML.calls`` list, so a quarantine test
    can assert "no snapshot-dependent call happened" even though the call
    physically happens on this handle, not on ``FakeML`` itself.

    ``list_dataset_parents`` is a deliberate TRIPWIRE, not a supported seam:
    ruling 8 (#389) took ``Dataset_Dataset`` containment out of the closure,
    so the walk must never call it. Scripting parents via
    ``set_dataset_parents`` and asserting the call never lands is what makes
    the "containment is not walked" pin non-vacuous — without a scriptable
    containment edge, the assertion would hold trivially on a catalog that
    simply has no parents.

    Default-unavailable: a ``(dataset_rid, version)`` pair that was never
    scripted via ``set_snapshot_available`` raises ``SnapshotUnavailable``
    from ``strict_version_snapshot_catalog`` — the same "safe default" the
    real ``Dataset.strict_version_snapshot_catalog`` enforces (never
    silently fall back to a live/bare-id read). Tests must opt IN to a
    resolvable snapshot explicitly.
    """

    def __init__(self, dataset_rid: str, owner: "FakeML") -> None:
        self.dataset_rid = dataset_rid
        self._owner = owner

    def strict_version_snapshot_catalog(self, version: Any) -> Any:
        self._owner.calls.append(("Dataset.strict_version_snapshot_catalog", (self.dataset_rid, str(version))))
        # Reached directly on the shared instance rather than through a
        # leased handle — normal on the main thread, a lease bypass when two
        # threads are inside at once (#394 dataset legs).
        self._owner._note_direct_seam_use("strict_version_snapshot_catalog")
        key = (self.dataset_rid, str(version))
        if not self._owner._snapshot_available.get(key, False):
            raise SnapshotUnavailable(f"Dataset {self.dataset_rid} version {version} has no recorded snapshot")
        return self._owner._snapshot_markers.get(key, f"<snapshot:{self.dataset_rid}@{version}>")

    def list_dataset_parents(self) -> list[str]:
        """Structural containment tripwire — see the class docstring."""
        self._owner.calls.append(("Dataset.list_dataset_parents", (self.dataset_rid,)))
        return list(self._owner._dataset_parents.get(self.dataset_rid, []))


class FakeML(ExecutionMixin):
    """Bare ExecutionMixin host that scripts the primitives the lineage
    walk depends on. Keeps the surface minimal so individual tests can
    set up just the slice they care about.
    """

    def __init__(self) -> None:
        # Map RID -> (table_name, optional column-name set, optional row dict).
        self._rids: dict[str, tuple[str, set[str], dict[str, Any]]] = {}
        # Map RID -> StubExecutionRecord (for lookup_execution).
        self._executions: dict[str, StubExecutionRecord] = {}
        # Map dataset_rid -> producing-execution RID (or None).
        self._dataset_producers: dict[str, str | None] = {}
        # Map (dataset_rid, version) -> producing-execution RID.
        self._versioned_dataset_producers: dict[tuple[str, str], str] = {}
        # Map asset_rid -> list of producing-execution RIDs (fetched order).
        self._asset_producers: dict[str, list[str]] = {}
        # Map dataset_rid -> set of member-producing execution RIDs.
        self._dataset_member_producers: dict[str, set[str]] = {}
        # Map (dataset_rid, version) -> set of member-producing execution RIDs.
        self._versioned_member_producers: dict[tuple[str, str], set[str]] = {}
        # Tracks which RIDs the model considers "asset" tables.
        self._asset_table_names: set[str] = set()
        # Multi-row version history: dataset_rid -> list of version-row dicts
        # (shape matches ExecutionMixin._dataset_version_rows' output),
        # earliest-recorded first. Populated by add_version_row(); read back
        # by the _dataset_version_rows() override below.
        self._version_rows: dict[str, list[dict[str, Any]]] = {}
        # Snapshot-read authorship view: (dataset_rid, version) -> rows, for
        # tests that need the snapshot-scoped version-row read to differ
        # from the live/current one (Task 11).
        self._snapshot_version_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
        # Snapshot availability: (dataset_rid, version) -> bool. Absent key
        # means "not scripted" -> strict_version_snapshot_catalog raises
        # SnapshotUnavailable (default-unavailable is the safe default).
        self._dataset_parents: dict[str, list[str]] = {}
        self._snapshot_available: dict[tuple[str, str], bool] = {}
        # Optional marker object returned by a scripted-available snapshot.
        self._snapshot_markers: dict[tuple[str, str], Any] = {}
        # (dataset_rid, version) -> [{"parent_rid": ..., "parent_version_then": ...}].
        # (dataset_rid, version) -> (records, diagnostics) for
        # _find_feature_producers_impl.
        self._binding_scans: dict[tuple[str, Any], tuple[list[Any], list[BindingDiagnostic]]] = {}
        # Call recording: every seam override appends (method_name, args).
        # Powers the quarantine tests ("assert NO snapshot-dependent call
        # happened"). Lock-guarded because binding scans run on a worker
        # pool (#391 C3) and would otherwise race on this list; ORDER
        # across concurrent scans is not guaranteed, so assertions on it
        # must be order-insensitive (membership/count), which every
        # existing assertion already is.
        self.calls: _ThreadSafeCalls = _ThreadSafeCalls()
        # Whether ``_provenance_worker_handle`` hands out a live handle, i.e.
        # whether the closure walk's frontier prefetch actually runs
        # concurrently (#391b). Off by default so the bulk of the suite pins
        # the sequential semantics; the parallel-expansion tests turn it on
        # and assert the SAME closure comes out.
        self._parallel_expansion_enabled = False
        # Per-worker handle bookkeeping (#391b lease fix). Each
        # ``_provenance_worker_handle`` call mints a DISTINCT ``_HandleProbe``
        # with its own occupancy counter; a probe entered by two threads at
        # once appends here, which is what lets a test prove the lease is a
        # lease and not a hash-mod routing scheme.
        self._handle_serial = 0
        self._scripted_state_lock = threading.Lock()
        self.handle_violations: _ThreadSafeCalls = _ThreadSafeCalls()
        # How long each proxied seam holds its handle. Zero by default so
        # the bulk of the suite stays fast; the lease test raises it so
        # concurrent reads genuinely overlap and a sharing bug is DETECTED
        # rather than missed by timing luck.
        self._handle_hold_seconds = 0.0
        # dataset_rid -> exception raised by _producers_of_dataset_members.
        self._member_scan_failures: dict[str, BaseException] = {}
        # Workflow RIDs referenced by an Execution row but unreadable (ACL
        # hidden / deleted). See ``set_hidden_workflow``.
        self._hidden_workflows: set[str] = set()
        # Batch seam names scripted to raise, for batch-failure fallback
        # tests. See ``set_batch_failure``.
        self._batch_failures: dict[str, BaseException] = {}
        # Concurrent use of a seam called directly on THIS instance rather
        # than through a leased handle — see ``_note_direct_seam_use``.
        self._direct_lock = threading.Lock()
        self._direct_occupants = 0
        # Mock model.
        self.model = MagicMock()
        self.model.is_asset = lambda table: table.name in self._asset_table_names
        self.model.name_to_table = lambda name: StubTable(name=name, columns=[StubColumn("RID")])

    # -- scripting helpers -------------------------------------------------

    def add_dataset(self, rid: str, description: str = "", producer: str | None = None) -> None:
        self._rids[rid] = ("Dataset", set(), {"Description": description})
        self._dataset_producers[rid] = producer

    def add_asset(
        self,
        rid: str,
        asset_table: str,
        filename: str = "",
        description: str = "",
        producer: str | None = None,
        producers: list[str] | None = None,
    ) -> None:
        """Register an asset RID, with either a single ``producer`` or a
        multi-producer list. ``producers`` (fetched order preserved) wins
        when both are given; ``producer`` is sugar for a single-element list.
        """
        self._rids[rid] = (asset_table, set(), {"Description": description, "Filename": filename})
        self._asset_table_names.add(asset_table)
        if producers is not None:
            self._asset_producers[rid] = list(producers)
        else:
            self._asset_producers[rid] = [producer] if producer is not None else []

    def add_workflow(self, rid: str) -> None:
        self._rids[rid] = ("Workflow", set(), {})

    def add_feature_value(self, rid: str, producer_execution: str | None) -> None:
        self._rids[rid] = (
            "Image_Some_Feature",
            {"Feature_Name", "Execution"},
            {"Execution": producer_execution},
        )

    def add_execution(
        self,
        rid: str,
        *,
        description: str | None = None,
        workflow: StubWorkflow | None = None,
        status: ExecutionStatus = ExecutionStatus.Uploaded,
        input_datasets: list[StubDataset] | None = None,
        input_assets: list[StubAsset] | None = None,
    ) -> StubExecutionRecord:
        self._rids[rid] = ("Execution", set(), {"Description": description})
        rec = StubExecutionRecord(
            execution_rid=rid,
            description=description,
            workflow=workflow,
            status=status,
            input_datasets=input_datasets,
            input_assets=input_assets,
        )
        self._executions[rid] = rec
        return rec

    def add_version_row(
        self,
        dataset_rid: str,
        version: str,
        execution: str | None,
        *,
        rct: str = "2025-01-01T00:00:00Z",
        snapshot: str | None = None,
    ) -> dict[str, Any]:
        """Append one ``Dataset_Version`` row for ``dataset_rid`` (Task 8).

        Feeds BOTH the live ``_dataset_version_rows`` override (rows appended
        here are returned in insertion order — tests are responsible for
        calling this earliest-first if order matters, mirroring the real
        method's RCT-sorted contract) AND, when a ``snapshot`` is given,
        registers this dataset/version pair as a resolvable snapshot handle
        (equivalent to calling ``set_snapshot_available(dataset_rid, version,
        True)``) so ``lookup_dataset(dataset_rid).strict_version_snapshot_catalog(version)``
        succeeds without a separate scripting call.

        Returns the constructed row dict, in case a test wants to reference
        its ``RID``.
        """
        row = {
            "RID": f"{dataset_rid}-VER-{version}",
            "RCT": rct,
            "Version": version,
            "Execution": execution,
            "Description": None,
        }
        self._version_rows.setdefault(dataset_rid, []).append(row)
        if snapshot is not None:
            self.set_snapshot_available(dataset_rid, version, True)
            self._snapshot_markers[(dataset_rid, str(version))] = snapshot
        return row

    def set_snapshot_version_rows(self, dataset_rid: str, version: str, rows: list[dict[str, Any]]) -> None:
        """Script the snapshot-scoped version-row read for (dataset_rid, version).

        For snapshot-read authorship (Task 11): a version-history read taken
        AT a specific snapshot can differ from the live/current read (e.g.
        later version rows that postdate the snapshot must not appear).
        ``rows`` must be shaped like ``_dataset_version_rows``' output — dicts
        with ``RID``, ``RCT``, ``Version``, ``Execution``, ``Description``.
        """
        self._snapshot_version_rows[(dataset_rid, str(version))] = list(rows)

    def set_snapshot_available(self, dataset_rid: str, version: str, ok: bool) -> None:
        """Script whether ``lookup_dataset(dataset_rid).strict_version_snapshot_catalog(version)``
        succeeds (``ok=True``) or raises ``SnapshotUnavailable`` (``ok=False``).

        An unscripted (dataset_rid, version) pair defaults to unavailable —
        see ``StubDatasetHandle``'s docstring for the rationale.
        """
        self._snapshot_available[(dataset_rid, str(version))] = ok

    def set_dataset_parents(self, dataset_rid: str, parents: list[str]) -> None:
        """Script ``lookup_dataset(dataset_rid).list_dataset_parents()``.

        Structural ``Dataset_Dataset`` containment. The closure walk must
        NEVER read this (ruling 8, #389); it exists so a test can prove the
        edge was present and still ignored.
        """
        self._dataset_parents[dataset_rid] = list(parents)

    def enable_parallel_expansion(self, enabled: bool = True) -> None:
        """Turn the closure walk's concurrent frontier prefetch on or off.

        See ``_provenance_worker_handle``. The point of the switch is that
        both settings must produce the SAME closure — it is the control in
        the sequential-equivalence tests, not a feature flag anyone ships.
        """
        self._parallel_expansion_enabled = enabled

    def set_binding_scan(
        self,
        dataset_rid: str,
        version: Any,
        records: list[Any],
        diagnostics: list[BindingDiagnostic],
    ) -> None:
        """Script ``_find_feature_producers_impl(dataset_rid, version)``'s
        ``(records, diagnostics)`` return value."""
        self._binding_scans[(dataset_rid, version)] = (list(records), list(diagnostics))

    # -- ExecutionMixin protocol -------------------------------------------

    def resolve_rid(self, rid: str) -> StubResolved:
        if rid not in self._rids:
            raise DerivaMLException(f"Invalid RID {rid}")
        table_name, extra_cols, _ = self._rids[rid]
        cols = [StubColumn("RID")] + [StubColumn(c) for c in extra_cols]
        return StubResolved(table=StubTable(name=table_name, columns=cols))

    def _retrieve_rid(self, rid: str) -> dict[str, Any]:
        if rid not in self._rids:
            raise DerivaMLException(f"Invalid RID {rid}")
        return self._rids[rid][2]

    def lookup_execution(self, rid: str) -> StubExecutionRecord:
        if rid not in self._executions:
            raise DerivaMLException(f"No such execution {rid}")
        record = self._executions[rid]
        workflow = record.workflow
        if workflow is not None and workflow.workflow_rid in self._hidden_workflows:
            # Production parity: ``lookup_execution`` resolves the Workflow
            # through ``lookup_workflow``, which RAISES on a missing or
            # ACL-hidden row — so the whole execution fails to resolve. The
            # batched path must reach the same verdict, not substitute None.
            raise DerivaMLException(f"Workflow with RID '{workflow.workflow_rid}' not found in the catalog")
        return record

    def set_hidden_workflow(self, workflow_rid: str) -> None:
        """Script a Workflow row that is referenced but cannot be read.

        Models an ACL-hidden or deleted Workflow row: the Execution row still
        carries the FK, but neither ``lookup_workflow`` nor the batched
        workflow fetch can see it.
        """
        self._hidden_workflows.add(workflow_rid)

    def lookup_dataset(self, rid: str) -> StubDatasetHandle:  # type: ignore[override]
        """Seam consumed by ``_find_feature_producers_impl`` and by the
        upcoming snapshot/parents closure tests. Returns a small stub whose
        methods record into ``self.calls`` (see ``StubDatasetHandle``).
        """
        self.calls.append(("lookup_dataset", (rid,)))
        return StubDatasetHandle(rid, self)

    def set_member_producers(self, dataset_rid: str, producers: set[str]) -> None:
        """Script the member-asset producing executions of a dataset."""
        self._dataset_member_producers[dataset_rid] = set(producers)

    def set_versioned_producer(self, dataset_rid: str, version: str, producer: str) -> None:
        """Script the producer of a SPECIFIC dataset version."""
        self._versioned_dataset_producers[(dataset_rid, version)] = producer

    def set_versioned_member_producers(self, dataset_rid: str, version: str, producers: set[str]) -> None:
        """Script the member-asset producers for a SPECIFIC dataset version."""
        self._versioned_member_producers[(dataset_rid, str(version))] = set(producers)

    def _scripted_input_pairs(self, execution_rid: str):
        """(Dataset, consumed_version) pairs for an execution, from the stub record."""
        rec = self._executions.get(execution_rid)
        if rec is None:
            return []
        return [(ds, ds.consumed_version) for ds in rec.list_input_datasets()]

    def _input_dataset_pairs(self, execution_rid: str):  # type: ignore[override]
        """Override the seam: return scripted pairs without hitting a catalog."""
        self.calls.append(("_input_dataset_pairs", (execution_rid,)))
        return self._scripted_input_pairs(execution_rid)

    def _producer_of_dataset(self, dataset_rid: str, version: Any = None) -> str | None:  # type: ignore[override]
        self.calls.append(("_producer_of_dataset", (dataset_rid, version)))
        if version is not None:
            return self._versioned_dataset_producers.get((dataset_rid, str(version)))
        return self._dataset_producers.get(dataset_rid)

    def _dataset_version_rows(self, dataset_rid: str) -> list[dict[str, Any]]:  # type: ignore[override]
        """Return the scripted version-row history for ``dataset_rid``.

        Prefers rows appended via ``add_version_row`` (Task 8's multi-row
        seam) when any are present; otherwise falls back to synthesizing a
        single-row history from the legacy ``add_dataset(..., producer=...)``
        scripting, preserving every pre-Task-8 test unmodified.

        ``_classify_rid``'s Dataset branch reads the origin from
        ``_dataset_version_rows()[0]`` rather than calling
        ``_producer_of_dataset`` directly (#367).
        """
        self.calls.append(("_dataset_version_rows", (dataset_rid,)))
        if dataset_rid in self._version_rows:
            return list(self._version_rows[dataset_rid])
        if dataset_rid not in self._dataset_producers:
            return []
        return [
            {
                "RID": f"{dataset_rid}-VER",
                "RCT": "2025-01-01T00:00:00Z",
                "Version": "0.1.0",
                "Execution": self._dataset_producers[dataset_rid],
                "Description": None,
            }
        ]

    def _dataset_version_rows_at(  # type: ignore[override]
        self, dataset_rid: str, version: Any, snapshot_catalog: Any
    ) -> list[dict[str, Any]]:
        """Return the SNAPSHOT-scoped version-row history (Task 11).

        Reads the rows scripted by ``set_snapshot_version_rows`` for
        ``(dataset_rid, version)``. An unscripted pair returns ``[]`` — the
        honest "the snapshot records no version rows" answer, never a silent
        fall-through to the live ``_dataset_version_rows`` view (which is
        exactly the leak the snapshot-faithfulness pin guards against).
        """
        self.calls.append(("_dataset_version_rows_at", (dataset_rid, str(version))))
        self._note_direct_seam_use("_dataset_version_rows_at")
        return list(self._snapshot_version_rows.get((dataset_rid, str(version)), []))

    def _sentinel_execution_rid_or_none(self) -> str | None:  # type: ignore[override]
        return None

    def _provenance_worker_handle(self) -> "_HandleProbe | None":
        """Per-worker catalog handle seam for the parallel frontier (#391b).

        The real ``DerivaML`` returns a SEPARATE connection here because
        ``requests.Session`` (and the instance's ``_snapshot_cache``) are
        unsynchronized. Each call therefore returns a DISTINCT
        ``_HandleProbe``, never ``self``: a pool of N references to one
        object could not detect two readers sharing a handle, which is
        precisely the bug the lease exists to prevent.

        Each probe records its own occupancy, so a test can assert that no
        handle is ever entered concurrently. ``enable_parallel_expansion``
        toggles whether handles are offered at all.
        """
        if not self._parallel_expansion_enabled:
            return None
        self._handle_serial += 1
        return _HandleProbe(self, self._handle_serial, self._scripted_state_lock)

    def _execution_summaries(self, rids: Any) -> dict[str, Any]:  # type: ignore[override]
        """Resolve scripted execution RIDs to ExecutionSummary via lookup_execution.

        Only used by ``_classify_rid`` to populate ``RootDescriptor.producing_execution``
        and ``version_history[].execution``; the walk itself (and the
        ``result.root.producing_execution`` assertions in these tests) is driven by
        ``_walk_node``/``lookup_execution``, which overwrites this value once a walk
        happens (see ``lookup_lineage``). Reuses the scripted ``StubExecutionRecord``
        to build a minimal ``ExecutionSummary`` for RIDs that resolve.
        """
        from deriva_ml.execution.lineage import ExecutionSummary, WorkflowSummary

        rids = list(rids)
        self.calls.append(("_execution_summaries", (tuple(rids),)))
        out: dict[str, ExecutionSummary] = {}
        for rid in rids:
            if rid is None:
                continue
            rec = self._executions.get(rid)
            if rec is None:
                continue
            wf_summary = (
                WorkflowSummary(
                    rid=rec.workflow.workflow_rid,
                    name=rec.workflow.name,
                    checksum=getattr(rec.workflow, "checksum", None),
                )
                if rec.workflow
                else None
            )
            out[rid] = ExecutionSummary(
                rid=rec.execution_rid,
                description=rec.description,
                workflow=wf_summary,
                status=rec.status.value if hasattr(rec.status, "value") else str(rec.status),
            )
        return out

    def _producers_of_asset(self, asset_rid: str, asset_table: Any) -> list[str]:  # type: ignore[override]
        self.calls.append(("_producers_of_asset", (asset_rid, asset_table)))
        return list(self._asset_producers.get(asset_rid, []))

    # -- batched frontier seams (#394) -------------------------------------
    #
    # The real ``ExecutionMixin`` implementations issue chunked
    # ``RID=any(...)`` catalog queries; these answer the same questions from
    # the same scripted state so the closure walk's batched path can be
    # exercised offline. Each records ONE call for the whole frontier, which
    # is what makes the request-count pins in the #394 tests meaningful:
    # a per-node fallback records N per-node calls instead.
    #
    # ``_batch_chunk_size`` mirrors the production chunk (tk-023, 25); the
    # harness records one entry per CHUNK, so a frontier of 30 records two.

    _batch_chunk_size = _SUMMARY_CHUNK_SIZE

    def _batch_chunks(self, rids: list[str]) -> list[list[str]]:
        """Split a batch's RIDs into production-sized chunks."""
        return [rids[i : i + self._batch_chunk_size] for i in range(0, len(rids), self._batch_chunk_size)] or [[]]

    def set_batch_failure(self, seam: str, error: BaseException) -> None:
        """Script a batch seam to raise, for batch-failure fallback tests."""
        self._batch_failures[seam] = error

    def _raise_scripted_batch_failure(self, seam: str) -> None:
        error = self._batch_failures.get(seam)
        if error is not None:
            raise error

    def _execution_records_batch(self, rids: list[str]) -> dict[str, Any]:  # type: ignore[override]
        distinct = list(dict.fromkeys(r for r in rids if r))
        for chunk in self._batch_chunks(distinct):
            self.calls.append(("_execution_records_batch", (tuple(chunk),)))
        self._note_direct_seam_use("_execution_records_batch")
        self._raise_scripted_batch_failure("_execution_records_batch")
        out = {}
        for rid in distinct:
            record = self._executions.get(rid)
            if record is None:
                continue
            workflow = record.workflow
            if workflow is not None and workflow.workflow_rid in self._hidden_workflows:
                # Mirrors the production seam's guard: the Execution row
                # resolves but its Workflow row does not, so the record is
                # OMITTED and the engine falls back to the per-node read
                # (which raises, yielding ``unresolved_rid``). Note this
                # harness copy is the reason the engine-level test cannot
                # mutation-verify the production guard — that pin lives on
                # ``_execution_records_batch`` itself, in
                # ``test_batched_execution_records_omit_unreadable_workflow_rows``.
                continue
            out[rid] = record
        return out

    def _input_dataset_pairs_batch(self, rids: list[str]) -> dict[str, list[tuple[Any, str | None]]]:  # type: ignore[override]
        distinct = list(dict.fromkeys(r for r in rids if r))
        for chunk in self._batch_chunks(distinct):
            self.calls.append(("_input_dataset_pairs_batch", (tuple(chunk),)))
        self._note_direct_seam_use("_input_dataset_pairs_batch")
        return {rid: self._scripted_input_pairs(rid) for rid in distinct}

    def _input_assets_batch(self, rids: list[str]) -> dict[str, list[Any]]:  # type: ignore[override]
        distinct = list(dict.fromkeys(r for r in rids if r))
        for chunk in self._batch_chunks(distinct):
            self.calls.append(("_input_assets_batch", (tuple(chunk),)))
        self._note_direct_seam_use("_input_assets_batch")
        out: dict[str, list[Any]] = {}
        for rid in distinct:
            rec = self._executions.get(rid)
            out[rid] = rec.list_assets(asset_role="Input") if rec is not None else []
        return out

    def _producer_of_datasets_batch(  # type: ignore[override]
        self, pairs: list[tuple[str, str | None]]
    ) -> dict[tuple[str, str | None], str | None]:
        wanted = list(dict.fromkeys(pairs))
        datasets = list(dict.fromkeys(d for d, _v in wanted))
        for chunk in self._batch_chunks(datasets):
            self.calls.append(("_producer_of_datasets_batch", (tuple(chunk),)))
        self._note_direct_seam_use("_producer_of_datasets_batch")
        out: dict[tuple[str, str | None], str | None] = {}
        for dataset_rid, version in wanted:
            if version is not None:
                out[(dataset_rid, version)] = self._versioned_dataset_producers.get((dataset_rid, str(version)))
            else:
                out[(dataset_rid, version)] = self._dataset_producers.get(dataset_rid)
        return out

    def _producers_of_assets_batch(self, items: list[tuple[str, Any]]) -> dict[str, list[str]]:  # type: ignore[override]
        by_table: dict[str, list[str]] = {}
        for asset_rid, asset_table in items:
            by_table.setdefault(asset_table.name, []).append(asset_rid)
        for table_name, asset_rids in sorted(by_table.items()):
            for chunk in self._batch_chunks(list(dict.fromkeys(asset_rids))):
                self.calls.append(("_producers_of_assets_batch", (table_name, tuple(chunk))))
        self._note_direct_seam_use("_producers_of_assets_batch")
        return {asset_rid: list(self._asset_producers.get(asset_rid, [])) for asset_rid, _table in items}

    def _producers_of_dataset_members(self, dataset_rid: str, version: Any = None) -> set[str]:  # type: ignore[override]
        self.calls.append(("_producers_of_dataset_members", (dataset_rid, version)))
        # Member scans are the concurrent leg of a batched frontier read
        # (#394) and are leased like every other worker read, so a scan
        # calling this on the shared instance means the lease was bypassed —
        # invisible to _HandleProbe by construction, hence this tracker.
        self._note_direct_seam_use("_producers_of_dataset_members")
        scripted = self._member_scan_failures.get(dataset_rid)
        if scripted is not None:
            # Scripted read-side failure (#391b). Raised from the SAME seam
            # whether the read happens on a worker or inline, so the
            # parallel and sequential paths must classify it identically.
            raise scripted
        if version is not None and (dataset_rid, str(version)) in self._versioned_member_producers:
            return set(self._versioned_member_producers[(dataset_rid, str(version))])
        return set(self._dataset_member_producers.get(dataset_rid, set()))

    def set_member_scan_failure(self, dataset_rid: str, error: BaseException) -> None:
        """Script ``_producers_of_dataset_members`` to raise for a dataset.

        Used to pin that a read-side failure is classified identically
        whether it happened on a worker (captured into the readout and
        applied on the main thread) or inline — same gap, same text, same
        propagation for the kinds that are not supposed to degrade.
        """
        self._member_scan_failures[dataset_rid] = error

    def _note_direct_seam_use(self, seam: str) -> None:
        """Record a seam called on ``self`` (not through a leased handle).

        A worker that bypasses the lease calls the seam on the shared
        ``FakeML`` directly, where no ``_HandleProbe`` can observe it — so
        occupancy counting alone cannot catch it. Tracking direct concurrent
        use here closes that blind spot: on the main thread it is normal, but
        two threads inside a seam on ``self`` at once means the lease was
        bypassed.
        """
        with self._direct_lock:
            self._direct_occupants += 1
            collided = self._direct_occupants > 1
        try:
            if collided:
                self.handle_violations.append(("unleased_concurrent_use", seam))
            if self._handle_hold_seconds:
                time.sleep(self._handle_hold_seconds)
        finally:
            with self._direct_lock:
                self._direct_occupants -= 1

    def _find_feature_producers_impl(  # type: ignore[override]
        self, dataset_rid: str, version: Any = None
    ) -> tuple[list[Any], list[BindingDiagnostic]]:
        """Return the scripted binding-scan result for (dataset_rid, version).

        Unscripted pairs return ``([], [])`` — an empty scan, not an error —
        matching the real method's behavior when a dataset has no bound
        features.
        """
        self.calls.append(("_find_feature_producers_impl", (dataset_rid, version)))
        # Detects a scan worker that bypassed the lease and called this on
        # the shared instance — invisible to _HandleProbe by construction.
        self._note_direct_seam_use("_find_feature_producers_impl")
        return self._binding_scans.get((dataset_rid, version), ([], []))
