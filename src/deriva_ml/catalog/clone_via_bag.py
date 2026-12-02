"""Bag-pipeline clone path (catalog → bag → catalog).

:func:`clone_via_bag` is the bag-oriented replacement for the
bespoke :func:`~deriva_ml.catalog.clone.create_ml_workspace` flow.
Per ADR-0006, catalog cloning becomes a two-step pipeline:

1. :class:`~deriva.bag.catalog_builder.CatalogBagBuilder` walks
   the source catalog and writes a deriva-bag profile bag.
2. :class:`~deriva.bag.catalog_loader.BagCatalogLoader` walks the
   bag's SQLAlchemy mirror and inserts rows into the destination
   catalog in FK-safe order, with assets handled per the
   :class:`~deriva.bag.traversal.AssetMode` policy.

The bag in the middle is a real on-disk artifact: debuggable,
inspectable, citable via MINID, and re-loadable if the destination
push fails mid-way.

This function is the **new** clone path. The legacy
:func:`create_ml_workspace` stays in place during the transition
because it carries production-tested behavior the new path
doesn't yet replicate (oversized-value truncation, async per-table
concurrency, index rebuild on size-limit failure). Use
``clone_via_bag`` for new code and for catalogs where the legacy
path's features aren't needed; use ``create_ml_workspace`` when
the legacy parameters matter.

Feature parity tracking:

==========================  =================  ====================
Legacy parameter            Bag-path mapping   Notes
==========================  =================  ====================
``root_rid``                ``RIDAnchor``      Mapped: builds an
                                               anchor list with
                                               the root RID.
``include_tables``          ``policy.schemas`` Mapped via schema
                                               allow-list when
                                               specified.
``exclude_objects``         ``exclude_tables`` Mapped.
``exclude_schemas``         ``exclude_schemas``Mapped.
``asset_mode``              ``AssetMode``      Mapped: REFERENCES
                                               → ROWS_ONLY,
                                               FULL → UPLOAD_IF_MISSING.
``orphan_strategy``         ``dangling_fk_strategy`` Mapped 1:1.
``prune_hidden_fkeys``      n/a                Legacy-only.
``truncate_oversized``      n/a                Legacy-only.
``table_concurrency``       n/a                Engine-internal.
``copy_annotations``        n/a                Bag profile carries
                                               them implicitly via
                                               schema.json.
==========================  =================  ====================
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deriva.bag.anchors import Anchor, RIDAnchor
from deriva.bag.catalog_builder import CatalogBagBuilder
from deriva.bag.catalog_loader import BagCatalogLoader
from deriva.bag.traversal import (
    AssetMode,
    DanglingFKStrategy,
    FKTraversalPolicy,
    VocabExport,
)
from deriva.core import DerivaServer, get_credential
from pydantic import BaseModel

from deriva_ml.catalog.provenance import (
    CatalogCreationMethod,
    CloneDetails,
    set_catalog_provenance,
)
from deriva_ml.core.constants import (
    INTENTIONAL_FK_CYCLES,
    ML_SCHEMA,
    PROVENANCE_TERMINAL_TABLES,
)
from deriva_ml.core.enums import MLTable
from deriva_ml.core.logging_config import get_logger
from deriva_ml.core.validation import VALIDATION_CONFIG

if TYPE_CHECKING:
    # Only used in forward-referenced annotations on the helper
    # functions below. Kept under TYPE_CHECKING so ``deriva.core``'s
    # import cost only lands when an annotation actually needs it.
    from deriva.core import ErmrestCatalog

logger = get_logger(__name__)

# Module-level alias so tests can assert clone_via_bag and bag_builder
# share one terminal set (core/constants.py:PROVENANCE_TERMINAL_TABLES).
_DEFAULT_TERMINAL_TABLES: set[tuple[str, str]] = set(PROVENANCE_TERMINAL_TABLES)

# deriva-ml:File is the by-reference asset table (created with
# ``use_hatrac=False``): its URLs point at data the catalog does not host —
# ``tag:`` URIs for files registered by ``add_files``, the reserved ``tag:``
# URI of the unknown-provenance sentinel, or external links. A clone carries
# these rows as references and never fetches their bytes (see
# _drop_file_fetches). On load, rows are matched by their unique URL rather
# than inserted by RID: every deriva-ml destination already holds its own
# sentinel File (same reserved URL, its own RID), so a slice that carries
# the source's sentinel would otherwise fail with a 409. Matching maps it
# onto the destination's sentinel and rewrites the FKs that point at it.
_FILE_MATCH_BY_URL: dict[tuple[str, str], list[str]] = {(ML_SCHEMA, MLTable.file.value): ["URL"]}


def _drop_file_fetches(spec: dict[str, Any]) -> dict[str, Any]:
    """Remove the export spec's ``fetch`` processors on ``deriva-ml:File``.

    ``deriva-ml:File`` holds references, not hosted bytes (see
    ``_FILE_MATCH_BY_URL``). The export engine's ``fetch`` processor
    treats every asset row as a fetchable object: it HEADs a URL with
    no length or hash, and writes the rest to ``fetch.txt``, where
    ``bdb.materialize`` tries to download them. Neither works for a
    ``tag:`` URI, so a ``File`` row in reach failed the whole clone.
    The ``csv`` processors stay, so ``File`` rows are still carried
    with their URLs intact. Nothing is lost: the loader uploads only
    Hatrac URLs, and ``localize_assets`` skips everything else.

    Args:
        spec: Export spec from ``CatalogBagBuilder._build_export_spec``.

    Returns:
        A spec whose ``query_processors`` omit the ``deriva-ml:File``
        fetches. The other keys are shared with ``spec``.

    Example:
        >>> spec = {"catalog": {"query_processors": [
        ...     {"processor": "csv", "processor_params": {"query_path": "/entity/deriva-ml:File"}},
        ...     {"processor": "fetch", "processor_params": {"query_path": "/attribute/deriva-ml:File/url:=URL"}},
        ... ]}}
        >>> [p["processor"] for p in _drop_file_fetches(spec)["catalog"]["query_processors"]]
        ['csv']
    """
    file_query_prefix = f"/attribute/{ML_SCHEMA}:{MLTable.file.value}/"
    processors = [
        p
        for p in spec["catalog"]["query_processors"]
        if not (p["processor"] == "fetch" and p["processor_params"]["query_path"].startswith(file_query_prefix))
    ]
    return {**spec, "catalog": {**spec["catalog"], "query_processors": processors}}


class _CloneBagBuilder(CatalogBagBuilder):
    """``CatalogBagBuilder`` whose export spec never fetches ``deriva-ml:File`` bytes.

    See :func:`_drop_file_fetches`. Overriding the spec builder (not
    ``_run_export``) means :meth:`get_export_spec` returns the filtered
    spec too.

    Example:
        Used by :func:`clone_via_bag`; construct it like
        ``CatalogBagBuilder``::

            >>> builder = _CloneBagBuilder(  # doctest: +SKIP
            ...     catalog=source_catalog,
            ...     anchors=anchors,
            ...     output_dir=output_dir,
            ...     policy=policy,
            ... )
            >>> bag_path = builder.build()  # doctest: +SKIP
    """

    def _build_export_spec(self) -> dict[str, Any]:
        """Build the upstream export spec without the ``deriva-ml:File`` fetches.

        Returns:
            The export spec, minus every ``fetch`` processor on
            ``deriva-ml:File``.
        """
        return _drop_file_fetches(super()._build_export_spec())


def _materialize_bag_dir(bag_path: Path) -> Path:
    """Return an on-disk unpacked bag directory, extracting a zip if needed.

    Upstream ``CatalogBagBuilder._run_export`` hard-codes
    ``bag_archiver=zip`` and removes the unpacked directory after
    archiving, but returns the unpacked path as if it still existed.
    Recover the bag by extracting ``{bag_path}.zip`` into
    ``bag_path.parent`` when the directory is missing.

    Args:
        bag_path: Path the builder claimed it produced.

    Returns:
        Path to an extracted bag directory. ``bag_path`` itself when
        the builder already left it on disk; otherwise the directory
        produced by unzipping ``{bag_path}.zip``.

    Raises:
        FileNotFoundError: When neither the directory nor the zip is
            present — the build genuinely failed.
    """
    if bag_path.is_dir():
        return bag_path
    zip_candidate = bag_path.with_suffix(".zip")
    if not zip_candidate.exists():
        raise FileNotFoundError(f"Bag missing at {bag_path}; no {zip_candidate} fallback")
    extract_root = bag_path.parent
    with zipfile.ZipFile(zip_candidate) as zf:
        zf.extractall(extract_root)
    # bdbag produces a single top-level directory inside the zip;
    # use the builder's expected name when it landed, otherwise
    # take the lone extracted directory.
    if bag_path.is_dir():
        return bag_path
    extracted = [p for p in extract_root.iterdir() if p.is_dir() and p.name != ".bag-db"]
    if len(extracted) != 1:
        raise FileNotFoundError(
            f"Could not locate bag directory after unzipping {zip_candidate}; candidates: {[p.name for p in extracted]}"
        )
    return extracted[0]


def _expand_nested_dataset_anchors(anchors: list[Anchor], source_catalog: "ErmrestCatalog") -> list[Anchor]:
    """Expand ``Dataset`` ``RIDAnchor``s to include transitively-nested datasets.

    deriva-ml's nested-dataset feature lets a parent Dataset
    contain child Datasets via the ``Dataset_Dataset`` association
    table (``Dataset → Nested_Dataset``). A bag rooted at the
    parent is expected to carry every nested dataset's content as
    if each child were anchored separately — that's the semantic
    the legacy ``Dataset.download_dataset_bag`` path provided.

    Without this expansion, the bag walker would include
    ``Dataset_Dataset`` rows whose ``Nested_Dataset`` value points
    at a Dataset RID outside the slice, producing dangling FKs at
    load time.

    The expansion walks the source catalog's ``Dataset_Dataset``
    table transitively, starting from each ``RIDAnchor`` whose
    table is ``Dataset``. Non-``Dataset`` anchors and non-``RIDAnchor``
    types are returned unchanged.

    Args:
        anchors: The caller's anchor list.
        source_catalog: Live catalog to query for nested children.

    Returns:
        A new anchor list with each ``Dataset`` ``RIDAnchor``'s
        RID set expanded to include all transitively-nested RIDs.
    """
    expanded: list[Anchor] = []
    for anchor in anchors:
        if isinstance(anchor, RIDAnchor) and anchor.table == "Dataset":
            full_rids = _collect_nested_dataset_rids(anchor.rids, source_catalog)
            expanded.append(RIDAnchor(table=anchor.table, rids=sorted(full_rids)))
        else:
            expanded.append(anchor)
    return expanded


def _collect_nested_dataset_rids(seed_rids: list[str], source_catalog: "ErmrestCatalog") -> set[str]:
    """BFS the ``Dataset_Dataset`` association from a seed RID set.

    One fetch per BFS frontier (each level fans out by the frontier's
    RID list) via ``pathBuilder.filter(col.in_(...))``. Stops when no
    new children are found. For the typical 1-3 levels of nesting in
    deriva-ml datasets this is at most a handful of round trips.
    """
    # Lazy import of the datapath exception type — keeps the
    # module importable without datapath being fully loaded.
    from deriva.core.datapath import DataPathException

    pb = source_catalog.getPathBuilder()
    dd = pb.schemas["deriva-ml"].tables["Dataset_Dataset"]

    collected: set[str] = set(seed_rids)
    frontier: set[str] = set(seed_rids)
    while frontier:
        try:
            rows = list(dd.filter(dd.Dataset.in_(sorted(frontier))).entities().fetch())
        except (DataPathException, KeyError, ConnectionError) as e:
            # KeyError catches missing schema/table (catalog doesn't
            # have nested-dataset infrastructure); ConnectionError
            # catches transient transport failures. Anything else
            # is unexpected and should propagate.
            logger.warning(
                "Could not expand nested datasets from %s: %s; proceeding with the seed RID set only",
                sorted(frontier),
                e,
            )
            return collected
        new_children: set[str] = set()
        for row in rows:
            child = row.get("Nested_Dataset")
            if child and child not in collected:
                new_children.add(child)
        if not new_children:
            break
        collected.update(new_children)
        frontier = new_children
    return collected


def _materialize_bag_assets(bag_path: Path) -> None:
    """Fetch any unresolved ``fetch.txt`` entries into the bag.

    Asset uploads (``AssetMode.UPLOAD_IF_MISSING`` /
    ``UPLOAD_FORCE``) require the bytes to be present locally —
    the loader pushes them to the destination Hatrac. When the
    source bag was produced with the deriva-bag profile, asset
    payloads live as URL references in ``fetch.txt`` until a
    materialize step copies them in. Skipping this step would
    surface as ``ValueError: asset_mode=... is incompatible with
    a holey bag`` from
    :meth:`FKTraversalPolicy.validate_with_bag_state`.

    Args:
        bag_path: Path to the bag directory to materialize.
    """
    fetch_file = bag_path / "fetch.txt"
    if not fetch_file.exists() or fetch_file.stat().st_size == 0:
        return
    # Local import — bdbag drags in heavy network deps; keep it
    # lazy so callers who never hit an asset-upload path don't pay.
    from bdbag import bdbag_api as bdb

    logger.info("clone_via_bag: materializing bag assets at %s", bag_path)
    bdb.materialize(str(bag_path))


class CloneViaBagResult(BaseModel):
    """Outcome of a :func:`clone_via_bag` invocation.

    Attributes:
        source_catalog_id: ID of the source catalog the bag was
            built from.
        dest_catalog_id: ID of the destination catalog the bag was
            loaded into.
        bag_path: Path to the bag directory that bridged the two.
            Left on disk after the clone so the artifact is
            inspectable / re-usable.
        load_report: Per-table load statistics from
            :class:`BagCatalogLoader` (a :class:`LoadReport`).
            Typed ``Any`` here because it's an opaque carrier from
            ``deriva.bag``; Pydantic doesn't need to validate it.
    """

    model_config = VALIDATION_CONFIG

    source_catalog_id: str
    dest_catalog_id: str
    bag_path: Path
    load_report: Any


def clone_via_bag(
    *,
    source_hostname: str,
    source_catalog_id: str,
    dest_hostname: str,
    dest_catalog_id: str,
    anchors: list[Anchor] | None = None,
    root_rid: str | None = None,
    output_dir: Path | None = None,
    policy: FKTraversalPolicy | None = None,
    source_credential: dict | None = None,
    dest_credential: dict | None = None,
) -> CloneViaBagResult:
    """Clone catalog content from source → bag → destination.

    Two-step pipeline:

    1. :class:`CatalogBagBuilder` writes a bag from the source.
    2. :class:`BagCatalogLoader` loads the bag into the destination.

    Args:
        source_hostname: Hostname of the source ERMrest server.
        source_catalog_id: ID of the catalog to read from.
        dest_hostname: Hostname of the destination ERMrest server.
        dest_catalog_id: ID of the catalog to write to. Must
            already exist with a compatible schema.
        anchors: Starting points for the catalog walk. When
            ``None``, ``root_rid`` is converted into a single
            :class:`RIDAnchor` on the ``Dataset`` table for
            convenience with the legacy use case. At least one of
            ``anchors`` / ``root_rid`` must be provided.
        root_rid: Convenience parameter — equivalent to passing
            ``anchors=[RIDAnchor(table="Dataset", rids=[root_rid])]``.
        output_dir: Directory the intermediate bag lives in. When
            ``None``, defaults to ``./clone-{source_catalog_id}-to-{dest_catalog_id}/``
            under the current working directory.
        policy: :class:`FKTraversalPolicy` controlling the walk
            and load. Defaults are sensible for the common case;
            override ``asset_mode`` / ``dangling_fk_strategy`` /
            ``exclude_tables`` for production scenarios.
        source_credential: Optional credential dict for the source
            catalog. When ``None``, looked up via
            :func:`deriva.core.get_credential`.
        dest_credential: Same as ``source_credential`` but for the
            destination.

    Returns:
        :class:`CloneViaBagResult` carrying the resulting bag path
        and the loader's per-table stats.

    Raises:
        ValueError: If neither ``anchors`` nor ``root_rid`` is
            provided.

    Example:
        Clone a slice rooted at a Dataset RID, using the default
        policy (UPLOAD_IF_MISSING for assets, FAIL on orphans)::

            >>> from deriva_ml.catalog.clone_via_bag import clone_via_bag  # doctest: +SKIP
            >>> result = clone_via_bag(  # doctest: +SKIP
            ...     source_hostname="src.example.org",
            ...     source_catalog_id="1",
            ...     dest_hostname="dst.example.org",
            ...     dest_catalog_id="42",
            ...     root_rid="1-ABCD",
            ... )
            >>> result.load_report.total_rows_inserted  # doctest: +SKIP
            12345
    """
    if anchors is None and root_rid is None:
        raise ValueError("clone_via_bag requires either ``anchors`` or ``root_rid``")

    if anchors is None:
        # Convenience path: caller provided a single Dataset RID.
        # The bag walker resolves the schema for the table name
        # via the source catalog's model.
        assert root_rid is not None  # narrowed by the check above
        anchors = [RIDAnchor(table="Dataset", rids=[root_rid])]

    # Clone semantics require every controlled-vocabulary term to
    # exist on the destination — FK references from content tables
    # may resolve through any term, not just the ones the
    # BFS-shortest path happens to walk. Default to
    # ``VocabExport.FULL`` here so the bag carries the complete
    # vocabulary regardless of which path was discovered.
    #
    # ``terminal_tables`` for provenance tables: ``Execution`` and
    # ``Workflow`` rows describe *how* other rows came to be, not
    # *what they are*. One Execution typically aggregates state
    # across multiple anchor scopes (every Subject, Image, Dataset
    # the workflow run touched). The walker enters these tables —
    # so the slice carries the provenance rows referenced by its
    # ``*_Execution`` / ``*_Workflow`` associations — but does not
    # follow their outbound or inbound FKs. Same semantics the
    # walker already applies to controlled-vocabulary tables; see
    # :attr:`FKTraversalPolicy.terminal_tables`.
    default_terminal_tables = set(_DEFAULT_TERMINAL_TABLES)
    if policy is None:
        policy = FKTraversalPolicy(
            vocab_export=VocabExport.FULL,
            terminal_tables=default_terminal_tables,
            # Anchor-scoped slices can legitimately fetch
            # association rows whose other-side FKs land outside
            # the slice. Example: a Subject-anchored clone reaches
            # the Dataset the Subject belongs to (call it D), then
            # the Dataset_Dataset row recording that D is *nested
            # in* some parent Dataset P. P isn't in the slice
            # (we didn't anchor on it), so the Dataset_Dataset
            # row's ``Dataset=P`` FK dangles. ``DELETE`` prunes
            # such rows at load time rather than aborting the
            # whole clone — the slice converges on a self-coherent
            # subgraph.
            dangling_fk_strategy=DanglingFKStrategy.DELETE,
            # Silence WARNING-level cycle-break log spam for the
            # known Dataset ↔ Dataset_Version cycle. See
            # core/constants.py:INTENTIONAL_FK_CYCLES.
            intentional_cycles=set(INTENTIONAL_FK_CYCLES),
            # Match File rows by their unique URL. See _FILE_MATCH_BY_URL.
            match_by_columns=dict(_FILE_MATCH_BY_URL),
        )
    else:
        # Merge deriva-ml clone-required settings into the caller's
        # policy without surprising the caller's explicit choices.
        # The merge rule: clone-required fields (vocab_export=FULL,
        # terminal_tables ⊇ {Execution, Workflow},
        # dangling_fk_strategy=DELETE) are applied when the caller
        # left them at the library defaults. A caller who
        # explicitly set vocab_export=REFERENCED_ONLY or supplied
        # their own terminal_tables or chose a different
        # dangling-FK strategy keeps their choice — the merge only
        # fills in defaults that weren't customized. match_by_columns
        # merges per table: the File-by-URL entry is added unless the
        # caller supplied a File entry of their own.
        #
        # We use ``model_fields_set`` (the set of field names the
        # caller actually passed at construction) instead of
        # comparing field values against library defaults. The
        # value-comparison form silently overrides a DBA who
        # explicitly chose ``DanglingFKStrategy.FAIL`` because
        # FAIL is also the library default — there is no way to
        # tell "I left it default" from "I deliberately chose FAIL"
        # by inspecting the value alone.
        explicit = policy.model_fields_set
        merge_kwargs: dict[str, Any] = {}
        if "vocab_export" not in explicit:
            merge_kwargs["vocab_export"] = VocabExport.FULL
        if "terminal_tables" not in explicit:
            merge_kwargs["terminal_tables"] = default_terminal_tables
        if "dangling_fk_strategy" not in explicit:
            merge_kwargs["dangling_fk_strategy"] = DanglingFKStrategy.DELETE
        if "intentional_cycles" not in explicit:
            # Silence WARNING-level cycle-break log spam for the
            # known Dataset ↔ Dataset_Version cycle. See
            # core/constants.py:INTENTIONAL_FK_CYCLES.
            merge_kwargs["intentional_cycles"] = set(INTENTIONAL_FK_CYCLES)
        if not _FILE_MATCH_BY_URL.keys() <= policy.match_by_columns.keys():
            # Per-table merge: the caller's entries for other tables are
            # kept, and an explicit File entry of their own wins.
            merge_kwargs["match_by_columns"] = {**_FILE_MATCH_BY_URL, **policy.match_by_columns}
        if merge_kwargs:
            policy = policy.model_copy(update=merge_kwargs)

    if output_dir is None:
        output_dir = Path.cwd() / f"clone-{source_catalog_id}-to-{dest_catalog_id}"
    output_dir = Path(output_dir)

    # Connect to the source catalog.
    source_creds = source_credential or get_credential(source_hostname)
    source_server = DerivaServer("https", source_hostname, credentials=source_creds)
    source_catalog = source_server.connect_ermrest(source_catalog_id)

    # Expand any ``Dataset`` RIDAnchors to include transitively
    # nested datasets. A bag rooted at a parent dataset is expected
    # to carry every nested dataset's content too — without this
    # expansion the walker would include ``Dataset_Dataset`` rows
    # whose ``Nested_Dataset`` value points outside the slice,
    # producing dangling FKs at load time.
    anchors = _expand_nested_dataset_anchors(anchors, source_catalog)

    # Build the bag. CatalogBagBuilder drives deriva-py's export
    # engine, which already handles paged ERMrest queries, MD5
    # manifest generation, and BDBag finalization. The subclass keeps
    # deriva-ml:File (by-reference rows, no hosted bytes) out of fetch.txt.
    builder = _CloneBagBuilder(
        catalog=source_catalog,
        anchors=anchors,
        output_dir=output_dir,
        policy=policy,
        producer="deriva_ml.catalog.clone_via_bag",
    )
    logger.info(
        "clone_via_bag: building bag at %s from source %s/%s",
        output_dir,
        source_hostname,
        source_catalog_id,
    )
    bag_path = builder.build()
    # CatalogBagBuilder archives the bag as ``{bag_path}.zip`` and
    # leaves only the zip on disk; materialize back into a directory
    # the loader can open.
    bag_path = _materialize_bag_dir(bag_path)

    # Materialize asset payloads when the policy will upload them.
    # An asset-uploading mode (``UPLOAD_IF_MISSING`` / ``UPLOAD_FORCE``)
    # requires the bytes to already be local; the loader's
    # ``validate_with_bag_state`` rejects the combination up front.
    # ``ROWS_ONLY`` skips this — the bag's row data alone is enough.
    if policy.asset_mode in (
        AssetMode.UPLOAD_IF_MISSING,
        AssetMode.UPLOAD_FORCE,
    ):
        _materialize_bag_assets(bag_path)

    # Connect to the destination catalog.
    dest_creds = dest_credential or get_credential(dest_hostname)
    dest_server = DerivaServer("https", dest_hostname, credentials=dest_creds)
    dest_catalog = dest_server.connect_ermrest(dest_catalog_id)

    # Load the bag into the destination. BagCatalogLoader walks
    # the bag's SQLAlchemy mirror in FK-safe order and applies
    # the policy's dangling_fk_strategy + asset_mode.
    logger.info(
        "clone_via_bag: loading bag into dest %s/%s",
        dest_hostname,
        dest_catalog_id,
    )
    with BagCatalogLoader(
        catalog=dest_catalog,
        bag=bag_path,
        policy=policy,
    ) as loader:
        report = loader.run()

    # Record the clone in the destination's provenance annotation.
    # Phase 1 of the split-phase model: metadata is copied; assets
    # carry source-server URLs (if policy.asset_mode is REFERENCES /
    # ROWS_ONLY) and are later moved by localize_assets which
    # updates the same annotation with the phase-2 stats.
    _record_clone_provenance(
        dest_catalog=dest_catalog,
        source_hostname=source_hostname,
        source_catalog_id=source_catalog_id,
        policy=policy,
        report=report,
    )

    return CloneViaBagResult(
        source_catalog_id=source_catalog_id,
        dest_catalog_id=dest_catalog_id,
        bag_path=bag_path,
        load_report=report,
    )


def _record_clone_provenance(
    *,
    dest_catalog: "ErmrestCatalog",
    source_hostname: str,
    source_catalog_id: str,
    policy: FKTraversalPolicy,
    report: Any,
) -> None:
    """Write a phase-1 clone provenance annotation on the destination.

    Best-effort: failures are logged but do not block the clone
    result. The annotation is later updated by
    :func:`~deriva_ml.catalog.localize.localize_assets` when phase
    two completes.

    Args:
        dest_catalog: Live ERMrest catalog handle for the destination.
        source_hostname: The hostname clone-via-bag pulled from.
        source_catalog_id: The catalog ID on that host.
        policy: The merged FKTraversalPolicy that drove the clone.
        report: deriva.bag :class:`LoadReport` from the load step.
            Typed ``Any`` to mirror :class:`CloneViaBagResult` — the
            field set used here is documented inline.
    """
    try:
        # Aggregate orphan stats per dangling_fk_strategy outcome.
        # LoadReport.table_stats[*].rows_skipped_orphan counts
        # rows deleted under DELETE; rows_nullified_orphan counts
        # rows whose FK was set NULL under NULLIFY.
        orphan_removed = 0
        orphan_nullified = 0
        for stats in report.table_stats.values():
            orphan_removed += getattr(stats, "rows_skipped_orphan", 0)
            orphan_nullified += getattr(stats, "rows_nullified_orphan", 0)

        clone_details = CloneDetails(
            source_hostname=source_hostname,
            source_catalog_id=source_catalog_id,
            orphan_strategy=str(policy.dangling_fk_strategy).split(".")[-1].lower(),
            asset_mode=str(policy.asset_mode).split(".")[-1].lower(),
            rows_copied=report.total_rows_inserted,
            orphan_rows_removed=orphan_removed,
            orphan_rows_nullified=orphan_nullified,
        )
        set_catalog_provenance(
            dest_catalog,
            creation_method=CatalogCreationMethod.CLONE,
            clone_details=clone_details,
        )
    except Exception as e:
        # set_catalog_provenance is already best-effort internally,
        # but the LoadReport access above can also fail on a mock or
        # an unexpected report shape. Don't let provenance write
        # failures break a successful clone.
        logger.warning("clone_via_bag: failed to write provenance: %s", e)


__all__ = ["CloneViaBagResult", "clone_via_bag"]
