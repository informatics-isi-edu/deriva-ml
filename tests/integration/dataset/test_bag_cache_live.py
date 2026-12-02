"""Live tests for the dataset bag cache: download, hit, warm, invalidate, delete.

Merges the former ``test_dataset_caching``, ``test_deterministic_cache`` and the
cache parts of ``test_bag_api_coverage`` / ``test_download``, keeping each
distinct code path once. The cache key (``checksum`` in :class:`BagCacheIndex`)
is ``{spec_hash[:16]}_{snapshot}``; the bag lives at
``{cache_dir}/bags/{checksum}/Dataset_{rid}/`` (ADR-0012). Pure status-transition
tests need no server and live in ``tests/unit/dataset/test_bag_cache.py``.

Every test downloads into its own cache, so each uses ``demo_catalog`` (a
private copy); bag-reading tests that need no cache control are in
``test_bag_api_coverage`` and ``test_download`` on the shared ``demo_bag_ro``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from deriva.bag.cache_index import BagCacheIndex

from deriva_ml import DerivaML
from deriva_ml.dataset.aux_classes import VersionPart
from deriva_ml.dataset.bag_cache import BagCache, CacheStatus


def _index_checksums_for(ml: DerivaML, dataset_rid: str) -> list[str]:
    """Return the cached-bag checksums the index records for a dataset, newest first.

    Args:
        ml: The ``DerivaML`` whose ``cache_dir`` holds the index.
        dataset_rid: Dataset RID to look up.

    Returns:
        Checksums as recorded in the :class:`BagCacheIndex`.

    Example:
        >>> _index_checksums_for(ml, dataset.dataset_rid)  # doctest: +SKIP
    """
    with BagCacheIndex(ml.cache_dir) as index:
        return list(index.find_bags_for_rid(table="Dataset", rid=dataset_rid))


def _release_baseline(dataset, description: str):
    """Promote the demo dataset's dev row to a release so its snapshot is stable.

    Dev versions have ``Snapshot=NULL`` and do not participate in the cache key
    (ADR-0003), so cache-key tests need released versions.

    Args:
        dataset: Dataset whose current version may be a dev release.
        description: Release description.

    Returns:
        The (released) current version.

    Example:
        >>> v1 = _release_baseline(dataset, "baseline")  # doctest: +SKIP
    """
    if dataset.current_version.is_devrelease:
        dataset.release(bump=VersionPart.minor, description=description)
    return dataset.current_version


def test_download_populates_cache_and_second_download_hits_it(demo_catalog):
    """not_cached -> download -> cached_materialized; same key on re-download, no new entry."""
    ml = demo_catalog.ml
    dataset = demo_catalog.dataset_description.dataset
    version = dataset.current_version

    before = dataset.bag_info(version=version)
    # bag_info carries both size estimates and cache status.
    for key in ("total_rows", "total_asset_bytes", "tables", "status", "cache_path", "versions_cached"):
        assert key in before
    assert before["status"] == CacheStatus.not_cached.value

    bag1 = dataset.download_dataset_bag(version=version, use_minid=False)
    info = dataset.bag_info(version=version)
    assert info["status"] == CacheStatus.cached_materialized.value
    assert info["cache_path"] is not None

    # Checksum format is ``{spec_hash[:16]}_{snapshot}`` and the bag exists at the indexed location.
    checksums_after_first = _index_checksums_for(ml, dataset.dataset_rid)
    assert checksums_after_first, "download recorded no cache entry"
    spec_hash, _, snapshot = checksums_after_first[0].partition("_")
    assert len(spec_hash) == 16, f"spec_hash prefix should be 16 chars: {checksums_after_first[0]!r}"
    assert snapshot, "snapshot portion must not be empty"
    with BagCacheIndex(ml.cache_dir) as index:
        assert (index.bag_dir_for(checksums_after_first[0]) / f"Dataset_{dataset.dataset_rid}").exists()

    bag2 = dataset.download_dataset_bag(version=version, use_minid=False)
    assert bag2.dataset_rid == bag1.dataset_rid
    assert bag2.path == bag1.path
    assert _index_checksums_for(ml, dataset.dataset_rid) == checksums_after_first, (
        "second download must not create new cache entries"
    )
    assert dataset.bag_info(version=version)["status"] == CacheStatus.cached_materialized.value


def test_cache_warms_without_execution_and_download_reuses_it(demo_catalog):
    """cache() fills the cache without creating an execution; a later download is a hit."""
    ml = demo_catalog.ml
    dataset = demo_catalog.dataset_description.dataset
    version = dataset.current_version
    executions = ml.pathBuilder().schemas["deriva-ml"].tables["Execution"]

    count_before = len(list(executions.path.entities().fetch()))
    result = dataset.cache(version=version)
    assert result["status"] == CacheStatus.cached_materialized.value
    assert len(list(executions.path.entities().fetch())) == count_before

    checksums = _index_checksums_for(ml, dataset.dataset_rid)
    assert checksums
    assert dataset.bag_info(version=version)["cache_path"] is not None
    bag = dataset.download_dataset_bag(version=version, use_minid=False)
    assert bag.dataset_rid == dataset.dataset_rid
    assert _index_checksums_for(ml, dataset.dataset_rid) == checksums


def test_non_materialized_download_then_materialize_in_place(demo_catalog):
    """materialize=False lands under cache_dir and is readable; materialize() completes it in place.

    Post-ADR-0012 status comes from walking ``fetch.txt`` for missing files, so a
    non-materialized bag is ``cached_holey`` when it has unresolved entries and
    ``cached_materialized`` when it has none. Metadata-only bags still answer
    member, children and denormalize queries.
    """
    ml = demo_catalog.ml
    dataset = demo_catalog.dataset_description.dataset
    version = dataset.current_version

    info = dataset.cache(version=version, materialize=False)
    assert info["status"] in (CacheStatus.cached_holey.value, CacheStatus.cached_materialized.value)
    cache_path = Path(info["cache_path"])
    assert cache_path.exists()
    # Client-arm staging lives under cache_dir and leaves no client_export dir under working_dir.
    assert Path(ml.cache_dir) in cache_path.parents
    assert not (Path(ml.working_dir) / "client_export").exists()

    bag = dataset.download_dataset_bag(version=version, use_minid=False, materialize=False)
    assert isinstance(bag.list_dataset_members(), dict)
    assert isinstance(bag.list_dataset_children(), list)
    # Single table avoids FK path ambiguity in the demo schema.
    assert isinstance(bag.get_denormalized_as_dataframe(include_tables=["Image"]), pd.DataFrame)

    was_holey = not BagCache._is_fully_materialized(bag.path)
    assert (info["status"] == CacheStatus.cached_holey.value) == was_holey
    assert bag.materialize() is bag
    assert BagCache._is_fully_materialized(bag.path)
    assert dataset.bag_info(version=version)["status"] == CacheStatus.cached_materialized.value
    # materialize() on a materialized bag is a safe no-op.
    assert bag.materialize() is bag
    assert BagCache._is_fully_materialized(bag.path)


def test_non_default_cache_directory(demo_catalog, tmp_path):
    """A DerivaML built with ``cache_dir=`` stores the bag there."""
    dataset = demo_catalog.dataset_description.dataset
    custom_cache = tmp_path / "custom_cache"
    ml_custom = DerivaML(
        demo_catalog.hostname,
        str(demo_catalog.catalog_id),
        working_dir=tmp_path / "custom_workdir",
        cache_dir=custom_cache,
    )
    custom_dataset = ml_custom.lookup_dataset(dataset.dataset_rid)

    bag = custom_dataset.download_dataset_bag(version=dataset.current_version, use_minid=False)
    assert bag is not None

    result = BagCache(custom_cache).cache_status(dataset.dataset_rid)
    assert result["status"] != CacheStatus.not_cached.value
    assert result["cache_path"] is not None
    assert str(custom_cache) in str(result["cache_path"])


def test_released_versions_cached_separately(demo_catalog):
    """Each released version has its own cache entry, bag path and SQLite database."""
    ml = demo_catalog.ml
    dataset = demo_catalog.dataset_description.dataset

    v1 = _release_baseline(dataset, "v1 baseline")
    bag1 = dataset.download_dataset_bag(version=v1, use_minid=False)

    subjects = [s["RID"] for s in ml.pathBuilder().schemas[ml.default_schema].tables["Subject"].path.entities().fetch()]
    assert len(subjects) >= 2
    dataset.add_dataset_members(subjects[-2:])
    dataset.release(bump=VersionPart.minor, description="v2 with extra subjects")
    v2 = dataset.current_version
    assert str(v2) != str(v1)
    assert not v2.is_devrelease
    bag2 = dataset.download_dataset_bag(version=v2, use_minid=False)

    assert len(_index_checksums_for(ml, dataset.dataset_rid)) >= 2
    assert len(BagCache(ml.cache_dir).cache_status(dataset.dataset_rid)["versions_cached"]) >= 2
    assert bag1.model.bag_path != bag2.model.bag_path
    # The SQLite database follows the bag checksum, so versions never share one.
    assert bag1.model.database_dir != bag2.model.database_dir


def test_deleting_cache_forces_redownload(demo_catalog):
    """Deleting the bag directories makes status not_cached; re-download restores it.

    The index entry survives but the directory is gone, which
    :meth:`BagCache.cache_status` reports as ``not_cached``.
    """
    ml = demo_catalog.ml
    dataset = demo_catalog.dataset_description.dataset
    version = dataset.current_version

    dataset.download_dataset_bag(version=version, use_minid=False)
    assert dataset.bag_info(version=version)["status"] == CacheStatus.cached_materialized.value

    shutil.rmtree(ml.cache_dir / "bags")
    assert dataset.bag_info(version=version)["status"] == CacheStatus.not_cached.value

    assert dataset.download_dataset_bag(version=version, use_minid=False) is not None
    assert dataset.bag_info(version=version)["status"] == CacheStatus.cached_materialized.value


def test_decoy_cache_entries_with_wrong_spec_hash_not_matched(demo_catalog):
    """Only an exact ``{spec_hash}_{snapshot}`` match is a cache hit.

    Regression: the Tier-1 lookup once matched on snapshot alone, so a bag built
    under an older spec_hash (e.g. before a table was added to the traversal)
    was returned as a hit. Decoys recorded for the same dataset RID and snapshot
    but a different spec_hash must be ignored. Needs a released version: dev
    versions have ``Snapshot=NULL`` and do not participate in the cache.
    """
    ml = demo_catalog.ml
    dataset = demo_catalog.dataset_description.dataset
    version = _release_baseline(dataset, "cache test baseline")

    # str-vs-str: DatasetVersion's __eq__ against a bare string returns NotImplemented.
    record = next(v for v in dataset.dataset_history() if str(v.dataset_version) == str(version))
    snapshot = record.snapshot

    for spec_hash in ("0000000000000000", "deadbeefdeadbeef"):
        checksum = f"{spec_hash}_{snapshot}"
        with BagCacheIndex(ml.cache_dir) as index:
            decoy_dir = index.bag_dir_for(checksum) / f"Dataset_{dataset.dataset_rid}"
            decoy_dir.mkdir(parents=True, exist_ok=True)
            (decoy_dir / "DECOY").touch()
            index.record(checksum=checksum, anchors=[("Dataset", dataset.dataset_rid)])

    bag = dataset.download_dataset_bag(version=version, use_minid=False)
    assert not (bag.model.bag_path / "DECOY").exists(), "a decoy with the wrong spec_hash was returned as a cache hit"
