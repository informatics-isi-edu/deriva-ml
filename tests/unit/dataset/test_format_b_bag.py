"""Tests for Format-B (rid-set) bag generation that need no catalog."""

import pytest  # noqa: F401

from deriva_ml.dataset.bag_builder import _rid_sets_from_reachability


def test_rid_sets_from_reachability_tuple_keys_and_drops_vocab():
    # reached: (schema, table) -> [fk_path, ...]  (paths irrelevant here)
    reached = {
        ("eye-ai", "Image"): [()],
        ("eye-ai", "Subject"): [()],
        ("deriva-ml", "Asset_Role"): [()],  # vocab
    }
    rids_by_table = {
        "Image": {"r1", "r2"},
        "Subject": {"s1"},
        "Asset_Role": {"Input", "Output"},  # bare names; vocab
    }
    vocab_tables = {("deriva-ml", "Asset_Role")}
    result = _rid_sets_from_reachability(reached, rids_by_table, vocab_tables)
    # Tuple-keyed, vocab dropped, RID lists sorted for determinism.
    assert result == {
        ("eye-ai", "Image"): ["r1", "r2"],
        ("eye-ai", "Subject"): ["s1"],
    }


def test_rid_sets_from_reachability_missing_table_is_empty_list():
    """A reached non-vocab table with no RID-set entry maps to []."""
    reached = {("S", "T"): [()]}
    result = _rid_sets_from_reachability(reached, {}, set())
    assert result == {("S", "T"): []}


def test_compute_rid_sets_method_exists():
    from deriva_ml.dataset.bag_builder import DatasetBagBuilder

    assert hasattr(DatasetBagBuilder, "_compute_rid_sets")


def test_compute_rid_sets_carries_from_model_and_reachability():
    """The shared helper owns the from_model fix and the reachability call."""
    import inspect

    from deriva_ml.dataset.bag_builder import DatasetBagBuilder

    src = inspect.getsource(DatasetBagBuilder._compute_rid_sets)
    assert "from_model" in src
    assert "compute_reachability" in src
    assert "_rid_sets_from_reachability" in src


def test_estimate_delegates_to_compute_rid_sets():
    """estimate_bag_size delegates the reachability assembly (no longer inlines
    its own from_model fetch closure)."""
    import inspect

    from deriva_ml.dataset.dataset import Dataset

    src = inspect.getsource(Dataset.estimate_bag_size)
    assert "_compute_rid_sets" in src
    # The from_model closure now lives in the shared helper, not the estimate.
    assert "datapath.from_model" not in src


def test_catalog_bag_builder_accepts_rid_sets():
    """_catalog_bag_builder forwards an opt-in rid_sets to CatalogBagBuilder."""
    import inspect

    from deriva_ml.dataset.bag_builder import DatasetBagBuilder

    sig = inspect.signature(DatasetBagBuilder._catalog_bag_builder)
    assert "rid_sets" in sig.parameters
    assert sig.parameters["rid_sets"].default is None


def test_build_bag_uses_rid_sets():
    """build_bag computes rid_sets and passes them to the CatalogBagBuilder."""
    import inspect

    from deriva_ml.dataset.bag_builder import DatasetBagBuilder

    src = inspect.getsource(DatasetBagBuilder.build_bag)
    assert "_compute_rid_sets" in src
    assert "rid_sets=" in src


def test_compute_rid_sets_threads_reachability_concurrency():
    """_compute_rid_sets accepts reachability_concurrency (default 8) and
    forwards it to compute_reachability as max_workers, so the estimate and
    both bag-gen paths can opt into parallel edge-table fetches."""
    import inspect

    from deriva_ml.dataset.bag_builder import DatasetBagBuilder

    sig = inspect.signature(DatasetBagBuilder._compute_rid_sets)
    assert "reachability_concurrency" in sig.parameters
    assert sig.parameters["reachability_concurrency"].default == 8

    src = inspect.getsource(DatasetBagBuilder._compute_rid_sets)
    assert "max_workers=reachability_concurrency" in src


def test_public_entry_points_expose_reachability_concurrency():
    """The dataset-bag entry points surface reachability_concurrency (default 8)
    so callers can tune the parallel edge-table fetch. download_dataset_bag /
    cache run the same reachability work (via the download spec) as the
    estimate, so they must expose the knob too."""
    import inspect

    from deriva_ml.dataset.dataset import Dataset

    for name in ("estimate_bag_size", "bag_info", "download_dataset_bag", "cache"):
        sig = inspect.signature(getattr(Dataset, name))
        assert "reachability_concurrency" in sig.parameters, name
        assert sig.parameters["reachability_concurrency"].default == 8, name


def test_get_and_create_minid_thread_reachability_concurrency():
    """get_dataset_minid / create_dataset_minid accept reachability_concurrency
    and forward it to generate_dataset_download_spec, so the download path runs
    the reachability fetch at the caller's chosen concurrency."""
    import inspect

    from deriva_ml.dataset import bag_download

    for fn_name in ("get_dataset_minid", "create_dataset_minid"):
        fn = getattr(bag_download, fn_name)
        sig = inspect.signature(fn)
        assert "reachability_concurrency" in sig.parameters, fn_name
        assert sig.parameters["reachability_concurrency"].default == 8, fn_name
        src = inspect.getsource(fn)
        assert "reachability_concurrency=reachability_concurrency" in src, fn_name


def test_build_and_spec_expose_reachability_concurrency():
    """build_bag and generate_dataset_download_spec accept and forward
    reachability_concurrency to _compute_rid_sets."""
    import inspect

    from deriva_ml.dataset.bag_builder import DatasetBagBuilder

    for name in ("build_bag", "generate_dataset_download_spec"):
        sig = inspect.signature(getattr(DatasetBagBuilder, name))
        assert "reachability_concurrency" in sig.parameters, name
        assert sig.parameters["reachability_concurrency"].default == 8, name
        src = inspect.getsource(getattr(DatasetBagBuilder, name))
        assert "reachability_concurrency=reachability_concurrency" in src, name


def test_download_mixin_forwards_datasetspec_reachability_concurrency():
    """The spec-driven DerivaML mixins must forward
    DatasetSpec.reachability_concurrency to the Dataset method — otherwise the
    DatasetSpec field is silently ignored on that path."""
    import inspect

    from deriva_ml.core.mixins.dataset import DatasetMixin

    # Every mixin wrapper that takes a DatasetSpec and triggers a reachability
    # fetch must forward the spec's reachability_concurrency.
    for name in ("download_dataset_bag", "cache_dataset", "estimate_bag_size", "bag_info"):
        src = inspect.getsource(getattr(DatasetMixin, name))
        assert "reachability_concurrency=dataset.reachability_concurrency" in src, name


def test_adapters_enumerate_via_resolve_element_rids():
    """Both builders enumerate elements via the shared resolve_element_rids
    (FK-reachable), not list_dataset_members directly, and expose `reachable`."""
    import inspect

    from deriva_ml.dataset import tf_adapter, torch_adapter

    for mod, fn in ((tf_adapter, "build_tf_dataset"), (torch_adapter, "build_torch_dataset")):
        src = inspect.getsource(getattr(mod, fn))
        assert "resolve_element_rids" in src, fn
        # The old direct-members enumeration is gone.
        assert "members_by_type[element_type]" not in src, fn
        sig = inspect.signature(getattr(mod, fn))
        assert "reachable" in sig.parameters, fn
        assert sig.parameters["reachable"].default is True, fn


def test_public_adapter_methods_expose_reachable():
    """DatasetBag.as_torch_dataset / as_tf_dataset expose `reachable=True`
    so callers can opt out of FK-reachable enumeration."""
    import inspect

    from deriva_ml.dataset.dataset_bag import DatasetBag

    for name in ("as_torch_dataset", "as_tf_dataset"):
        sig = inspect.signature(getattr(DatasetBag, name))
        assert "reachable" in sig.parameters, name
        assert sig.parameters["reachable"].default is True, name
