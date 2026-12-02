"""End-to-end TensorFlow adapter test using a real bag fixture.

Gated on tensorflow being importable. Uses the shared demo_bag_ro fixture
(the materialized demo top dataset), then iterates under tf.data.Dataset.batch().prefetch().
"""

from __future__ import annotations

import pytest

tf = pytest.importorskip("tensorflow")


def test_bag_to_tf_dataset_yields_batches(demo_bag_ro):
    bag = demo_bag_ro

    ds = bag.as_tf_dataset(
        element_type="Image",
        sample_loader=lambda p, row: tf.constant([1.0, 2.0, 3.0]),
        targets=None,  # unlabeled — just exercise the plumbing
    )
    ds = ds.batch(2).prefetch(2)
    batches = list(ds)
    assert len(batches) > 0
    # Unlabeled dataset yields (sample, rid); batching gives a
    # (sample_batch, rid_batch) tuple. The sample batch carries the batch dim.
    sample_batch, rid_batch = batches[0]
    assert sample_batch.shape[0] <= 2
    assert rid_batch.shape[0] == sample_batch.shape[0]


def test_as_tf_dataset_enumerates_fk_reachable_images(demo_bag_ro):
    """The tf adapter enumerates the SAME element set as the shared FK-reachable
    core (resolve_element_rids / resolve_reachable_rows) that restructure_assets
    uses — Images reachable via Subject -> ... -> Image, not just direct members.

    Regression for the bug where as_tf_dataset enumerated via
    list_dataset_members (direct + nested only) and missed FK-reachable assets.
    """
    from deriva_ml.dataset.target_resolution import (
        resolve_element_rids,
        resolve_reachable_rows,
    )

    bag = demo_bag_ro

    # The shared core (what restructure_assets delegates to) is the oracle.
    expected = set(resolve_element_rids(bag, "Image", reachable=True))
    assert expected, "fixture bag must contain FK-reachable Image rows"

    # The adapter must yield exactly that RID set (RID is the last tuple value).
    ds = bag.as_tf_dataset(
        element_type="Image",
        sample_loader=lambda p, row: tf.constant([0.0]),
        targets=None,
    )
    yielded = {rid for *_rest, rid in ds.as_numpy_iterator()}
    # tf surfaces the RID as bytes through the generator; normalize to str.
    yielded = {r.decode() if isinstance(r, bytes) else r for r in yielded}
    assert yielded == expected

    # resolve_reachable_rows (un-deduped rows) dedups to the same RID set.
    row_rids = {r["RID"] for r in resolve_reachable_rows(bag, "Image")}
    assert row_rids == expected

    # Opt-out: reachable=False yields the direct-member RID set.
    direct = set(resolve_element_rids(bag, "Image", reachable=False))
    ds_direct = bag.as_tf_dataset(
        element_type="Image",
        sample_loader=lambda p, row: tf.constant([0.0]),
        targets=None,
        reachable=False,
    )
    yielded_direct = {rid for *_rest, rid in ds_direct.as_numpy_iterator()}
    yielded_direct = {r.decode() if isinstance(r, bytes) else r for r in yielded_direct}
    assert yielded_direct == direct

    # The bug: FK-reachable enumeration surfaces Images (reachable via the
    # nested Subject datasets) that direct-membership recursion misses. On this
    # fixture, reachable finds strictly more than direct.
    assert direct <= expected
    assert len(expected) > len(direct)
