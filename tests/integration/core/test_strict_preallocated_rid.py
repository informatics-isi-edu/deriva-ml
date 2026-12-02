"""Tests for the set_strict_preallocated_rid / is_strict_preallocated_rid helpers.

See Bug E.2 — the helpers manage the annotation
``tag:isrd.isi.edu,2026:strict-preallocated-rid`` on asset tables,
which opts the table into strict-mode RID checks during upload.
"""

from __future__ import annotations

import pytest

from deriva_ml.core.mixins.annotation import STRICT_PREALLOCATED_RID_TAG


class TestStrictPreallocatedRid:
    """Tests for strict-preallocated-RID annotation helpers.

    ``Execution_Asset`` is the built-in asset table used throughout. Each test
    has a private catalog, so state set here cannot leak into other tests.
    """

    def test_default_false_and_non_asset_rejected(self, empty_ml):
        """No annotation reads as False; non-asset tables (e.g. Workflow) cannot be marked strict."""
        from deriva_ml.core.exceptions import DerivaMLTableTypeError

        assert empty_ml.is_strict_preallocated_rid("Execution_Asset") is False
        with pytest.raises(DerivaMLTableTypeError):
            empty_ml.set_strict_preallocated_rid("Workflow", strict=True)

    def test_set_strict_true_then_false(self, empty_ml):
        """strict=True applies the annotation; strict=False removes it again."""
        empty_ml.set_strict_preallocated_rid("Execution_Asset", strict=True)
        table = empty_ml.model.name_to_table("Execution_Asset")
        assert table.annotations.get(STRICT_PREALLOCATED_RID_TAG) == {"strict": True}
        assert empty_ml.is_strict_preallocated_rid("Execution_Asset") is True

        empty_ml.set_strict_preallocated_rid("Execution_Asset", strict=False)
        table = empty_ml.model.name_to_table("Execution_Asset")
        assert STRICT_PREALLOCATED_RID_TAG not in table.annotations
        assert empty_ml.is_strict_preallocated_rid("Execution_Asset") is False

    @pytest.mark.parametrize(
        "planted",
        ["bogus", {"other": True}, {"strict": False}],
        ids=["non-dict", "strict-key-missing", "strict-false"],
    )
    def test_is_strict_false_for_malformed_or_negative_annotation(self, empty_ml, planted):
        """A non-dict value, a dict without ``strict``, or ``{"strict": false}`` all read as False."""
        table = empty_ml.model.name_to_table("Execution_Asset")
        table.annotations[STRICT_PREALLOCATED_RID_TAG] = planted
        assert empty_ml.is_strict_preallocated_rid("Execution_Asset") is False
