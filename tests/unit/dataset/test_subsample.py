"""Server-free tests for the ``subsample`` argument validation.

The live-catalog ``subsample`` tests are in
``tests/integration/dataset/test_subsample.py``.
"""

from __future__ import annotations

import pytest

from deriva_ml.dataset.split import _validate_subsample_inputs


class TestValidateSubsampleInputs:
    """``_validate_subsample_inputs`` argument-shape rules."""

    def test_default_partition_by_element_when_row_per_omitted(self):
        result = _validate_subsample_inputs(
            size=100,
            stratify_by_column=None,
            include_tables=None,
            row_per=None,
            element_table="Image",
            partition_by=None,
        )
        assert result == "element"

    def test_partition_by_required_when_row_per_differs_from_element_table(self):
        with pytest.raises(ValueError) as exc:
            _validate_subsample_inputs(
                size=100,
                stratify_by_column="Image_Class.Name",
                include_tables=["Image", "Image_Class"],
                row_per="Execution_Image_Image_Class",
                element_table="Image",
                partition_by=None,
            )
        msg = str(exc.value)
        assert "partition_by" in msg
        assert "'element'" in msg
        assert "'row'" in msg

    def test_stratify_without_include_tables_raises(self):
        with pytest.raises(ValueError, match="include_tables is required"):
            _validate_subsample_inputs(
                size=100,
                stratify_by_column="Image_Class.Name",
                include_tables=None,
                row_per=None,
                element_table="Image",
                partition_by=None,
            )

    def test_size_negative_raises(self):
        with pytest.raises(ValueError, match="size must be"):
            _validate_subsample_inputs(
                size=-1,
                stratify_by_column=None,
                include_tables=None,
                row_per=None,
                element_table="Image",
                partition_by=None,
            )

    def test_size_zero_raises(self):
        with pytest.raises(ValueError, match="size must be"):
            _validate_subsample_inputs(
                size=0,
                stratify_by_column=None,
                include_tables=None,
                row_per=None,
                element_table="Image",
                partition_by=None,
            )

    def test_size_fraction_at_zero_raises(self):
        with pytest.raises(ValueError, match="size must be"):
            _validate_subsample_inputs(
                size=0.0,
                stratify_by_column=None,
                include_tables=None,
                row_per=None,
                element_table="Image",
                partition_by=None,
            )

    def test_size_fraction_at_one_raises(self):
        with pytest.raises(ValueError, match="size must be"):
            _validate_subsample_inputs(
                size=1.0,
                stratify_by_column=None,
                include_tables=None,
                row_per=None,
                element_table="Image",
                partition_by=None,
            )

    def test_size_fractional_in_range_ok(self):
        result = _validate_subsample_inputs(
            size=0.5,
            stratify_by_column=None,
            include_tables=None,
            row_per=None,
            element_table="Image",
            partition_by=None,
        )
        assert result == "element"
