"""Unit test for the ``Dataset._estimate_csv_bytes`` static helper (no catalog needed).

The union/assembly logic is covered in ``tests/unit/dataset/test_estimate_helpers.py``;
the live exactness guard is ``tests/integration/dataset/test_estimate_bag_size.py``.
"""

from __future__ import annotations


class TestEstimateCsvBytesStatic:
    """Unit tests for the ``Dataset._estimate_csv_bytes`` static method."""

    def test_estimate_csv_bytes_static(self):
        """``_estimate_csv_bytes`` scales the sample's average row size by the
        total row count and returns 0 for an empty sample."""
        from deriva_ml.dataset.dataset import Dataset

        # No rows -> 0
        assert Dataset._estimate_csv_bytes([], 0) == 0

        # Some rows
        sample = [
            {"RID": "A", "Name": "Alice", "Score": 95},
            {"RID": "B", "Name": "Bob", "Score": 87},
        ]
        result = Dataset._estimate_csv_bytes(sample, 1000)
        assert result > 0
        # Should be roughly: header + 1000 * avg_row_size
        # Each row is ~15-20 bytes in CSV, so total ~15-20KB
        assert 10000 < result < 50000
