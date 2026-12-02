"""Server-free tests for dataset splitting functionality.

Tests cover:
- _resolve_sizes: size conversion logic
- random_split: deterministic random splitting
- stratified_split: class-distribution-preserving splits
- split_dataset denormalization plumbing (stubbed dataset, no catalog)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from deriva_ml.dataset.split import (
    SelectionFunction,
    SplitResult,
    _resolve_sizes,
    random_split,
    split_dataset,
    stratified_split,
)

try:
    import sklearn  # noqa: F401

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

requires_sklearn = pytest.mark.skipif(not HAS_SKLEARN, reason="scikit-learn not installed")


# =============================================================================
# Unit Tests: _resolve_sizes
# =============================================================================


class TestResolveSizes:
    """Tests for the _resolve_sizes helper function."""

    def test_fraction_test_size(self):
        """Test fractional test_size with complement train_size."""
        result = _resolve_sizes(100, test_size=0.2, train_size=None)
        assert result == {"Training": 80, "Testing": 20}

    def test_integer_test_size(self):
        """Test absolute integer test_size."""
        result = _resolve_sizes(100, test_size=30, train_size=None)
        assert result == {"Training": 70, "Testing": 30}

    def test_both_fractions(self):
        """Test both sizes as fractions."""
        result = _resolve_sizes(100, test_size=0.3, train_size=0.5)
        assert result == {"Training": 50, "Testing": 30}

    def test_both_integers(self):
        """Test both sizes as absolute integers."""
        result = _resolve_sizes(100, test_size=20, train_size=60)
        assert result == {"Training": 60, "Testing": 20}

    def test_fraction_rounding(self):
        """Test that fractional sizes round correctly."""
        result = _resolve_sizes(10, test_size=0.3, train_size=None)
        assert result == {"Training": 7, "Testing": 3}

    def test_exceeds_total_raises(self):
        """Test that sizes exceeding total raise ValueError."""
        with pytest.raises(ValueError, match="exceeds total dataset size"):
            _resolve_sizes(100, test_size=60, train_size=60)

    def test_zero_test_size_raises(self):
        """Test that zero-resulting sizes raise ValueError."""
        with pytest.raises(ValueError):
            _resolve_sizes(100, test_size=0.0, train_size=None)

    def test_negative_test_size_raises(self):
        """Test that negative test_size raises ValueError."""
        with pytest.raises(ValueError):
            _resolve_sizes(100, test_size=-0.1, train_size=None)

    def test_small_dataset(self):
        """Test with a very small dataset."""
        result = _resolve_sizes(2, test_size=1, train_size=1)
        assert result == {"Training": 1, "Testing": 1}

    def test_train_size_complement(self):
        """Test that train_size=None gives the full complement."""
        result = _resolve_sizes(1000, test_size=0.1, train_size=None)
        assert result == {"Training": 900, "Testing": 100}

    def test_three_way_fractions(self):
        """Test three-way split with fractional sizes."""
        result = _resolve_sizes(100, test_size=0.2, val_size=0.1)
        assert result == {"Training": 70, "Testing": 20, "Validation": 10}

    def test_three_way_integers(self):
        """Test three-way split with absolute sizes."""
        result = _resolve_sizes(100, test_size=20, val_size=10, train_size=60)
        assert result == {"Training": 60, "Testing": 20, "Validation": 10}

    def test_three_way_complement(self):
        """Test three-way split with train_size as complement."""
        result = _resolve_sizes(100, test_size=20, val_size=10)
        assert result == {"Training": 70, "Testing": 20, "Validation": 10}

    def test_three_way_exceeds_total_raises(self):
        """Test that three-way sizes exceeding total raise ValueError."""
        with pytest.raises(ValueError, match="exceeds total dataset size"):
            _resolve_sizes(100, test_size=50, val_size=30, train_size=30)

    def test_val_size_zero_raises(self):
        """Test that zero val_size raises ValueError."""
        with pytest.raises(ValueError):
            _resolve_sizes(100, test_size=0.2, val_size=0.0)

    def test_no_val_size_returns_two_partitions(self):
        """Test that val_size=None returns only Training and Testing."""
        result = _resolve_sizes(100, test_size=0.2)
        assert "Validation" not in result
        assert set(result.keys()) == {"Training", "Testing"}

    def test_val_size_returns_three_partitions(self):
        """Test that val_size provided returns three partitions."""
        result = _resolve_sizes(100, test_size=0.2, val_size=0.1)
        assert set(result.keys()) == {"Training", "Testing", "Validation"}

    def test_float_ge_one_treated_as_count(self):
        """Test that float >= 1.0 is treated as absolute count."""
        result = _resolve_sizes(100, test_size=20.0, train_size=None)
        assert result == {"Training": 80, "Testing": 20}

    def test_mixed_fraction_and_integer(self):
        """Test mixing fraction test_size with integer train_size."""
        result = _resolve_sizes(100, test_size=0.2, train_size=50)
        assert result == {"Training": 50, "Testing": 20}

    def test_train_size_zero_remainder_raises(self):
        """Test that sizes leaving no training samples raise ValueError."""
        with pytest.raises(ValueError):
            _resolve_sizes(10, test_size=5, val_size=5)

    def test_three_way_mixed_types(self):
        """Test three-way split mixing fractions and integers."""
        result = _resolve_sizes(100, test_size=0.1, val_size=10)
        assert result == {"Training": 80, "Testing": 10, "Validation": 10}

    def test_negative_val_size_raises(self):
        """Test that negative val_size raises ValueError."""
        with pytest.raises(ValueError):
            _resolve_sizes(100, test_size=0.2, val_size=-5)


# =============================================================================
# Unit Tests: random_split
# =============================================================================


class TestRandomSplit:
    """Tests for the random_split selection function."""

    def test_correct_sizes(self):
        """Test that output arrays have correct sizes."""
        df = pd.DataFrame({"x": range(100)})
        result = random_split(df, partition_sizes={"Training": 70, "Testing": 30}, seed=42)
        assert len(result["Training"]) == 70
        assert len(result["Testing"]) == 30

    def test_no_overlap(self):
        """Test that train and test indices don't overlap."""
        df = pd.DataFrame({"x": range(100)})
        result = random_split(df, partition_sizes={"Training": 70, "Testing": 30}, seed=42)
        assert len(set(result["Training"]) & set(result["Testing"])) == 0

    def test_deterministic(self):
        """Test that same seed produces same result."""
        df = pd.DataFrame({"x": range(100)})
        r1 = random_split(df, partition_sizes={"Training": 70, "Testing": 30}, seed=42)
        r2 = random_split(df, partition_sizes={"Training": 70, "Testing": 30}, seed=42)
        np.testing.assert_array_equal(r1["Training"], r2["Training"])
        np.testing.assert_array_equal(r1["Testing"], r2["Testing"])

    def test_different_seeds(self):
        """Test that different seeds produce different results."""
        df = pd.DataFrame({"x": range(100)})
        r1 = random_split(df, partition_sizes={"Training": 70, "Testing": 30}, seed=42)
        r2 = random_split(df, partition_sizes={"Training": 70, "Testing": 30}, seed=99)
        assert not np.array_equal(r1["Training"], r2["Training"])

    def test_subset_of_total(self):
        """Test splitting a subset of a larger dataset."""
        df = pd.DataFrame({"x": range(100)})
        result = random_split(df, partition_sizes={"Training": 20, "Testing": 10}, seed=42)
        assert len(result["Training"]) == 20
        assert len(result["Testing"]) == 10
        all_indices = np.concatenate([result["Training"], result["Testing"]])
        assert all(0 <= i < 100 for i in all_indices)

    def test_valid_indices(self):
        """Test that all indices are valid DataFrame indices."""
        df = pd.DataFrame({"x": range(50)})
        result = random_split(df, partition_sizes={"Training": 30, "Testing": 20}, seed=42)
        all_idx = np.concatenate([result["Training"], result["Testing"]])
        assert all(0 <= i < len(df) for i in all_idx)

    def test_conforms_to_protocol(self):
        """Test that random_split conforms to SelectionFunction protocol."""
        assert isinstance(random_split, SelectionFunction)

    def test_three_way_split(self):
        """Test three-way random split."""
        df = pd.DataFrame({"x": range(100)})
        result = random_split(
            df,
            partition_sizes={"Training": 60, "Validation": 20, "Testing": 20},
            seed=42,
        )
        assert len(result["Training"]) == 60
        assert len(result["Validation"]) == 20
        assert len(result["Testing"]) == 20

        # No overlap between any pair
        all_sets = [set(result[k]) for k in result]
        for i in range(len(all_sets)):
            for j in range(i + 1, len(all_sets)):
                assert len(all_sets[i] & all_sets[j]) == 0

    def test_three_way_valid_indices(self):
        """Test that all indices in three-way split are valid."""
        df = pd.DataFrame({"x": range(50)})
        result = random_split(
            df,
            partition_sizes={"Training": 30, "Validation": 10, "Testing": 10},
            seed=42,
        )
        all_idx = np.concatenate(list(result.values()))
        assert all(0 <= i < len(df) for i in all_idx)

    def test_single_element_partitions(self):
        """Test splitting into partitions with a single element each."""
        df = pd.DataFrame({"x": range(10)})
        result = random_split(df, partition_sizes={"Training": 1, "Testing": 1}, seed=42)
        assert len(result["Training"]) == 1
        assert len(result["Testing"]) == 1
        assert result["Training"][0] != result["Testing"][0]

    def test_full_dataset_usage(self):
        """Test that using all elements covers the entire dataset."""
        df = pd.DataFrame({"x": range(20)})
        result = random_split(df, partition_sizes={"Training": 14, "Testing": 6}, seed=42)
        all_idx = set(result["Training"]) | set(result["Testing"])
        assert all_idx == set(range(20))

    def test_three_way_deterministic(self):
        """Test that three-way split is deterministic with same seed."""
        df = pd.DataFrame({"x": range(100)})
        sizes = {"Training": 60, "Validation": 20, "Testing": 20}
        r1 = random_split(df, partition_sizes=sizes, seed=42)
        r2 = random_split(df, partition_sizes=sizes, seed=42)
        for name in sizes:
            np.testing.assert_array_equal(r1[name], r2[name])


# =============================================================================
# Unit Tests: stratified_split
# =============================================================================


@requires_sklearn
class TestStratifiedSplit:
    """Tests for the stratified_split factory function."""

    def test_correct_sizes(self):
        """Test that output arrays have correct sizes."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 50 + ["B"] * 50,
                "value": range(100),
            }
        )
        selector = stratified_split("label")
        result = selector(df, partition_sizes={"Training": 70, "Testing": 30}, seed=42)
        assert len(result["Training"]) == 70
        assert len(result["Testing"]) == 30

    def test_maintains_distribution(self):
        """Test that class distribution is preserved."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 60 + ["B"] * 40,
                "value": range(100),
            }
        )
        selector = stratified_split("label")
        result = selector(df, partition_sizes={"Training": 80, "Testing": 20}, seed=42)

        train_labels = df.iloc[result["Training"]]["label"]
        test_labels = df.iloc[result["Testing"]]["label"]

        train_a_frac = (train_labels == "A").sum() / len(train_labels)
        test_a_frac = (test_labels == "A").sum() / len(test_labels)

        assert abs(train_a_frac - 0.6) < 0.1
        assert abs(test_a_frac - 0.6) < 0.1

    def test_no_overlap(self):
        """Test that train and test indices don't overlap."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 50 + ["B"] * 50,
            }
        )
        selector = stratified_split("label")
        result = selector(df, partition_sizes={"Training": 70, "Testing": 30}, seed=42)
        assert len(set(result["Training"]) & set(result["Testing"])) == 0

    def test_deterministic(self):
        """Test that same seed produces same result."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 50 + ["B"] * 50,
            }
        )
        selector = stratified_split("label")
        r1 = selector(df, partition_sizes={"Training": 70, "Testing": 30}, seed=42)
        r2 = selector(df, partition_sizes={"Training": 70, "Testing": 30}, seed=42)
        np.testing.assert_array_equal(sorted(r1["Training"]), sorted(r2["Training"]))
        np.testing.assert_array_equal(sorted(r1["Testing"]), sorted(r2["Testing"]))

    def test_missing_column_raises(self):
        """Test that missing stratification column raises ValueError."""
        df = pd.DataFrame({"x": range(10)})
        selector = stratified_split("nonexistent")
        with pytest.raises(ValueError, match="not found in denormalized DataFrame"):
            selector(df, partition_sizes={"Training": 7, "Testing": 3}, seed=42)

    def test_exceeds_total_raises(self):
        """Test that requesting more than available raises ValueError."""
        df = pd.DataFrame({"label": ["A"] * 5 + ["B"] * 5})
        selector = stratified_split("label")
        with pytest.raises(ValueError, match="Requested .* samples but dataset has"):
            selector(df, partition_sizes={"Training": 8, "Testing": 5}, seed=42)

    def test_subset_of_total(self):
        """Test stratified split with fewer samples than total."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 50 + ["B"] * 50,
            }
        )
        selector = stratified_split("label")
        result = selector(df, partition_sizes={"Training": 30, "Testing": 10}, seed=42)
        assert len(result["Training"]) == 30
        assert len(result["Testing"]) == 10

    def test_conforms_to_protocol(self):
        """Test that returned function conforms to SelectionFunction protocol."""
        selector = stratified_split("label")
        assert isinstance(selector, SelectionFunction)

    def test_multiclass(self):
        """Test with more than two classes."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 30 + ["B"] * 30 + ["C"] * 30 + ["D"] * 10,
            }
        )
        selector = stratified_split("label")
        result = selector(df, partition_sizes={"Training": 80, "Testing": 20}, seed=42)
        assert len(result["Training"]) == 80
        assert len(result["Testing"]) == 20

        # All classes should be represented in both splits
        train_classes = set(df.iloc[result["Training"]]["label"])
        test_classes = set(df.iloc[result["Testing"]]["label"])
        assert train_classes == {"A", "B", "C", "D"}
        assert test_classes == {"A", "B", "C", "D"}

    def test_three_way_split(self):
        """Test three-way stratified split."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 60 + ["B"] * 40,
            }
        )
        selector = stratified_split("label")
        result = selector(
            df,
            partition_sizes={"Training": 60, "Validation": 20, "Testing": 20},
            seed=42,
        )
        assert len(result["Training"]) == 60
        assert len(result["Validation"]) == 20
        assert len(result["Testing"]) == 20

        # No overlap between any pair
        all_sets = [set(result[k]) for k in result]
        for i in range(len(all_sets)):
            for j in range(i + 1, len(all_sets)):
                assert len(all_sets[i] & all_sets[j]) == 0

    def test_three_way_maintains_distribution(self):
        """Test that three-way split preserves class distribution."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 60 + ["B"] * 40,
            }
        )
        selector = stratified_split("label")
        result = selector(
            df,
            partition_sizes={"Training": 60, "Validation": 20, "Testing": 20},
            seed=42,
        )

        for name in ["Training", "Validation", "Testing"]:
            labels = df.iloc[result[name]]["label"]
            a_frac = (labels == "A").sum() / len(labels)
            assert abs(a_frac - 0.6) < 0.15, f"{name} has A fraction {a_frac}, expected ~0.6"

    def test_three_way_multiclass_distribution(self):
        """Test three-way stratified split with many classes preserves distribution."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 40 + ["B"] * 30 + ["C"] * 20 + ["D"] * 10,
            }
        )
        selector = stratified_split("label")
        result = selector(
            df,
            partition_sizes={"Training": 60, "Validation": 20, "Testing": 20},
            seed=42,
        )

        # All classes represented in every partition
        for name in ["Training", "Validation", "Testing"]:
            classes = set(df.iloc[result[name]]["label"])
            assert classes == {"A", "B", "C", "D"}, f"{name} missing classes: {classes}"

    def test_three_way_subset(self):
        """Test three-way stratified split using a subset of total data."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 50 + ["B"] * 50,
            }
        )
        selector = stratified_split("label")
        result = selector(
            df,
            partition_sizes={"Training": 30, "Validation": 10, "Testing": 10},
            seed=42,
        )
        assert len(result["Training"]) == 30
        assert len(result["Validation"]) == 10
        assert len(result["Testing"]) == 10

        # No overlap between any pair
        all_sets = [set(result[k]) for k in result]
        for i in range(len(all_sets)):
            for j in range(i + 1, len(all_sets)):
                assert len(all_sets[i] & all_sets[j]) == 0

    def test_different_seeds(self):
        """Test that different seeds produce different stratified splits."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 50 + ["B"] * 50,
            }
        )
        selector = stratified_split("label")
        r1 = selector(df, partition_sizes={"Training": 70, "Testing": 30}, seed=42)
        r2 = selector(df, partition_sizes={"Training": 70, "Testing": 30}, seed=99)
        assert set(r1["Training"]) != set(r2["Training"])

    # =========================================================================
    # stratify_missing policy tests
    # =========================================================================

    def test_missing_error_raises_on_nulls(self):
        """Test that missing='error' (default) raises on null values."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 5 + [None] * 3 + ["B"] * 2,
            }
        )
        selector = stratified_split("label", missing="error")
        with pytest.raises(ValueError, match="3 missing values"):
            selector(df, partition_sizes={"Training": 7, "Testing": 3}, seed=42)

    def test_missing_error_reports_percentage(self):
        """Test that the error message includes the percentage of nulls."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 5 + [None] * 5,
            }
        )
        selector = stratified_split("label", missing="error")
        with pytest.raises(ValueError, match="50.0%"):
            selector(df, partition_sizes={"Training": 7, "Testing": 3}, seed=42)

    def test_missing_error_no_nulls_succeeds(self):
        """Test that missing='error' succeeds when no nulls present."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 50 + ["B"] * 50,
            }
        )
        selector = stratified_split("label", missing="error")
        result = selector(df, partition_sizes={"Training": 70, "Testing": 30}, seed=42)
        assert len(result["Training"]) == 70
        assert len(result["Testing"]) == 30

    def test_missing_drop_excludes_nulls(self):
        """Test that missing='drop' excludes rows with null values."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 40 + ["B"] * 40 + [None] * 20,
            }
        )
        selector = stratified_split("label", missing="drop")
        result = selector(df, partition_sizes={"Training": 56, "Testing": 24}, seed=42)
        assert len(result["Training"]) == 56
        assert len(result["Testing"]) == 24

        # All returned indices should point to non-null rows
        all_idx = np.concatenate([result["Training"], result["Testing"]])
        original_df = pd.DataFrame(
            {
                "label": ["A"] * 40 + ["B"] * 40 + [None] * 20,
            }
        )
        # Indices are into the filtered df, so they should all be < 80
        assert all(0 <= i < 80 for i in all_idx)

    def test_missing_drop_reduces_available(self):
        """Test that drop reduces available samples, raising if too few."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 10 + [None] * 90,
            }
        )
        selector = stratified_split("label", missing="drop")
        with pytest.raises(ValueError, match="Requested .* samples but dataset has 10"):
            selector(df, partition_sizes={"Training": 8, "Testing": 5}, seed=42)

    def test_missing_include_treats_nulls_as_class(self):
        """Test that missing='include' treats nulls as a separate class."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 40 + ["B"] * 40 + [None] * 20,
            }
        )
        selector = stratified_split("label", missing="include")
        result = selector(df, partition_sizes={"Training": 70, "Testing": 30}, seed=42)
        assert len(result["Training"]) == 70
        assert len(result["Testing"]) == 30

        # The null rows (indices 80-99) should be distributed across partitions
        all_idx = set(np.concatenate([result["Training"], result["Testing"]]))
        null_indices = set(range(80, 100))
        assert len(all_idx & null_indices) > 0, "Null rows should be included"

    def test_missing_include_preserves_distribution(self):
        """Test that include policy distributes nulls proportionally."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 40 + ["B"] * 40 + [None] * 20,
            }
        )
        selector = stratified_split("label", missing="include")
        result = selector(df, partition_sizes={"Training": 80, "Testing": 20}, seed=42)

        # Check that __missing__ class is proportionally distributed
        filled = df.copy()
        filled["label"] = filled["label"].fillna("__missing__")
        train_labels = filled.iloc[result["Training"]]["label"]
        missing_frac = (train_labels == "__missing__").sum() / len(train_labels)
        assert abs(missing_frac - 0.2) < 0.1, f"Expected ~20% missing, got {missing_frac:.1%}"

    def test_missing_include_three_way(self):
        """Test include policy with three-way split."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 40 + ["B"] * 40 + [None] * 20,
            }
        )
        selector = stratified_split("label", missing="include")
        result = selector(
            df,
            partition_sizes={"Training": 60, "Validation": 20, "Testing": 20},
            seed=42,
        )
        assert len(result["Training"]) == 60
        assert len(result["Validation"]) == 20
        assert len(result["Testing"]) == 20

        # No overlap
        all_sets = [set(result[k]) for k in result]
        for i in range(len(all_sets)):
            for j in range(i + 1, len(all_sets)):
                assert len(all_sets[i] & all_sets[j]) == 0

    def test_missing_invalid_policy_raises(self):
        """Test that an invalid missing policy raises ValueError."""
        with pytest.raises(ValueError, match="must be 'error', 'drop', or 'include'"):
            stratified_split("label", missing="ignore")

    def test_missing_drop_with_nan(self):
        """Test that drop handles both None and np.nan."""
        df = pd.DataFrame(
            {
                "label": ["A"] * 30 + ["B"] * 30 + [None] * 10 + [np.nan] * 10,
                "value": range(80),
            }
        )
        selector = stratified_split("label", missing="drop")
        result = selector(df, partition_sizes={"Training": 42, "Testing": 18}, seed=42)
        assert len(result["Training"]) == 42
        assert len(result["Testing"]) == 18


# Unit Tests: split_dataset denormalization plumbing (issue #174)
# =============================================================================


class TestDenormalizationPlumbing:
    """Verify split_dataset forwards row_per/via/ignore_unrelated_anchors
    to ``get_denormalized_as_dataframe``.

    Issue #174: before this fix, the denormalizer kwargs that the
    underlying ``Denormalizer.as_dataframe`` accepts (``row_per``,
    ``via``, ``ignore_unrelated_anchors``) were not exposed by
    ``split_dataset``. As a result, stratifying on a column that
    lived behind a feature-association bridge surfaced a confusing
    ``row_per``-required error with no way to satisfy it. This test
    pins the plumbing: the kwargs reach the denormalizer, and
    ``row_per`` defaults to ``element_table`` when stratifying.
    """

    @staticmethod
    def _stub_ml_and_dataset(captured: dict):
        """Build minimal stand-ins that record denormalize kwargs.

        We don't need a real catalog — split_dataset's stratify path
        calls ``source_ds.list_dataset_members`` and
        ``source_ds.get_denormalized_as_dataframe``, then runs the
        selection in-memory and returns a ``dry_run`` result without
        touching the catalog further (we use ``dry_run=True``).
        """

        class _StubDataset:
            def list_dataset_members(self, *, recurse: bool = True):
                # Two-column 6-row "dataset": six "Item" RIDs.
                return {
                    "Item": [{"RID": f"R{i}"} for i in range(6)],
                }

            def get_denormalized_as_dataframe(
                self,
                include_tables,
                *,
                row_per=None,
                via=None,
                ignore_unrelated_anchors=False,
            ):
                captured["include_tables"] = list(include_tables)
                captured["row_per"] = row_per
                captured["via"] = list(via) if via is not None else None
                captured["ignore_unrelated_anchors"] = ignore_unrelated_anchors
                # Return a balanced 2-class DataFrame keyed by Item.RID.
                return pd.DataFrame(
                    {
                        "Item.RID": [f"R{i}" for i in range(6)],
                        "Vocab.Class": ["A", "A", "A", "B", "B", "B"],
                    }
                )

        class _StubML:
            def lookup_dataset(self, rid: str):
                return _StubDataset()

        return _StubML(), _StubDataset()

    @requires_sklearn
    def test_row_per_defaults_to_element_table_on_stratify(self):
        """When stratifying and ``row_per`` is None, default to ``element_table``."""
        captured: dict = {}
        ml, _ = self._stub_ml_and_dataset(captured)

        result = split_dataset(
            ml,
            "DS-1",
            None,  # type: ignore[arg-type]  -- dry_run=True returns before use
            test_size=2,
            train_size=4,
            seed=42,
            stratify_by_column="Vocab.Class",
            include_tables=["Item", "Vocab"],
            element_table="Item",
            dry_run=True,
        )
        assert isinstance(result, SplitResult)
        # The denormalize call must have received the auto-defaulted row_per.
        assert captured["row_per"] == "Item", (
            f"row_per should default to element_table='Item', got {captured['row_per']!r}"
        )
        # via and ignore_unrelated_anchors default to None / False.
        assert captured["via"] is None
        assert captured["ignore_unrelated_anchors"] is False

    @requires_sklearn
    def test_row_per_explicit_passed_through(self):
        """Explicit ``row_per`` overrides the element_table default.

        Note: when ``row_per != element_table``, ``partition_by`` is
        required — the (row_per, element_table) shape is exactly the
        silent-leakage case. The stub returns one row per Item.RID so
        the within-element check is trivially satisfied.
        """
        captured: dict = {}
        ml, _ = self._stub_ml_and_dataset(captured)

        split_dataset(
            ml,
            "DS-1",
            None,  # type: ignore[arg-type]  -- dry_run=True returns before use
            test_size=2,
            train_size=4,
            seed=42,
            stratify_by_column="Vocab.Class",
            include_tables=["Item", "Vocab"],
            element_table="Item",
            row_per="Vocab",
            partition_by="element",
            dry_run=True,
        )
        assert captured["row_per"] == "Vocab"

    @requires_sklearn
    def test_via_and_ignore_unrelated_anchors_forwarded(self):
        """``via`` and ``ignore_unrelated_anchors`` reach the denormalizer."""
        captured: dict = {}
        ml, _ = self._stub_ml_and_dataset(captured)

        split_dataset(
            ml,
            "DS-1",
            None,  # type: ignore[arg-type]  -- dry_run=True returns before use
            test_size=2,
            train_size=4,
            seed=42,
            stratify_by_column="Vocab.Class",
            include_tables=["Item", "Vocab"],
            element_table="Item",
            via=["Execution_Item_Vocab"],
            ignore_unrelated_anchors=True,
            dry_run=True,
        )
        assert captured["via"] == ["Execution_Item_Vocab"]
        assert captured["ignore_unrelated_anchors"] is True
