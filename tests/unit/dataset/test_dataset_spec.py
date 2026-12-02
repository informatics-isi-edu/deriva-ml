"""Unit tests for ``DatasetSpec`` construction (no catalog needed)."""

from deriva_ml.dataset.aux_classes import DatasetSpec


def test_dataset_spec() -> None:
    """``DatasetSpec`` coerces its version string and defaults ``materialize`` on.

    The version is run through ``DatasetVersion.parse``, so ``spec.version`` is
    a ``DatasetVersion`` (a PEP 440 ``Version`` subclass), not a bare string:
    compare on the rendered form.

    Example:
        >>> DatasetSpec(rid="1234", version="1.0.0").materialize
        True
    """
    spec = DatasetSpec(rid="1234", version="1.0.0")
    assert spec.rid == "1234"
    assert str(spec.version) == "1.0.0"
    assert spec.materialize

    spec = DatasetSpec(rid="1234", version="1.0.0", materialize=False)
    assert not spec.materialize
