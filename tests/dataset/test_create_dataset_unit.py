"""``Dataset.create_dataset`` accepts ``None`` or ``[]`` for an untyped dataset (no catalog).

The live counterpart is ``test_datasets.py::TestDataset::test_create_untyped_dataset``.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from deriva_ml.dataset.dataset import Dataset

# The body under test, without validate_call: a MagicMock catalog cannot pass
# the runtime DerivaMLCatalog protocol check (Python 3.12+ uses getattr_static).
create_dataset = Dataset.create_dataset.__wrapped__


def _rid(n: int) -> str:
    """Deterministic RID-shaped placeholder; RIDs are never hand-written literals."""
    return f"1-{n:04X}"


@pytest.fixture
def fake_create(monkeypatch):
    """Stub the catalog writes around ``create_dataset`` and record the types it adds.

    Returns:
        Tuple of (fake ml_instance, list collecting each ``add_dataset_types`` argument).
    """
    ml = MagicMock()
    pb = ml.pathBuilder.return_value
    pb.schemas.__getitem__.return_value.tables.__getitem__.return_value.insert.return_value = [{"RID": _rid(1)}]
    added: list = []
    monkeypatch.setattr(Dataset, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(
        Dataset, "add_dataset_types", lambda self, types, _skip_version_increment=False: added.append(types)
    )
    monkeypatch.setattr(Dataset, "_insert_dataset_versions", staticmethod(lambda **kwargs: None))
    return ml, added


@pytest.mark.parametrize("dataset_types", [None, []])
def test_untyped_dataset_looks_up_no_terms(fake_create, dataset_types):
    """``None`` and ``[]`` both create a dataset with no types."""
    ml, added = fake_create
    create_dataset(ml_instance=ml, execution_rid=_rid(2), dataset_types=dataset_types)
    ml.lookup_term.assert_not_called()
    assert added == [[]]


def test_single_type_string_is_one_term(fake_create):
    """A bare string is one type, looked up once."""
    ml, added = fake_create
    create_dataset(ml_instance=ml, execution_rid=_rid(2), dataset_types="Training")
    assert ml.lookup_term.call_count == 1
    assert added == [[ml.lookup_term.return_value]]
