"""Server-free tests of cache-size reporting and the ``clean_execution_dir`` default.

The other cache and execution-directory placeholder tests that used to live
in the integration module are covered by
``tests/unit/core/test_storage_management.py`` (``clear_cache``,
``list_execution_dirs``, ``get_storage_summary``). Live execution-directory
tests are in ``tests/integration/execution/test_storage.py``.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

from deriva_ml import DerivaML


def test_get_cache_size_empty_and_with_files(tmp_path):
    """get_cache_size reports zeros for an empty cache, then sizes written files."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    harness = SimpleNamespace(cache_dir=cache_dir)

    stats = DerivaML.get_cache_size(harness)
    assert stats["total_bytes"] == 0
    assert stats["total_mb"] == 0.0
    assert stats["file_count"] == 0

    test_dir = cache_dir / "test_dataset"
    test_dir.mkdir()
    content = b"Hello, World!" * 100
    (test_dir / "test.txt").write_bytes(content)

    stats = DerivaML.get_cache_size(harness)
    assert stats["total_bytes"] == len(content)
    assert stats["file_count"] == 1
    assert stats["dir_count"] == 1


def test_clean_execution_dir_defaults_to_true():
    """``DerivaML(clean_execution_dir=...)`` defaults to True."""
    default = inspect.signature(DerivaML.__init__).parameters["clean_execution_dir"].default
    assert default is True
