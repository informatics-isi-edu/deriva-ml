"""Tests for the ``download_asset`` overwrite-warning guard (issue #181).

PR #179 RID-keyed the platform-default per-asset ``dest_dir`` so the
in-platform download path is collision-free by construction. Callers
building their own download flows on top of ``Execution.download_asset``,
however, can still pass the same ``dest_dir`` to two downloads whose
``Filename``s collide and lose data silently.

Issue #181 closes that hole with a *warn-then-overwrite* guard. The
guard is implemented as the module-level helper
:func:`deriva_ml.execution.execution._check_overwrite_safe`, called
once on the regular download branch and once on the cache-hit symlink
branch. This file pins the guard's behaviour with direct unit tests against the helper: exhaustive coverage of the
md5-match / md5-mismatch / md5-unknown / no-existing-file branches
without touching the catalog. The wiring through
``Execution.download_asset`` is pinned against a live catalog in
``tests/integration/execution/test_download_asset_overwrite.py``.

Reference: ``deriva-ml/src/deriva_ml/execution/execution.py``.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pytest

from deriva_ml.execution.execution import _check_overwrite_safe
from tests.helpers.rids import rid

# =============================================================================
# Helpers
# =============================================================================


def _write(path: Path, data: bytes) -> str:
    """Write ``data`` to ``path`` and return its hex md5.

    Args:
        path: Destination file. Parent directory must already exist.
        data: Raw bytes to write.

    Returns:
        The hex-digest md5 of ``data``.

    Example:
        >>> import tempfile, pathlib
        >>> with tempfile.TemporaryDirectory() as d:
        ...     md5 = _write(pathlib.Path(d) / "f", b"hello")
        ...     md5
        '5d41402abc4b2a76b9719d911017c592'
    """
    path.write_bytes(data)
    return hashlib.md5(data).hexdigest()


def _warning_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """Return the WARNING records from ``deriva_ml`` captured in ``caplog``.

    Args:
        caplog: pytest's log-capture fixture.

    Returns:
        The subset of records at WARNING level emitted by the ``deriva_ml``
        logger hierarchy.

    Example:
        >>> # Filter caplog.records for the records this guard cares about
        >>> # without picking up unrelated warnings from other libraries.
        ...
    """
    return [r for r in caplog.records if r.levelno == logging.WARNING and r.name.startswith("deriva_ml")]


# =============================================================================
# Unit tests against _check_overwrite_safe
# =============================================================================


class TestCheckOverwriteSafeUnit:
    """Direct unit tests against the helper.

    These cover every branch of the helper without exercising any
    catalog code. The integration tests below prove the wiring; these
    prove the contract.
    """

    def test_no_warning_when_destination_missing(self, tmp_path, caplog):
        """No existing file → no warning."""
        target = tmp_path / "missing.bin"
        assert not target.exists()

        with caplog.at_level(logging.WARNING, logger="deriva_ml"):
            _check_overwrite_safe(target, expected_md5="abc123", asset_rid=rid(1))

        assert _warning_records(caplog) == []

    def test_no_warning_on_idempotent_overwrite(self, tmp_path, caplog):
        """Existing bytes' md5 matches expected_md5 → silent overwrite."""
        target = tmp_path / "idempotent.bin"
        md5 = _write(target, b"identical bytes")

        with caplog.at_level(logging.WARNING, logger="deriva_ml"):
            _check_overwrite_safe(target, expected_md5=md5, asset_rid=rid(1))

        assert _warning_records(caplog) == []

    def test_warning_on_different_bytes(self, tmp_path, caplog):
        """Existing bytes' md5 differs from expected_md5 → WARNING."""
        target = tmp_path / "collide.bin"
        existing_md5 = _write(target, b"first asset's bytes")
        expected_md5 = hashlib.md5(b"second asset's bytes").hexdigest()
        assert existing_md5 != expected_md5

        with caplog.at_level(logging.WARNING, logger="deriva_ml"):
            _check_overwrite_safe(target, expected_md5=expected_md5, asset_rid=rid(2))

        warnings = _warning_records(caplog)
        assert len(warnings) == 1
        msg = warnings[0].getMessage()
        assert rid(2) in msg
        assert str(target) in msg
        assert existing_md5 in msg
        assert expected_md5 in msg

    def test_warning_when_expected_md5_unknown(self, tmp_path, caplog):
        """No catalog MD5 → conservative WARNING (cannot prove idempotent)."""
        target = tmp_path / "unknown_md5.bin"
        _write(target, b"some bytes")

        with caplog.at_level(logging.WARNING, logger="deriva_ml"):
            _check_overwrite_safe(target, expected_md5=None, asset_rid=rid(5))

        warnings = _warning_records(caplog)
        assert len(warnings) == 1
        msg = warnings[0].getMessage()
        assert rid(5) in msg
        assert "<unknown>" in msg

    def test_warning_on_symlink_pointing_to_different_bytes(self, tmp_path, caplog):
        """Cache-hit branch: existing symlink to a non-matching cache entry → WARNING.

        ``download_asset`` symlinks into a per-cache-key directory. When a
        caller re-uses the same ``dest_dir`` for a second asset that
        happens to share the same ``Filename``, the existing symlink
        points at the *first* asset's cached bytes — overwriting it
        silently swaps which asset the path resolves to. The helper
        catches that case by hashing through the symlink (it calls
        ``Path.resolve``).
        """
        cache_first = tmp_path / "cache_first.bin"
        existing_md5 = _write(cache_first, b"asset one bytes")
        link = tmp_path / "link.bin"
        link.symlink_to(cache_first)

        expected_md5 = hashlib.md5(b"asset two bytes").hexdigest()

        with caplog.at_level(logging.WARNING, logger="deriva_ml"):
            _check_overwrite_safe(link, expected_md5=expected_md5, asset_rid=rid(3))

        warnings = _warning_records(caplog)
        assert len(warnings) == 1
        msg = warnings[0].getMessage()
        assert rid(3) in msg
        assert existing_md5 in msg

    def test_no_warning_on_symlink_pointing_to_matching_bytes(self, tmp_path, caplog):
        """Cache-hit branch: existing symlink to the SAME cache entry → silent.

        Re-resolving an asset whose cached file is already the
        destination's symlink target is fully idempotent — the next
        ``unlink`` + ``symlink_to`` lands on identical bytes.
        """
        cached = tmp_path / "cached.bin"
        md5 = _write(cached, b"identical cached bytes")
        link = tmp_path / "link.bin"
        link.symlink_to(cached)

        with caplog.at_level(logging.WARNING, logger="deriva_ml"):
            _check_overwrite_safe(link, expected_md5=md5, asset_rid=rid(4))

        assert _warning_records(caplog) == []
