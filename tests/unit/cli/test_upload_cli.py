"""Tests for the deriva-ml upload CLI."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from deriva_ml.cli import upload as upload_cli
from deriva_ml.execution.upload_report import UploadReport


@pytest.fixture
def commit_calls(monkeypatch) -> list[dict]:
    """Replace the CLI's DerivaML with a stub that records ``commit_pending_executions`` calls.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        The list the stub appends each call's keyword arguments to.
    """
    calls: list[dict] = []

    def _commit(**kw):
        calls.append(kw)
        return UploadReport(
            execution_rids=kw.get("execution_rids") or [],
            total_uploaded=0,
            total_failed=0,
            per_table={},
        )

    stub = SimpleNamespace(commit_pending_executions=_commit)
    monkeypatch.setattr(upload_cli, "_construct_ml", lambda host, catalog, mode: stub)
    return calls


def test_cli_help_lists_flags():
    """Smoke test: help text mentions the main flags."""
    result = subprocess.run(
        [sys.executable, "-m", "deriva_ml.cli.upload", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0
    out = result.stdout
    for flag in ["--host", "--catalog", "--execution", "--clean"]:
        assert flag in out, f"flag {flag!r} missing from --help"


def test_cli_execution_arg_accepts_multiple(commit_calls):
    """Repeated ``--execution`` flags are forwarded as one list, without cleaning."""
    rc = upload_cli.main(["--host", "h", "--catalog", "c", "--execution", "EXE-A", "--execution", "EXE-B"])

    assert rc == 0
    assert len(commit_calls) == 1
    assert commit_calls[0]["execution_rids"] == ["EXE-A", "EXE-B"]
    assert commit_calls[0]["clean_folder"] is False


def test_cli_clean_flag_forwards_to_commit(commit_calls):
    """--clean maps to ``clean_folder=True`` on the batch call."""
    upload_cli.main(["--host", "h", "--catalog", "c", "--execution", "EXE-A", "--clean"])

    assert commit_calls[0]["clean_folder"] is True
