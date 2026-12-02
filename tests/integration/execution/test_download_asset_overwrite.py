"""Live wiring of the ``download_asset`` overwrite-warning guard (issue #181).

The guard is :func:`deriva_ml.execution.execution._check_overwrite_safe`,
called on the regular download branch and on the cache-hit symlink branch of
``Execution.download_asset``. Its branches are covered by unit tests in
``tests/unit/execution/test_download_asset_overwrite.py``; these tests prove
it is wired in through the public ``download_asset`` call.

The three uploaded assets and the downloading execution are built once per
module (:func:`overwrite_scenario`); the tests only download into their own
temporary directories (``update_catalog=False``), so the catalog is not
written after the scenario is built.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass

import pytest

from deriva_ml import ExecAssetType, MLAsset, MLVocab
from deriva_ml.execution.execution import Execution, ExecutionConfiguration


def _warning_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the ``download_asset`` overwrite warnings captured from ``deriva_ml`` loggers.

    Args:
        caplog: pytest's log-capture fixture.

    Returns:
        Messages of WARNING records from the ``deriva_ml`` hierarchy that
        mention ``download_asset``.

    Example:
        >>> _warning_messages(caplog)  # doctest: +SKIP
        []
    """
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and r.name.startswith("deriva_ml") and "download_asset" in r.getMessage()
    ]


@dataclass
class OverwriteScenario:
    """Assets uploaded by the module scenario and an execution to download them with.

    Attributes:
        downloader: Execution whose ``download_asset`` the tests call.
        collide_a: RID of ``collide.txt`` with the first content.
        collide_b: RID of a second ``collide.txt`` with different content.
        collide_b_content: Content of the second ``collide.txt``.
        stable: RID of ``idempotent.txt``.
    """

    downloader: Execution
    collide_a: str
    collide_b: str
    collide_b_content: str
    stable: str


def _upload_asset(ml, workflow, filename: str, content: str) -> str:
    """Run one execution that stages and commits a single ``Execution_Asset``.

    Args:
        ml: The ``DerivaML`` to run the execution on.
        workflow: Workflow for the execution.
        filename: Asset file name (under ``TestAsset/``).
        content: File content.

    Returns:
        The uploaded asset's RID.

    Example:
        >>> rid = _upload_asset(ml, workflow, "a.txt", "text")  # doctest: +SKIP
    """
    execution = ml.create_execution(ExecutionConfiguration(description=f"upload {filename}", workflow=workflow))
    with execution.execute() as exe:
        path = exe.asset_file_path(
            MLAsset.execution_asset, f"TestAsset/{filename}", asset_types=ExecAssetType.model_file
        )
        with path.open("w") as fp:
            fp.write(content)
    execution.commit_output_assets()
    return execution.uploaded_assets["deriva-ml/Execution_Asset"][0].asset_rid


@pytest.fixture(scope="module")
def overwrite_scenario(ground_states, tmp_path_factory, request) -> Iterator[OverwriteScenario]:
    """Upload the three assets once on a module-private ``empty`` catalog.

    Two assets share the file name ``collide.txt`` but differ in content (two
    executions, because one execution would dedupe locally); a third is
    ``idempotent.txt``. Teardown fails the module if a test wrote to the
    catalog after the scenario was built.

    Yields:
        The :class:`OverwriteScenario`.
    """
    lease = ground_states.lease("empty", tmp_path_factory.mktemp("download-overwrite"))
    try:
        ml = lease.ml
        ml.add_term(MLVocab.workflow_type, "Test Workflow", description="Workflow type for testing")
        workflow = ml.create_workflow(name="Issue 181 Workflow", workflow_type="Test Workflow", description="issue 181")
        collide_b_content = "second asset bytes are different"
        collide_a = _upload_asset(ml, workflow, "collide.txt", "first asset")
        collide_b = _upload_asset(ml, workflow, "collide.txt", collide_b_content)
        stable = _upload_asset(ml, workflow, "idempotent.txt", "stable bytes")
        downloader = ml.create_execution(ExecutionConfiguration(description="Issue 181 downloads", workflow=workflow))
        before = lease.snaptime()
        yield OverwriteScenario(downloader, collide_a, collide_b, collide_b_content, stable)
        after = lease.snaptime()
    finally:
        ground_states.release(lease)
    if after != before:
        pytest.fail(f"{request.module.__name__} wrote to its shared scenario catalog (snaptime {before} -> {after})")


class TestDownloadAssetOverwriteIntegration:
    """End-to-end tests that prove the guard is wired into ``download_asset``."""

    def test_warns_when_two_assets_collide_in_dest_dir(self, overwrite_scenario, tmp_path, caplog):
        """Downloading two distinct assets with the same Filename into one dest_dir warns, and the second wins."""
        s = overwrite_scenario
        assert s.collide_a != s.collide_b
        s.downloader.download_asset(s.collide_a, tmp_path, update_catalog=False)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="deriva_ml"):
            s.downloader.download_asset(s.collide_b, tmp_path, update_catalog=False)

        messages = _warning_messages(caplog)
        assert len(messages) == 1, f"expected exactly one download_asset overwrite WARNING; got {messages}"
        assert s.collide_b in messages[0]
        assert str(tmp_path / "collide.txt") in messages[0]
        assert (tmp_path / "collide.txt").read_text() == s.collide_b_content

    def test_does_not_warn_on_idempotent_redownload(self, overwrite_scenario, tmp_path, caplog):
        """Downloading the same asset twice into the same dest_dir is silent."""
        s = overwrite_scenario
        s.downloader.download_asset(s.stable, tmp_path, update_catalog=False)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="deriva_ml"):
            s.downloader.download_asset(s.stable, tmp_path, update_catalog=False)

        assert _warning_messages(caplog) == []
