"""Server-free tests: ``Workflow`` construction in Docker, and execution-metadata descriptions."""

from __future__ import annotations

import pytest

from deriva_ml.execution.execution import Execution
from deriva_ml.execution.workflow import Workflow


@pytest.mark.parametrize(
    ("file_name", "expected"),
    [
        ("configuration.json", "DerivaML execution configuration"),
        ("config.yaml", "Resolved Hydra configuration"),
        ("overrides.yaml", "Hydra overrides"),
        ("hydra.yaml", "Hydra runtime config"),
        ("uv.lock", "Python dependency lockfile"),
        ("hydra-14-30-00-config.yaml", "Resolved Hydra configuration"),
        ("environment_snapshot_20260401_143000.txt", "Runtime environment snapshot"),
    ],
)
def test_metadata_descriptions_use_the_execution_constants(file_name, expected):
    """``Execution._get_metadata_description`` maps real metadata files to their descriptions.

    The matching rules are tested in ``test_asset_upload.py::TestGetMetadataDescription``
    with injected descriptions; this pins the wrapper and the actual strings.
    """
    assert expected in Execution._get_metadata_description(file_name)


class TestWorkflowDocker:
    """Tests for workflow creation in Docker environments (no git repo)."""

    def test_workflow_docker_environment(self, monkeypatch):
        """Test workflow creation with Docker environment variables."""
        # Set Docker environment variables
        monkeypatch.setenv("DERIVA_MCP_IN_DOCKER", "true")
        monkeypatch.setenv("DERIVA_MCP_VERSION", "1.2.3")
        monkeypatch.setenv("DERIVA_MCP_GIT_COMMIT", "abc123def")
        monkeypatch.setenv("DERIVA_MCP_IMAGE_NAME", "ghcr.io/test/image")
        # Clear image digest to test git commit fallback
        monkeypatch.delenv("DERIVA_MCP_IMAGE_DIGEST", raising=False)

        # Create workflow - should not fail even without git
        workflow = Workflow(
            name="Docker Test Workflow",
            workflow_type="Test",
            description="Test workflow in Docker",
        )

        assert workflow.version == "1.2.3"
        assert workflow.checksum == "abc123def"
        # Without image digest, URL falls back to source repo with git commit
        assert "abc123def" in workflow.url
        assert "deriva-ml-mcp" in workflow.url

    def test_workflow_docker_with_image_digest(self, monkeypatch):
        """Test workflow with Docker image digest as checksum."""
        # Set Docker environment with image digest
        monkeypatch.setenv("DERIVA_MCP_IN_DOCKER", "true")
        monkeypatch.setenv("DERIVA_MCP_VERSION", "2.0.0")
        monkeypatch.setenv("DERIVA_MCP_GIT_COMMIT", "abc123")
        monkeypatch.setenv("DERIVA_MCP_IMAGE_DIGEST", "sha256:deadbeef123456")
        monkeypatch.setenv("DERIVA_MCP_IMAGE_NAME", "ghcr.io/org/repo")

        workflow = Workflow(
            name="Digest Test",
            workflow_type="Test",
        )

        # Image digest should be used as checksum (takes precedence over git commit)
        assert workflow.checksum == "sha256:deadbeef123456"
        # URL should use digest format
        assert workflow.url == "ghcr.io/org/repo@sha256:deadbeef123456"

    def test_workflow_docker_minimal_env(self, monkeypatch):
        """Test workflow with minimal Docker environment (only IN_DOCKER set)."""
        # Only set the Docker flag, no other env vars
        monkeypatch.setenv("DERIVA_MCP_IN_DOCKER", "true")
        # Clear any existing env vars
        monkeypatch.delenv("DERIVA_MCP_VERSION", raising=False)
        monkeypatch.delenv("DERIVA_MCP_GIT_COMMIT", raising=False)
        monkeypatch.delenv("DERIVA_MCP_IMAGE_DIGEST", raising=False)

        workflow = Workflow(
            name="Minimal Docker Test",
            workflow_type="Test",
        )

        # Should still create workflow without failing
        assert workflow.name == "Minimal Docker Test"
        assert workflow.version == ""
        assert workflow.checksum == ""
        # URL should fall back to default source URL
        assert "deriva-ml-mcp" in workflow.url

    def test_workflow_docker_explicit_values_preserved(self, monkeypatch):
        """Test that explicitly provided values are preserved in Docker mode."""
        monkeypatch.setenv("DERIVA_MCP_IN_DOCKER", "true")
        monkeypatch.setenv("DERIVA_MCP_VERSION", "env-version")
        monkeypatch.setenv("DERIVA_MCP_GIT_COMMIT", "env-commit")

        # Provide explicit values
        workflow = Workflow(
            name="Explicit Values Test",
            workflow_type="Test",
            version="explicit-version",
            url="https://example.com/workflow",
            checksum="explicit-checksum",
        )

        # Explicit values should be preserved, not overwritten by env vars
        assert workflow.version == "explicit-version"
        assert workflow.url == "https://example.com/workflow"
        assert workflow.checksum == "explicit-checksum"
