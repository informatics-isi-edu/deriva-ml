"""Server-free tests for the ConnectionMode enum and its config/constructor coercion."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from pydantic import TypeAdapter, ValidationError

from deriva_ml import ConnectionMode, DerivaML
from deriva_ml.core.config import DerivaMLConfig


def test_enum_members():
    """The enum has exactly online and offline, in that order, with string values."""
    assert ConnectionMode.online.value == "online"
    assert ConnectionMode.offline.value == "offline"
    assert list(ConnectionMode) == [ConnectionMode.online, ConnectionMode.offline]


def test_coerce_from_string():
    """Pydantic coerces the value strings to members."""
    adapter = TypeAdapter(ConnectionMode)
    assert adapter.validate_python("online") is ConnectionMode.online
    assert adapter.validate_python("offline") is ConnectionMode.offline


def test_invalid_string_raises():
    """An unknown mode string fails validation."""
    with pytest.raises(ValidationError):
        TypeAdapter(ConnectionMode).validate_python("hybrid")


def test_str_representation_is_value():
    """str() of a member is its value."""
    assert str(ConnectionMode.online) == "online"
    assert str(ConnectionMode.offline) == "offline"


def test_derivaml_rejects_invalid_mode(tmp_path):
    """DerivaML rejects an unknown mode before touching any server."""
    with pytest.raises((ValidationError, ValueError)):
        DerivaML(hostname="example.org", catalog_id="1", working_dir=tmp_path, mode="hybrid")


def test_derivaml_config_accepts_mode():
    """DerivaMLConfig mirrors DerivaML's ``mode`` parameter (default online, enum or string).

    Hydra-zen instantiation goes through this config class; without ``mode``
    here, offline mode would be unreachable via ``DerivaML.instantiate()``.
    """
    # The config's model validator touches HydraConfig; stub it so the config
    # can be built outside a Hydra run.
    with patch("deriva_ml.core.config.HydraConfig") as mock_hydra:
        mock_hydra.get.return_value.runtime.output_dir = "/tmp/hydra_output"

        assert ConnectionMode(DerivaMLConfig(hostname="h", catalog_id="1").mode) is ConnectionMode.online
        c2 = DerivaMLConfig(hostname="h", catalog_id="1", mode=ConnectionMode.offline)
        assert ConnectionMode(c2.mode) is ConnectionMode.offline
        c3 = DerivaMLConfig(hostname="h", catalog_id="1", mode="offline")
        assert ConnectionMode(c3.mode) is ConnectionMode.offline
