"""Provenance Contract — local-file input asset (LocalFile) tests, server-free.

Covers section E of the test plan (docs/reference/provenance-contract-test-plan.md):
declaring a local file as an input asset, the bare-string-is-always-a-RID
safety boundary, and the `validate_assets` shape-routing that is both the
hydra seam and the security chokepoint. The live E4 test (a LocalFile input
is registered and linked as an input) is in
``tests/integration/execution/test_local_file_input.py``.
"""

from __future__ import annotations

import pytest

from deriva_ml.asset.aux_classes import AssetSpec
from deriva_ml.execution.execution_configuration import ExecutionConfiguration
from tests.helpers.rids import rid

# ─────────────────────────────────────────────────────────────────────────
# E5/E6 safety boundary — a bare string in assets= is ALWAYS a RID.
# (Characterization: the existing validator already does this; pin it so the
#  no-type-sniffing safety guarantee can't regress.)
# ─────────────────────────────────────────────────────────────────────────


def test_E6_bare_string_routes_to_assetspec_rid():
    """A bare string in assets= resolves as a RID (AssetSpec), never a path.

    This is the abuse-surface boundary: the validator does not type-sniff a
    string to decide RID-vs-path. A bare string is always a RID.
    """
    config = ExecutionConfiguration(assets=[rid(1)])
    assert len(config.assets) == 1
    spec = config.assets[0]
    assert isinstance(spec, AssetSpec)
    assert spec.rid == rid(1)


def test_E6_rid_keyed_dict_routes_to_assetspec():
    """A {'rid': ...} dict (e.g. from a config) routes to AssetSpec."""
    config = ExecutionConfiguration(assets=[{"rid": rid(1), "cache": True}])
    spec = config.assets[0]
    assert isinstance(spec, AssetSpec)
    assert spec.rid == rid(1)
    assert spec.cache is True


# ─────────────────────────────────────────────────────────────────────────
# E6 routing — a path-keyed entry routes to LocalFile (NOT AssetSpec).
# xfail until LocalFile + validate_assets shape-routing land.
# ─────────────────────────────────────────────────────────────────────────


def test_E6_path_keyed_dict_routes_to_localfile():
    """A {'path': ...} entry (from a hydra .yaml) routes to a LocalFile spec,
    not an AssetSpec — the path is an explicit local-file input declaration."""
    from deriva_ml.asset.aux_classes import LocalFile

    config = ExecutionConfiguration(assets=[{"path": "/data/labels.csv"}])
    spec = config.assets[0]
    assert isinstance(spec, LocalFile)
    assert str(spec.path) == "/data/labels.csv"


def test_E5_localfile_wrapper_is_the_only_path_entry_point():
    """A local file is declared via an explicit LocalFile; a bare string is
    NEVER sniffed into a path — it is treated only as a RID."""
    from pydantic import ValidationError

    from deriva_ml.asset.aux_classes import LocalFile

    config = ExecutionConfiguration(assets=[LocalFile(path="/data/labels.csv")])
    spec = config.assets[0]
    assert isinstance(spec, LocalFile)
    assert str(spec.path) == "/data/labels.csv"

    # A bare path-looking string is NOT routed to a LocalFile. It is treated
    # only as a RID — and since it is not a valid RID, it is rejected outright
    # (never silently read as a filesystem path). The wrapper is the ONLY way
    # to declare a path.
    with pytest.raises(ValidationError):
        ExecutionConfiguration(assets=["/data/labels.csv"])


# ─────────────────────────────────────────────────────────────────────────
# Public export surface — LocalFile/LocalFileConfig are usable from the same
# place as AssetSpec (deriva_ml.execution), so consumers (e.g. data-curation's
# hydra-zen configs) have a stable public import, not an internal module path.
# ─────────────────────────────────────────────────────────────────────────


def test_localfile_is_exported_from_execution_package():
    """``LocalFile``/``LocalFileConfig`` re-export from ``deriva_ml.execution``.

    They live canonically in ``deriva_ml.asset.aux_classes`` but, like
    ``AssetSpec``, are used in ``ExecutionConfiguration.assets`` — so they must
    be reachable from the execution surface that consumers import from. Pins the
    public path so it can't silently regress to an internal-only import.
    """
    from deriva_ml.asset.aux_classes import LocalFile as _CanonicalLocalFile
    from deriva_ml.execution import LocalFile, LocalFileConfig

    # Same object as the canonical definition (a true re-export, not a shadow).
    assert LocalFile is _CanonicalLocalFile
    # Constructs as documented (keyword form; bare-string shorthand is only for
    # inside an assets= list, where the validator coerces it).
    assert LocalFile(path="/data/labels.csv").path == "/data/labels.csv"
    assert LocalFileConfig is not None
