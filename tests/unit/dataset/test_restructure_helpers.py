"""Unit tests for ``restructure_assets`` helpers (audit P1 Ds-restr).

Pre-extraction, ``restructure_assets`` was a 500-line function
(250+ LOC body) that mixed input validation, target
classification, per-asset grouping resolution, source-path
lookup, and file placement. The audit asked for the inner
resolution and placement steps to be extracted so they could
be unit-tested without a live catalog or bag.

Post-extraction the helpers are:

- ``_validate_targets`` — reject dotted ``"Feature.column"``.
- ``_classify_targets`` — feature vs column probe.
- ``_resolve_source_path`` — locate the on-disk file, using
  ``bag.path`` (the public API; pre-extraction this site
  reached through two private attributes).
- ``_resolve_grouping_path`` — per-asset directory components.
- ``_place_asset`` — symlink / copy / transformer dispatch.
- ``_default_dir_name_from_target`` — drive-by P2 fix: use
  ``DerivaSystemColumns`` instead of a hardcoded set.

The module ends with tests of the public ``restructure_assets`` function,
which run the whole pipeline against a mock bag and real files in
``tmp_path``.

Pure-Python tests; no live catalog required.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from deriva_ml.core.exceptions import (
    DerivaMLException,
    DerivaMLValidationError,
)
from deriva_ml.dataset import restructure as restructure_mod
from deriva_ml.dataset.dataset_bag import DatasetBag
from deriva_ml.dataset.restructure import (
    _classify_targets,
    _default_dir_name_from_target,
    _place_asset,
    _resolve_grouping_path,
    _resolve_source_path,
    _validate_targets,
    restructure_assets,
)
from tests.helpers.rids import rid as make_rid

ASSET_RID = make_rid(1)
DATASET_RID = make_rid(2)
TRAIN_DATASET_RID = make_rid(3)
FEATURE_ROW_RID = make_rid(4)
EXEC_RID = make_rid(5)


# ---------------------------------------------------------------------------
# _validate_targets — dotted syntax rejection
# ---------------------------------------------------------------------------


class TestValidateTargets:
    def test_none_is_ok(self):
        _validate_targets(None)  # no raise

    def test_list_without_dots_is_ok(self):
        _validate_targets(["Diagnosis", "Severity"])  # no raise

    def test_dict_without_dots_is_ok(self):
        _validate_targets({"Diagnosis": lambda recs: recs[0]})  # no raise

    def test_list_with_dot_raises_with_migration_hint(self):
        with pytest.raises(DerivaMLValidationError, match="Replace with"):
            _validate_targets(["Classification.Label"])

    def test_dict_key_with_dot_raises(self):
        with pytest.raises(DerivaMLValidationError):
            _validate_targets({"Classification.Label": lambda r: r[0]})


# ---------------------------------------------------------------------------
# _classify_targets — feature vs column probe
# ---------------------------------------------------------------------------


class TestClassifyTargets:
    def test_none_returns_empty(self):
        bag = MagicMock()
        assert _classify_targets(bag, "Image", None) == (None, [])

    def test_all_features(self):
        bag = MagicMock()
        bag.lookup_feature.return_value = MagicMock()  # always succeeds
        spec, cols = _classify_targets(bag, "Image", ["Diagnosis", "Severity"])
        assert spec == ["Diagnosis", "Severity"]
        assert cols == []

    def test_all_columns(self):
        bag = MagicMock()
        bag.lookup_feature.side_effect = Exception("not a feature")
        spec, cols = _classify_targets(bag, "Image", ["Filename", "Description"])
        assert spec is None
        assert cols == ["Filename", "Description"]

    def test_mixed_split(self):
        bag = MagicMock()

        # Diagnosis is a feature; Filename isn't.
        def fake_lookup(table, name):
            if name == "Diagnosis":
                return MagicMock()
            raise Exception("not a feature")

        bag.lookup_feature.side_effect = fake_lookup
        spec, cols = _classify_targets(bag, "Image", ["Diagnosis", "Filename"])
        assert spec == ["Diagnosis"]
        assert cols == ["Filename"]

    def test_dict_input_preserves_selector_for_features(self):
        bag = MagicMock()

        def fake_lookup(table, name):
            if name == "Diagnosis":
                return MagicMock()
            raise Exception()

        bag.lookup_feature.side_effect = fake_lookup

        def sel(recs):
            return recs[0]

        spec, cols = _classify_targets(bag, "Image", {"Diagnosis": sel, "Filename": sel})
        assert spec == {"Diagnosis": sel}
        assert cols == ["Filename"]


# ---------------------------------------------------------------------------
# _default_dir_name_from_target — P2: SYSTEM_COLUMNS sourcing
# ---------------------------------------------------------------------------


class TestDefaultDirNameFromTarget:
    def test_none_target(self):
        assert _default_dir_name_from_target(None, []) == "Unknown"

    def test_string_target_returned_as_is(self):
        assert _default_dir_name_from_target("benign", []) == "benign"

    def test_dict_target_raises_with_migration_hint(self):
        with pytest.raises(DerivaMLException, match="target_transform"):
            _default_dir_name_from_target({"a": 1}, ["a"])

    def test_skips_canonical_system_columns(self):
        """``DerivaSystemColumns`` are skipped; the first content column wins.

        Pin the P2 fix: the skip set is sourced from the
        canonical constant ``DerivaSystemColumns`` plus the
        feature-table-specific ``Feature_Name`` / ``Execution``
        columns. A future ``RVT`` added to the canonical constant
        would propagate automatically.
        """
        record = MagicMock()
        record.model_dump.return_value = {
            "RID": FEATURE_ROW_RID,
            "RCT": "ignored",
            "RMT": "ignored",
            "RCB": "ignored",
            "RMB": "ignored",
            "Feature_Name": "Diagnosis",
            "Execution": EXEC_RID,
            "Diagnosis": "Benign",
        }
        assert _default_dir_name_from_target(record, ["Diagnosis"]) == "Benign"

    def test_falls_through_to_unknown_when_only_system_cols(self):
        record = MagicMock()
        record.model_dump.return_value = {
            "RID": FEATURE_ROW_RID,
            "RCT": "x",
            "RMT": "x",
            "RCB": "x",
            "RMB": "x",
            "Feature_Name": "x",
            "Execution": "x",
        }
        assert _default_dir_name_from_target(record, ["Whatever"]) == "Unknown"


# ---------------------------------------------------------------------------
# _resolve_source_path — public bag.path fallback
# ---------------------------------------------------------------------------


class TestResolveSourcePath:
    def test_returns_filename_when_it_exists(self, tmp_path):
        f = tmp_path / "real.jpg"
        f.write_bytes(b"img")
        result = _resolve_source_path({"Filename": str(f), "RID": ASSET_RID}, "Image", MagicMock())
        assert result == f

    def test_falls_back_to_bag_path_layout(self, tmp_path):
        """When ``Filename`` is a bare basename, looks under ``bag.path``."""
        bag_root = tmp_path / "bag"
        canonical_dir = bag_root / "data" / "asset" / ASSET_RID / "Image"
        canonical_dir.mkdir(parents=True)
        canonical_file = canonical_dir / "img.jpg"
        canonical_file.write_bytes(b"img")

        bag = MagicMock()
        bag.path = bag_root  # public property
        # ``Filename`` is a bare name (no path) that doesn't exist as-is.
        result = _resolve_source_path({"Filename": "img.jpg", "RID": ASSET_RID}, "Image", bag)
        assert result == canonical_file

    def test_no_filename_returns_none(self):
        assert _resolve_source_path({"RID": ASSET_RID}, "Image", MagicMock()) is None

    def test_neither_location_exists_returns_none(self, tmp_path):
        bag = MagicMock()
        bag.path = tmp_path / "no-such-bag"
        result = _resolve_source_path({"Filename": "nope.jpg", "RID": ASSET_RID}, "Image", bag)
        assert result is None

    def test_attribute_error_on_path_is_handled(self, tmp_path):
        """Bags constructed by test mocks may not have ``.path``.

        Pre-extraction this site reached through
        ``bag._catalog._database_model.bag_path`` with the same
        try/except. The helper preserves the guard against
        truncated mocks.
        """
        bag = MagicMock()
        del bag.path  # simulate missing attribute
        type(bag).path = property(lambda self: (_ for _ in ()).throw(AttributeError()))

        result = _resolve_source_path({"Filename": "img.jpg", "RID": ASSET_RID}, "Image", bag)
        assert result is None


# ---------------------------------------------------------------------------
# _resolve_grouping_path — per-asset directory components
# ---------------------------------------------------------------------------


class TestResolveGroupingPath:
    """The core dispatch of feature/column targets + missing policy."""

    def test_column_target_with_value(self):
        path, skip = _resolve_grouping_path(
            asset={"RID": ASSET_RID},
            target_names_list=["Quality"],
            column_targets=["Quality"],
            feature_targets_spec=None,
            feature_target_map={},
            column_value_map={"Quality": {ASSET_RID: "Sharp"}},
            target_transform=None,
            missing="unknown",
        )
        assert path == ["Sharp"]
        assert skip is False

    def test_column_target_missing_with_unknown(self):
        path, skip = _resolve_grouping_path(
            asset={"RID": ASSET_RID},
            target_names_list=["Quality"],
            column_targets=["Quality"],
            feature_targets_spec=None,
            feature_target_map={},
            column_value_map={"Quality": {}},
            target_transform=None,
            missing="unknown",
        )
        assert path == ["Unknown"]
        assert skip is False

    def test_column_target_missing_with_skip(self):
        path, skip = _resolve_grouping_path(
            asset={"RID": ASSET_RID},
            target_names_list=["Quality"],
            column_targets=["Quality"],
            feature_targets_spec=None,
            feature_target_map={},
            column_value_map={"Quality": {}},
            target_transform=None,
            missing="skip",
        )
        assert skip is True

    def test_column_target_missing_with_error_raises(self):
        with pytest.raises(DerivaMLException, match="Quality"):
            _resolve_grouping_path(
                asset={"RID": ASSET_RID},
                target_names_list=["Quality"],
                column_targets=["Quality"],
                feature_targets_spec=None,
                feature_target_map={},
                column_value_map={"Quality": {}},
                target_transform=None,
                missing="error",
            )

    def test_feature_target_with_record(self):
        record = MagicMock()
        record.model_dump.return_value = {
            "RID": FEATURE_ROW_RID,
            "RCT": "x",
            "RMT": "x",
            "RCB": "x",
            "RMB": "x",
            "Feature_Name": "Diagnosis",
            "Execution": "x",
            "Diagnosis": "Benign",
        }
        path, skip = _resolve_grouping_path(
            asset={"RID": ASSET_RID},
            target_names_list=["Diagnosis"],
            column_targets=[],
            feature_targets_spec=["Diagnosis"],
            feature_target_map={ASSET_RID: record},
            column_value_map={},
            target_transform=None,
            missing="unknown",
        )
        assert path == ["Benign"]
        assert skip is False

    def test_feature_target_missing_skip(self):
        path, skip = _resolve_grouping_path(
            asset={"RID": ASSET_RID},
            target_names_list=["Diagnosis"],
            column_targets=[],
            feature_targets_spec=["Diagnosis"],
            feature_target_map={},  # ASSET-1 not present
            column_value_map={},
            target_transform=None,
            missing="skip",
        )
        assert skip is True

    def test_feature_target_missing_unknown(self):
        path, skip = _resolve_grouping_path(
            asset={"RID": ASSET_RID},
            target_names_list=["Diagnosis"],
            column_targets=[],
            feature_targets_spec=["Diagnosis"],
            feature_target_map={},  # ASSET-1 absent → Unknown branch
            column_value_map={},
            target_transform=None,
            missing="unknown",
        )
        assert path == ["Unknown"]
        assert skip is False

    def test_feature_target_missing_error_raises(self):
        with pytest.raises(DerivaMLException, match=ASSET_RID):
            _resolve_grouping_path(
                asset={"RID": ASSET_RID},
                target_names_list=["Diagnosis"],
                column_targets=[],
                feature_targets_spec=["Diagnosis"],
                feature_target_map={},
                column_value_map={},
                target_transform=None,
                missing="error",
            )

    def test_target_transform_must_return_str(self):
        """Non-str return from target_transform raises ``DerivaMLValidationError``."""
        with pytest.raises(DerivaMLValidationError, match="must return str"):
            _resolve_grouping_path(
                asset={"RID": ASSET_RID},
                target_names_list=["Quality"],
                column_targets=["Quality"],
                feature_targets_spec=None,
                feature_target_map={},
                column_value_map={"Quality": {ASSET_RID: "raw"}},
                target_transform=lambda val: 42,  # returns int, not str
                missing="unknown",
            )


# ---------------------------------------------------------------------------
# _place_asset — file placement dispatch
# ---------------------------------------------------------------------------


class TestPlaceAsset:
    def test_symlink_mode(self, tmp_path):
        src = tmp_path / "src.jpg"
        src.write_bytes(b"img")
        dst = tmp_path / "dst.jpg"
        result = _place_asset(src, dst, file_transformer=None, use_symlinks=True)
        assert result == dst
        assert dst.is_symlink()
        assert dst.read_bytes() == b"img"

    def test_copy_mode(self, tmp_path):
        src = tmp_path / "src.jpg"
        src.write_bytes(b"img")
        dst = tmp_path / "dst.jpg"
        result = _place_asset(src, dst, file_transformer=None, use_symlinks=False)
        assert result == dst
        assert not dst.is_symlink()
        assert dst.read_bytes() == b"img"

    def test_transformer_overrides_symlink(self, tmp_path):
        """``file_transformer`` takes precedence over ``use_symlinks``."""
        src = tmp_path / "src.jpg"
        src.write_bytes(b"img")
        dst = tmp_path / "dst.jpg"
        actual = tmp_path / "transformed.png"  # the transformer chose a new path

        def my_transformer(src_p: Path, dst_p: Path) -> Path:
            actual.write_bytes(b"converted")
            return actual

        result = _place_asset(src, dst, file_transformer=my_transformer, use_symlinks=True)
        assert result == actual
        assert actual.read_bytes() == b"converted"
        # The suggested destination wasn't touched.
        assert not dst.exists()

    def test_symlink_falls_back_to_copy_on_oserror(self, tmp_path, monkeypatch):
        """Platforms refusing symlinks fall back to ``shutil.copy2``."""
        src = tmp_path / "src.jpg"
        src.write_bytes(b"img")
        dst = tmp_path / "dst.jpg"

        original_symlink_to = Path.symlink_to

        def boom(self, target):
            raise OSError("symlinks not supported")

        monkeypatch.setattr(Path, "symlink_to", boom)
        # ``shutil.copy2`` should still produce the file.
        try:
            result = _place_asset(src, dst, file_transformer=None, use_symlinks=True)
            assert result == dst
            assert dst.read_bytes() == b"img"
            assert not dst.is_symlink()
        finally:
            monkeypatch.setattr(Path, "symlink_to", original_symlink_to)


# ---------------------------------------------------------------------------
# restructure_assets — whole-function behaviour (manifest, file_transformer)
#
# The implementation lives in :mod:`deriva_ml.dataset.restructure` as
# module-level functions taking a ``DatasetBag``. The tests stub the
# catalog-facing helpers in that module with ``monkeypatch`` and call
# ``restructure_assets`` directly.
# ---------------------------------------------------------------------------


@pytest.fixture()
def make_bag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Return a factory building a mock bag wired to a list of asset rows.

    The factory stubs the module-level helpers that ``restructure_assets``
    uses to talk to the bag, so each asset row maps to ``DATASET_RID`` and the
    dataset resolves to a single ``train`` directory. Tests that need a
    different dataset layout call ``monkeypatch.setattr`` on
    :mod:`deriva_ml.dataset.restructure` after building the bag.

    Args:
        tmp_path: Per-test temporary directory holding the (empty) bag root.
        monkeypatch: Pytest monkeypatch fixture; undoes the stubs after the test.

    Returns:
        A function ``make_bag(assets) -> MagicMock`` returning a ``DatasetBag`` mock.

    Example:
        >>> def test_x(make_bag):  # doctest: +SKIP
        ...     bag = make_bag([{"RID": ASSET_RID, "Filename": "/tmp/a.jpg"}])
    """

    def _make(assets: list[dict]) -> MagicMock:
        bag = MagicMock(spec=DatasetBag)
        # A real (empty) bag root, so the canonical-layout fallback in
        # ``_resolve_source_path`` finds nothing instead of a MagicMock path
        # whose ``exists()`` is truthy.
        bag.path = tmp_path / "bag"
        bag.path.mkdir(exist_ok=True)
        monkeypatch.setattr(restructure_mod, "_detect_asset_table", lambda b: "Image")
        monkeypatch.setattr(
            restructure_mod, "_build_dataset_type_path_map", lambda b, sel=None: {DATASET_RID: ["train"]}
        )
        monkeypatch.setattr(
            restructure_mod,
            "_get_asset_dataset_mapping",
            lambda b, asset_table: {a["RID"]: DATASET_RID for a in assets},
        )
        monkeypatch.setattr(restructure_mod, "_get_reachable_assets", lambda b, asset_table: assets)
        return bag

    return _make


def _call(bag: MagicMock, output_dir: Path, **kwargs) -> dict[Path, Path]:
    """Call ``restructure_assets`` as a free function with the mock bag."""
    return restructure_assets(bag, output_dir=output_dir, **kwargs)


@pytest.fixture()
def src_file(tmp_path: Path) -> Path:
    """A single source file on disk."""
    f = tmp_path / "source" / "image.jpg"
    f.parent.mkdir()
    f.write_bytes(b"fake image content")
    return f


@pytest.fixture()
def src_dcm(tmp_path: Path) -> Path:
    """A single DICOM source file on disk."""
    f = tmp_path / "source" / "scan.dcm"
    f.parent.mkdir()
    f.write_bytes(b"fake dicom content")
    return f


class TestRestructureAssetsManifest:
    """Default behaviour: a manifest is returned instead of a Path."""

    def test_symlink_returns_manifest(self, tmp_path, src_file, make_bag):
        """Default symlink mode returns a manifest mapping src to the symlink."""
        bag = make_bag([{"RID": ASSET_RID, "Filename": str(src_file)}])

        manifest = _call(bag, tmp_path / "output")

        assert isinstance(manifest, dict)
        assert len(manifest) == 1
        actual = manifest[src_file]
        assert actual.is_symlink()
        assert actual.resolve() == src_file.resolve()
        assert actual.name == src_file.name

    def test_copy_returns_manifest(self, tmp_path, src_file, make_bag):
        """use_symlinks=False copies files and returns a manifest."""
        bag = make_bag([{"RID": ASSET_RID, "Filename": str(src_file)}])

        manifest = _call(bag, tmp_path / "output", use_symlinks=False)

        assert len(manifest) == 1
        actual = manifest[src_file]
        assert not actual.is_symlink()
        assert actual.exists()
        assert actual.read_bytes() == b"fake image content"

    def test_no_assets_returns_empty_manifest(self, tmp_path, make_bag):
        """When there are no assets the manifest is empty."""
        assert _call(make_bag([]), tmp_path / "output") == {}

    def test_missing_file_skipped(self, tmp_path, make_bag):
        """Assets whose Filename does not exist on disk are skipped."""
        bag = make_bag([{"RID": ASSET_RID, "Filename": "/nonexistent/path/image.jpg"}])

        assert _call(bag, tmp_path / "output") == {}


class TestRestructureAssetsTransformer:
    """``file_transformer`` receives (src, suggested dest) and its result is the manifest value."""

    def test_transformer_called_with_src_and_suggested_dest(self, tmp_path, src_file, make_bag):
        """file_transformer receives (src_path, suggested_dest_path)."""
        out_dir = tmp_path / "output"
        bag = make_bag([{"RID": ASSET_RID, "Filename": str(src_file)}])
        calls: list[tuple[Path, Path]] = []

        def transformer(src: Path, dest: Path) -> Path:
            calls.append((src, dest))
            dest.write_bytes(b"transformed")
            return dest

        _call(bag, out_dir, file_transformer=transformer)

        assert len(calls) == 1
        got_src, got_dest = calls[0]
        assert got_src == src_file
        # Suggested dest keeps original filename, placed under the type/group dirs
        assert got_dest.name == src_file.name
        assert got_dest.is_relative_to(out_dir)

    def test_transformer_extension_change_reflected_in_manifest(self, tmp_path, src_dcm, make_bag):
        """When transformer changes the extension the manifest maps src.dcm -> dest.png."""
        bag = make_bag([{"RID": ASSET_RID, "Filename": str(src_dcm)}])

        def dcm_to_png(src: Path, dest: Path) -> Path:
            png = dest.with_suffix(".png")
            png.write_bytes(b"png data")
            return png

        manifest = _call(bag, tmp_path / "output", file_transformer=dcm_to_png)

        assert len(manifest) == 1
        actual = manifest[src_dcm]
        assert actual.suffix == ".png"
        assert actual.exists()
        assert actual.read_bytes() == b"png data"
        # Original .dcm should NOT have been created at the suggested path
        assert not (actual.parent / src_dcm.name).exists()

    def test_transformer_replaces_symlink_copy_logic(self, tmp_path, src_file, make_bag):
        """When file_transformer is provided, use_symlinks is ignored and no symlink is created.

        Also pins that the path the transformer returns is the manifest value.
        """
        bag = make_bag([{"RID": ASSET_RID, "Filename": str(src_file)}])
        transformer_calls = 0

        def transformer(src: Path, dest: Path) -> Path:
            nonlocal transformer_calls
            transformer_calls += 1
            dest.write_bytes(b"converted")
            return dest

        # use_symlinks=True would normally create a symlink; transformer should override that
        manifest = _call(bag, tmp_path / "output", use_symlinks=True, file_transformer=transformer)

        assert transformer_calls == 1
        actual = manifest[src_file]
        assert not actual.is_symlink()
        assert actual.read_bytes() == b"converted"

    def test_transformer_multiple_assets(self, tmp_path, make_bag):
        """Transformer is called once per asset; manifest has one entry per asset."""
        src_dir = tmp_path / "source"
        src_dir.mkdir()
        files = []
        for i in range(3):
            f = src_dir / f"scan_{i}.dcm"
            f.write_bytes(f"content {i}".encode())
            files.append(f)
        assets = [{"RID": make_rid(10 + i), "Filename": str(files[i])} for i in range(3)]
        bag = make_bag(assets)

        converted: list[Path] = []

        def transformer(src: Path, dest: Path) -> Path:
            out = dest.with_suffix(".png")
            out.write_bytes(b"png")
            converted.append(out)
            return out

        manifest = _call(bag, tmp_path / "output", file_transformer=transformer)

        assert len(manifest) == 3
        assert len(converted) == 3
        assert set(manifest.keys()) == set(files)
        for actual in manifest.values():
            assert actual.suffix == ".png"
            assert actual.exists()


class TestRestructureAssetsSplitParent:
    """Split-type parent datasets are transparent in the output path."""

    def test_split_parent_transparent_in_type_path(self, tmp_path, src_file, make_bag, monkeypatch):
        """Split-type parent datasets are transparent: their type doesn't add a path component.

        When a type_to_dir_map is provided and a dataset's type is NOT in the map
        (e.g. "Split"), that dataset is treated as a structural container and does
        not contribute a directory component. Its children (Training, Testing) still
        get their own clean paths via their own types.
        """
        out_dir = tmp_path / "output"
        bag = make_bag([{"RID": ASSET_RID, "Filename": str(src_file)}])
        monkeypatch.setattr(
            restructure_mod, "_build_dataset_type_path_map", lambda b, sel=None: {TRAIN_DATASET_RID: ["train"]}
        )
        monkeypatch.setattr(
            restructure_mod, "_get_asset_dataset_mapping", lambda b, asset_table: {ASSET_RID: TRAIN_DATASET_RID}
        )

        manifest = _call(bag, out_dir, type_to_dir_map={"Training": "train", "Testing": "test"})

        assert len(manifest) == 1
        rel = manifest[src_file].relative_to(out_dir)
        # train/filename, NOT split/train/filename
        assert rel.parts[0] == "train", f"Expected first dir 'train', got {rel}"
        assert len(rel.parts) == 2, f"Expected 2 path parts (dir/file), got {rel.parts}"

    def test_split_parent_transparent_with_default_type_map(self, tmp_path, src_file, make_bag, monkeypatch):
        """Split-type parent is transparent even when using the default type_to_dir_map.

        The default map contains Training->training and Testing->testing but NOT Split.
        Passing type_to_dir_map=None (the default) should therefore also make a
        Split-typed dataset transparent: its children land directly under
        training/ or testing/, not under split/training/ or split/testing/.
        """
        out_dir = tmp_path / "output"
        bag = make_bag([{"RID": ASSET_RID, "Filename": str(src_file)}])
        # Simulate: Split parent has no path component; Training child maps to ["training"]
        monkeypatch.setattr(
            restructure_mod, "_build_dataset_type_path_map", lambda b, sel=None: {TRAIN_DATASET_RID: ["training"]}
        )
        monkeypatch.setattr(
            restructure_mod, "_get_asset_dataset_mapping", lambda b, asset_table: {ASSET_RID: TRAIN_DATASET_RID}
        )

        # Call without explicit type_to_dir_map: uses the built-in default
        manifest = _call(bag, out_dir)

        assert len(manifest) == 1
        rel = manifest[src_file].relative_to(out_dir)
        assert rel.parts[0] == "training", f"Expected first dir 'training', got {rel}"
        assert len(rel.parts) == 2, (
            f"Expected exactly 2 path parts (training/file), got {rel.parts}. "
            f"'split/' must not appear as a prefix when using the default type map."
        )
