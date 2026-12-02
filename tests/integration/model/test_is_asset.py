"""Tests for strict asset table detection (read-only, on the shared demo catalog)."""


class TestIsAsset:
    """Test that is_asset enforces NOT NULL constraints on asset columns."""

    def test_proper_asset_table_detected(self, demo_catalog_ro):
        """Image table (proper asset) should be detected as asset."""
        assert demo_catalog_ro.ml.model.is_asset("Image") is True

    def test_table_with_nullable_url_not_asset(self, demo_catalog_ro):
        """Report table (nullable URL/Length/MD5) should NOT be an asset."""
        # Report has asset-like columns but nullable URL/Length/MD5
        assert demo_catalog_ro.ml.model.is_asset("Report") is False

    def test_regular_table_not_asset(self, demo_catalog_ro):
        """Subject table (no asset columns) should NOT be an asset."""
        assert demo_catalog_ro.ml.model.is_asset("Subject") is False
