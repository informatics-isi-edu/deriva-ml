"""Live tests for ``apply_catalog_annotations``.

The navbar menu content (sections, vocabulary/asset routing) is covered
server-free by ``tests/unit/schema/test_annotations.py``; these tests check only
that the annotations reach the catalog and that re-applying overwrites them.
Each reads the annotations back from a freshly fetched catalog model, so it
sees what the server stored rather than the local model's copy.
"""

from __future__ import annotations

from deriva.core.utils.core_utils import tag as deriva_tags


def test_apply_catalog_annotations_writes_to_catalog(empty_ml):
    """Default apply stores the chaise config, display and bulk-upload annotations."""
    empty_ml.create_asset("UploadAsset")

    empty_ml.apply_catalog_annotations()

    stored = empty_ml.catalog.getCatalogModel().annotations
    assert deriva_tags.display in stored

    chaise = stored[deriva_tags.chaise_config]
    assert chaise["navbarBrandText"] == "ML Data Browser"
    assert chaise["headTitle"] == "Catalog ML"
    assert chaise["systemColumnsDisplayEntry"] == ["RID"]
    assert chaise["systemColumnsDisplayCompact"] == ["RID"]
    assert chaise["deleteRecord"] is True
    assert chaise["showFaceting"] is True
    assert chaise["defaultTable"] == {"table": "Dataset", "schema": "deriva-ml"}
    assert chaise["navbarMenu"]["children"], "navbar menu was not stored"

    # The bulk-upload spec has a mapping for the asset table created above.
    mappings = stored[deriva_tags.bulk_upload]["asset_mappings"]
    assert any(m.get("target_table", [None, None])[-1] == "UploadAsset" for m in mappings), (
        f"no bulk-upload mapping for UploadAsset in {[m.get('target_table') for m in mappings]}"
    )


def test_apply_catalog_annotations_overwrites_previous_branding(empty_ml):
    """Applying twice with different branding leaves only the second branding stored."""
    empty_ml.apply_catalog_annotations(navbar_brand_text="First", head_title="First Title")
    empty_ml.apply_catalog_annotations(navbar_brand_text="Second", head_title="Second Title")

    chaise = empty_ml.catalog.getCatalogModel().annotations[deriva_tags.chaise_config]
    assert chaise["navbarBrandText"] == "Second"
    assert chaise["headTitle"] == "Second Title"
