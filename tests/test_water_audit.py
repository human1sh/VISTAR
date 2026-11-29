"""Tests for post-monsoon Cartosat-3 water-asset utilization audit."""

from __future__ import annotations

import numpy as np

from src.eval.water_audit import build_polygon_roi_mask, classify_pond_fill


def test_build_polygon_roi_mask_excludes_corners() -> None:
    # Diamond polygon inside [10, 10, 50, 50] bbox should cover ~50% of bbox pixels
    poly = [[30.0, 10.0], [50.0, 30.0], [30.0, 50.0], [10.0, 30.0]]
    mask = build_polygon_roi_mask((64, 64), [10.0, 10.0, 50.0, 50.0], poly)
    bbox_area = 40 * 40
    assert 0.45 * bbox_area <= int(mask.sum()) <= 0.56 * bbox_area


def test_classify_pond_fill_states() -> None:
    valid = np.ones((20, 20), dtype=bool)

    # Active open water: high NDWI, low NDVI
    active = classify_pond_fill(
        np.full((20, 20), 0.40, dtype=np.float32),
        np.full((20, 20), 0.02, dtype=np.float32),
        valid,
    )
    assert active["status"] == "ACTIVE_FILLED"
    assert active["fill_fraction"] == 1.0

    # Vegetated / dry pond: low NDWI, high NDVI
    dry = classify_pond_fill(
        np.full((20, 20), 0.10, dtype=np.float32),
        np.full((20, 20), 0.35, dtype=np.float32),
        valid,
    )
    assert dry["status"] == "DRY_OR_SILTED"
    assert dry["fill_fraction"] == 0.0

    # Partially filled (25% open water)
    ndwi = np.full((20, 20), 0.10, dtype=np.float32)
    ndvi = np.full((20, 20), 0.30, dtype=np.float32)
    ndwi[:10, :10] = 0.38
    ndvi[:10, :10] = 0.05
    partial = classify_pond_fill(ndwi, ndvi, valid)
    assert partial["status"] == "PARTIAL_STRESSED"
    assert partial["fill_fraction"] == 0.25
