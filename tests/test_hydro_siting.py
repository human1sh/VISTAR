"""Unit tests for D8 flow accumulation and check-dam candidate siting."""

from __future__ import annotations

import numpy as np

from src.eval.hydro_siting import (
    candidates_to_geojson,
    compute_d8_flow_accumulation,
    compute_d8_flow_direction,
    compute_slope_deg,
    score_checkdam_sites,
)


def test_d8_flow_accumulates_down_planar_slope() -> None:
    yy, xx = np.mgrid[0:10, 0:10].astype(np.float32)
    dem = 100.0 - 2.0 * xx - 1.0 * yy  # slopes smoothly toward bottom-right
    fdir = compute_d8_flow_direction(dem, pixel_size_m=30.0)
    facc = compute_d8_flow_accumulation(fdir)

    assert facc.shape == dem.shape
    assert int(facc.min()) == 1
    # Outlet corner collects upstream drainage.
    assert int(facc[-1, -1]) > int(facc[0, 0])


def test_slope_deg_flat_vs_tilted() -> None:
    flat = np.full((8, 8), 50.0, dtype=np.float32)
    assert np.allclose(compute_slope_deg(flat, pixel_size_m=30.0), 0.0)

    yy, xx = np.mgrid[0:8, 0:8].astype(np.float32)
    tilted = 30.0 * xx  # 45-degree slope at 30 m spacing
    slope = compute_slope_deg(tilted, pixel_size_m=30.0)
    assert np.allclose(slope, 45.0, atol=0.1)


def test_score_checkdam_sites_and_geojson_serialization() -> None:
    yy, xx = np.mgrid[0:48, 0:48].astype(np.float32)
    dem = 120.0 - 0.5 * yy + 0.04 * (xx - 24.0) ** 2  # V-shaped valley along x=24
    water = np.zeros_like(dem, dtype=bool)
    water[42:46, 22:26] = True

    cands, score_map, facc, _slope = score_checkdam_sites(
        dem, pixel_size_m=30.0, water_mask=water, min_flow_cells=10, top_k=5, nms_radius_px=6
    )
    assert len(cands) >= 1
    assert score_map.shape == dem.shape
    assert facc.shape == dem.shape
    assert all(not water[c.row, c.col] for c in cands)
    assert cands == sorted(cands, key=lambda c: c.rank)

    gj = candidates_to_geojson(cands, crs_name="EPSG:32644")
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == len(cands)
    assert gj["features"][0]["geometry"]["type"] == "Point"
