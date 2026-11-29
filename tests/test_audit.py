"""Tests for Cartosat-3 metadata parsing and OSM pond class mapping."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.audit import map_osm_element_to_class, parse_band_meta
from src.data.tiling import SceneObject, estimate_osm_raster_shift


def test_map_osm_element_to_pond() -> None:
    assert map_osm_element_to_class({"water": "pond"}, 80.0, 80.0, 1.1)[0] == "pond"
    assert map_osm_element_to_class({"natural": "water"}, 250.0, 250.0, 1.1)[0] == "pond"
    assert map_osm_element_to_class({"natural": "water", "water": "lake"}, 120.0, 40.0, 1.1)[0] == "pond"
    assert map_osm_element_to_class({"natural": "water", "water": "river"}, 120.0, 40.0, 1.1)[0] is None
    assert map_osm_element_to_class({"building": "residential"}, 40.0, 40.0, 1.1)[0] is None


def test_parse_band_meta(tmp_path: Path) -> None:
    meta_file = tmp_path / "BAND_META.txt"
    meta_file.write_text("SatID=CARTOSAT-3\nSensor=MX\nNoScans=18767\n", encoding="utf-8")
    parsed = parse_band_meta(meta_file)
    assert parsed["SatID"] == "CARTOSAT-3"
    assert parsed["Sensor"] == "MX"
    assert parsed["NoScans"] == "18767"


def test_estimate_osm_raster_shift_recovers_translation() -> None:
    # Water square at x=[60:100], y=[40:80] in downsampled coords (scale=2 -> full x=[120:200], y=[80:160])
    water = np.zeros((128, 128), dtype=bool)
    water[40:80, 60:100] = True
    # OSM object shifted by (-16, +24) full px -> expected recovery dx=+16, dy=-24
    obj = SceneObject(
        osm_id=1,
        class_id=0,
        class_name="pond",
        x1=104.0,
        y1=104.0,
        x2=184.0,
        y2=184.0,
    )
    dx, dy, gain = estimate_osm_raster_shift(water, [obj], downsample=2, max_shift_px=40)
    assert dx == 16.0
    assert dy == -24.0
    assert gain > 1.5
