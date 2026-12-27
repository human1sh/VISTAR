#!/usr/bin/env python3
"""Stream and clip ESA WorldCover 2021 (10 m) COG tiles for VISTAR cities.

Uses public AWS S3 Cloud-Optimized GeoTIFFs (no auth required) via rasterio
HTTP range reads, downloading only each city's exact bounding box (typically
~5-15 MB per city instead of multi-hundred-MB 3x3 deg tiles).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.geofm_dataset import CITY_SCENE_DIRS  # noqa: E402
from src.data.sar_opt_align import find_cartodem_file  # noqa: E402

WORLDCOVER_BASE_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"
)


def worldcover_tile_name(lon: float, lat: float) -> str:
    """Return the 3x3-degree ESA WorldCover tile ID containing (lon, lat)."""
    lat_sw = int(math.floor(lat / 3.0) * 3)
    lon_sw = int(math.floor(lon / 3.0) * 3)
    ns = "N" if lat_sw >= 0 else "S"
    ew = "E" if lon_sw >= 0 else "W"
    return f"{ns}{abs(lat_sw):02d}{ew}{abs(lon_sw):03d}"


def tiles_for_bbox(west: float, south: float, east: float, north: float) -> list[str]:
    """Return sorted unique 3x3-degree WorldCover tile IDs intersecting a WGS84 bbox."""
    tiles: set[str] = set()
    lat0 = int(math.floor(south / 3.0) * 3)
    lat1 = int(math.floor((north - 1e-6) / 3.0) * 3)
    lon0 = int(math.floor(west / 3.0) * 3)
    lon1 = int(math.floor((east - 1e-6) / 3.0) * 3)
    for la in range(lat0, lat1 + 1, 3):
        for lo in range(lon0, lon1 + 1, 3):
            tiles.add(worldcover_tile_name(lo + 0.1, la + 0.1))
    return sorted(tiles)


def fetch_city_worldcover(
    city: str,
    bbox_wgs84: tuple[float, float, float, float],
    out_path: Path,
    pad_deg: float = 0.0,
    overwrite: bool = False,
) -> Path:
    """Clip ESA WorldCover 2021 10 m COG(s) to ``bbox_wgs84`` and save compressed GeoTIFF."""
    if out_path.exists() and not overwrite:
        print(f"[{city}] Exists -> {out_path} (skip, pass --overwrite to refresh)", flush=True)
        return out_path

    w, s, e, n = bbox_wgs84
    w, s, e, n = w - pad_deg, s - pad_deg, e + pad_deg, n + pad_deg
    tile_ids = tiles_for_bbox(w, s, e, n)
    print(f"[{city}] Streaming WorldCover tiles {tile_ids} for bbox ({w:.3f},{s:.3f},{e:.3f},{n:.3f})...", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if len(tile_ids) == 1:
        url = f"{WORLDCOVER_BASE_URL}/ESA_WorldCover_10m_2021_v200_{tile_ids[0]}_Map.tif"
        with rasterio.open(url) as src:
            cw = max(w, src.bounds.left)
            cs = max(s, src.bounds.bottom)
            ce = min(e, src.bounds.right)
            cn = min(n, src.bounds.top)
            win = from_bounds(cw, cs, ce, cn, src.transform).round_offsets().round_lengths()
            arr = src.read(1, window=win)
            transform = src.window_transform(win)
            profile = src.profile.copy()
            profile.update(
                height=arr.shape[0],
                width=arr.shape[1],
                transform=transform,
                compress="lzw",
                tiled=True,
                nodata=0,
            )
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(arr, 1)
    else:
        srcs = [
            rasterio.open(f"{WORLDCOVER_BASE_URL}/ESA_WorldCover_10m_2021_v200_{tid}_Map.tif")
            for tid in tile_ids
        ]
        try:
            mosaic, transform = merge(srcs, bounds=(w, s, e, n), nodata=0)
            profile = srcs[0].profile.copy()
            profile.update(
                height=mosaic.shape[1],
                width=mosaic.shape[2],
                transform=transform,
                compress="lzw",
                tiled=True,
                nodata=0,
            )
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(mosaic[0].astype(np.uint8), 1)
        finally:
            for src in srcs:
                src.close()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[{city}] Saved {out_path} ({size_mb:.2f} MB)", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch clipped ESA WorldCover 2021 10 m GeoTIFFs for VISTAR cities.")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--cities", nargs="+", default=list(CITY_SCENE_DIRS.keys()))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for city in args.cities:
        if city in CITY_SCENE_DIRS:
            _, _, carto_rel, wc_rel = CITY_SCENE_DIRS[city]
            carto_root = args.raw_dir / carto_rel
            wc_dir = args.raw_dir / wc_rel
        else:
            carto_root = args.raw_dir / "cartodem" / city
            wc_dir = args.raw_dir / "worldcover" / city

        dem_path = find_cartodem_file(carto_root)
        with rasterio.open(dem_path) as ds:
            bbox_wgs84 = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
        out_path = wc_dir / f"worldcover_2021_{city}.tif"
        fetch_city_worldcover(city, bbox_wgs84, out_path, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
