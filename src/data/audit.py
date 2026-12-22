"""Audit ISRO Cartosat-3 MX GeoTIFF bands and OpenStreetMap geospatial labels."""

from __future__ import annotations

import json
import rasterio
import numpy as np
from typing import Any
from pathlib import Path
from pyproj import Transformer
from collections import Counter
from src.config import resolve_path

def parse_band_meta(meta_path: Path) -> dict[str, str]:
    """Parse key=value lines from Cartosat-3 BAND_META.txt."""
    meta: dict[str, str] = {}
    if not meta_path.exists():
        return meta
    with open(meta_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
    return meta

def map_osm_element_to_class(tags: dict[str, str], width_px: float = 0.0, height_px: float = 0.0, gsd_m: float = 1.1, ) -> tuple[str | None, str]:
    """Map an OSM water polygon to the canonical `pond` class.
    Returns (class_name_or_None, reason).
    """
    if tags.get("water") == "pond" or (tags.get("natural") == "water" and tags.get("water") not in ("river",)):
        return "pond", "osm:water_basin"
    return None, "unmapped"

def run_dataset_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    """Audit raw Cartosat-3 GeoTIFF bands, CRS, radiometry, and OSM label support."""
    scene_dir   = resolve_path(cfg, cfg["paths"]["raw_scene_dir"])
    osm_path    = resolve_path(cfg, cfg["paths"][    "osm_cache"])
    reports_dir = resolve_path(cfg, cfg["paths"][  "reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    meta        = parse_band_meta(scene_dir / "BAND_META.txt")
    band_stats: dict[str, dict[str, Any]] = {}
    crs_str     = ""
    shape       = (0, 0)
    res         = (1.1, 1.1)
    bounds_dict: dict[str, float] = {}
    transform   = None
    valid_ds    = None
    for b_idx, b_name in [(1, "Blue"), (2, "Green"), (3, "Red"), (4, "NIR")]:
        tif_path = scene_dir / f"BAND{b_idx}.tif"
        with rasterio.open(tif_path) as src:
            if b_idx == 1:
                crs_str = str(src.crs)
                shape = (src.height, src.width)
                res = (float(src.res[0]), float(src.res[1]))
                bounds_dict = {"left" : float(src.bounds.left ), "bottom": float(src.bounds.bottom),
                               "right": float(src.bounds.right), "top"   : float(src.bounds.top   )}
                transform = src.transform
            arr        = src.read(1, out_shape=(src.height // 16, src.width // 16))
            band_valid = arr > 0
            valid_ds   = band_valid if valid_ds is None else (valid_ds & band_valid)
            nz         = arr[band_valid]
            band_stats[f"BAND{b_idx}_{b_name}"] = {"dtype"          : str(src.dtypes[0]),
                                                   "nodata"         : src.nodata,
                                                   "valid_fraction" : round(float(len(nz) / arr.size), 4),
                                                   "min"            : int(nz.min()),
                                                   "p2"             : round(float(np.percentile(nz, 2)), 1),
                                                   "p50"            : round(float(np.percentile(nz, 50)), 1),
                                                   "p98"            : round(float(np.percentile(nz, 98)), 1),
                                                   "max"            : int(nz.max())}

    # Audit OSM labels projected into Cartosat-3 valid swath
    class_counts: Counter[str] = Counter()
    total_osm_elements         = 0
    valid_mapped_elements      = 0
    if osm_path.exists() and transform is not None:
        with open(osm_path, "r", encoding="utf-8") as f:
            osm_data = json.load(f)
        elements           = osm_data.get("elements", [])
        total_osm_elements = len(elements)
        to_utm             = Transformer.from_crs("EPSG:4326", crs_str, always_xy=True)
        inv_t              = ~transform
        H, W               = shape
        gsd                = res[0]
        for e in elements:
            pts = []
            if e["type"] == "node":
                pts = [(e["lon"], e["lat"])]
            elif e["type"] == "way" and "geometry" in e:
                pts = [(p["lon"], p["lat"]) for p in e["geometry"]]
            elif e["type"] == "relation" and "members" in e:
                for m in e["members"]:
                    for p in m.get("geometry", []):
                        pts.append((p["lon"], p["lat"]))
            if not pts:
                continue
            lons, lats = zip(*pts)
            xs, ys     = to_utm.transform(lons, lats)
            cols, rows = inv_t * (np.asarray(xs), np.asarray(ys))
            x1, x2     = float(np.min(cols)), float(np.max(cols))
            y1, y2     = float(np.min(rows)), float(np.max(rows))
            cx, cy     = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if not (0 <= cx < W and 0 <= cy < H):
                continue
            r_ds = min(int(cy // 16), valid_ds.shape[0] - 1)
            c_ds = min(int(cx // 16), valid_ds.shape[1] - 1)
            if not valid_ds[r_ds, c_ds]:
                continue
            cname, _ = map_osm_element_to_class(e.get("tags", {}), x2 - x1, y2 - y1, gsd)
            if cname is not None:
                class_counts[cname] += 1
                valid_mapped_elements += 1
    canonical_counts = {cname: int(class_counts.get(cname, 0)) for _, cname in sorted(cfg["classes"].items())}
    report = {"satellite"                 : meta.get("SatID", "CARTOSAT-3"),
              "sensor"                    : meta.get("Sensor", "MX"),
              "date_of_pass"              : meta.get("DateOfPass", "30-Oct-2020"),
              "scene_center_lat"          : float(meta.get("SceneCenterLat", 18.0818)),
              "scene_center_lon"          : float(meta.get("SceneCenterLon", 83.3651)),
              "sun_elevation_deg"         : float(meta.get("SunElevationAtCenter", 47.33)),
              "sun_azimuth_deg"           : float(meta.get("SunAzimuthAtCenter", 136.63)),
              "crs"                       : crs_str,
              "dimensions_px"             : {"height": shape[0], "width": shape[1]},
              "gsd_m"                     : {"x": res[0], "y": res[1]},
              "utm_bounds"                : bounds_dict,
              "bands"                     : band_stats,
              "label_source"              : "OpenStreetMap vector geometries projected to EPSG:32644 (raw ISRO Cartosat-3 MX GeoTIFFs are unlabeled)",
              "osm_total_elements"        : total_osm_elements,
              "osm_valid_mapped_in_swath" : valid_mapped_elements,
              "canonical_class_counts"    : canonical_counts,
              "absent_classes_in_scene"   : [k for k, v in canonical_counts.items() if v == 0],
              "ultra_rare_classes_lt_10"  : [k for k, v in canonical_counts.items() if 0 < v < 10]}
    out_json = reports_dir / "dataset_audit.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
