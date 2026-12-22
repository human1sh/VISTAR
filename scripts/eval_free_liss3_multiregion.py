#!/usr/bin/env python3
"""Multi-region FREE ISRO ResourceSat-2A LISS-3 (23.5 m) water-body benchmark for VISTAR.

Preserves Cartosat-3 MX (1.1 m) as a high-resolution reference while testing what
can be recovered nationwide on freely downloadable ISRO LISS-3 L2 imagery:
  1. Vizianagaram (2026-12-14): Cross-resolution survival check against the 281
     Cartosat-3 reference polygons (by pond area bin: <0.5, 0.5-1.5, 1.5-5.0, >=5.0 ha).
  2. Bengaluru (2026-12-13, zero-shot): Urban lake & water-body inventory via
     MNDWI > 0.0 & NDVI < 0.2 (plus NDWI agreement stats).

Saves: outputs/reports/liss3_multiregion_eval.json
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.warp import transform
from scipy.ndimage import label as nd_label

ROOT = Path(__file__).resolve().parents[1]


def _find_band(scene_root: Path, name: str) -> Path:
    hits = list(scene_root.rglob(name))
    if not hits:
        raise FileNotFoundError(f"Could not find {name} under {scene_root}")
    return hits[0]


def _load_indices(scene_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    with rasterio.open(_find_band(scene_root, "BAND2.tif")) as ds:
        g = ds.read(1).astype(np.float32)
        crs = ds.crs
        tr = ds.transform
    with rasterio.open(_find_band(scene_root, "BAND3.tif")) as ds:
        r = ds.read(1).astype(np.float32)
    with rasterio.open(_find_band(scene_root, "BAND4.tif")) as ds:
        nir = ds.read(1).astype(np.float32)
    with rasterio.open(_find_band(scene_root, "BAND5.tif")) as ds:
        swir = ds.read(1).astype(np.float32)
    valid = (g > 0) & (r > 0) & (nir > 0) & (swir > 0)
    ndwi = np.where(valid, (g - nir) / np.maximum(g + nir, 1e-6), np.nan)
    mndwi = np.where(valid, (g - swir) / np.maximum(g + swir, 1e-6), np.nan)
    ndvi = np.where(valid, (nir - r) / np.maximum(nir + r, 1e-6), np.nan)
    water = valid & (mndwi > 0.0) & (ndvi < 0.2)
    return water, ndwi, mndwi, valid, (crs, tr)


def _size_bin(area_ha: float) -> str:
    if area_ha < 0.5:
        return "<0.5_ha"
    if area_ha < 1.5:
        return "0.5-1.5_ha"
    if area_ha < 5.0:
        return "1.5-5.0_ha"
    return ">=5.0_ha"


def _eval_vizianagaram(scene_root: Path) -> dict[str, Any]:
    water, _ndwi, mndwi, valid, (crs, tr) = _load_indices(scene_root)
    h, w = water.shape
    px_ha = abs(tr.a * tr.e) / 10000.0

    audit = json.loads((ROOT / "outputs" / "reports" / "water_asset_audit.json").read_text(encoding="utf-8"))
    assets = [a for a in audit["assets"] if int(a.get("valid_px", 0)) > 0 and float(a.get("registered_area_ha", 0)) > 0]
    lons = [float(a["lon"]) for a in assets]
    lats = [float(a["lat"]) for a in assets]
    xs, ys = transform("EPSG:4326", crs, lons, lats)

    by_bin_tot: Counter[str] = Counter()
    by_bin_hit: Counter[str] = Counter()
    tot_in_scene = 0
    tot_detected = 0
    for a, x, y in zip(assets, xs, ys):
        col_f, row_f = ~tr * (x, y)
        rr, cc = int(round(row_f)), int(round(col_f))
        if not (1 <= rr < h - 1 and 1 <= cc < w - 1):
            continue
        if not valid[rr, cc]:
            continue
        sb = _size_bin(float(a["registered_area_ha"]))
        by_bin_tot[sb] += 1
        tot_in_scene += 1
        # Detect if any pixel in 3x3 (~70m) around centroid is classified open water
        if bool(water[rr - 1 : rr + 2, cc - 1 : cc + 2].any()):
            by_bin_hit[sb] += 1
            tot_detected += 1

    survival_by_bin = {
        k: {
            "hit": int(by_bin_hit[k]),
            "total": int(by_bin_tot[k]),
            "survival_rate": round(by_bin_hit[k] / max(1, by_bin_tot[k]), 4),
        }
        for k in ("<0.5_ha", "0.5-1.5_ha", "1.5-5.0_ha", ">=5.0_ha")
        if by_bin_tot[k] > 0
    }
    return {
        "aoi": "vizianagaram",
        "sensor": "ResourceSat-2A LISS-3 L2 (23.5 m, free)",
        "px_area_m2": round(px_ha * 10000.0, 1),
        "valid_px": int(valid.sum()),
        "water_area_ha_full_scene": round(float(water.sum()) * px_ha, 1),
        "cartosat3_ref_ponds_covered": tot_in_scene,
        "liss3_ponds_recovered": tot_detected,
        "overall_recovery_rate": round(tot_detected / max(1, tot_in_scene), 4),
        "recovery_by_size_bin_ha": survival_by_bin,
        "note": "Compares Dec 2026 free LISS-3 (23.5 m) against Oct 2020 Cartosat-3 (1.1 m) reference polygons (seasonal/multi-year difference applies).",
    }


def _eval_city_zeroshot(aoi: str, scene_root: Path) -> dict[str, Any]:
    water, ndwi, _mndwi, valid, (_crs, tr) = _load_indices(scene_root)
    px_ha = abs(tr.a * tr.e) / 10000.0
    labeled, n_cc = nd_label(water)
    sizes = np.bincount(labeled.ravel())[1:] if n_cc else np.zeros(0, dtype=np.int64)
    # Count discrete water bodies >= 0.5 ha (~9 px at 23.5 m)
    min_px = max(1, int(round(0.5 / px_ha)))
    n_ge_0p5ha = int((sizes >= min_px).sum())
    min_px_5ha = max(1, int(round(5.0 / px_ha)))
    n_ge_5ha = int((sizes >= min_px_5ha).sum())
    ndwi_water = valid & (ndwi > 0.0)
    inter = int((water & ndwi_water).sum())
    union = int((water | ndwi_water).sum())
    return {
        "aoi": aoi,
        "sensor": "ResourceSat-2A LISS-3 L2 (23.5 m, free)",
        "px_area_m2": round(px_ha * 10000.0, 1),
        "valid_px": int(valid.sum()),
        "total_water_ha": round(float(water.sum()) * px_ha, 1),
        "water_bodies_ge_0p5ha": n_ge_0p5ha,
        "water_bodies_ge_5ha": n_ge_5ha,
        "mndwi_vs_ndwi_iou": round(inter / max(1, union), 4),
    }


def main() -> None:
    base = ROOT / "data" / "raw" / "liss3"
    out: dict[str, Any] = {"schema_version": "1.0", "data_mode": "REAL_SOVEREIGN_FREE_ISRO", "regions": []}

    viz_dir = base / "vizianagaram_p104" if (base / "vizianagaram_p104").exists() else base / "vizianagaram"
    if viz_dir.exists() and list(viz_dir.rglob("BAND2.tif")):
        r = _eval_vizianagaram(viz_dir)
        out["regions"].append(r)
        print("VIZIANAGARAM:", json.dumps(r, indent=2))

    blr_dir = base / "bengaluru"
    if blr_dir.exists() and list(blr_dir.rglob("BAND2.tif")):
        r = _eval_city_zeroshot("bengaluru", blr_dir)
        out["regions"].append(r)
        print("BENGALURU:", json.dumps(r, indent=2))

    out_path = ROOT / "outputs" / "reports" / "liss3_multiregion_eval.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
