"""Leak-free 3-city multi-sensor GeoFM chip builder, QA validator, and LOCO splitter.

Aligns ISRO ResourceSat-2A LISS-3 (G, R, NIR, SWIR @ 24 m), EOS-04 MRS SAR
(HH, HV in dB), CartoDEM (elevation & slope), and optional ESA WorldCover 10 m
macro-classes onto non-overlapping UTM chips with strict Leave-One-City-Out
(LOCO) + intra-city spatial-block cross-validation and 8-point leakage guards.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, bounds as window_bounds

from src.data.sar_opt_align import (
    EOS04_DOFA_WAVELENGTH_TOKEN,
    LISS3_WAVELENGTHS_UM,
    LISS4_CHANNEL_NAMES,
    LISS4_WAVELENGTHS_UM,
    V21_CHANNEL_NAMES,
    build_liss4_multimodal_tensor,
    build_multimodal_tensor,
    compute_dem_slope_deg,
    compute_spectral_indices,
    find_band_file,
    find_cartodem_file,
    parse_eos04_calibration_constant,
)

CITY_SCENE_DIRS: dict[str, tuple[str, str, str, str]] = {
    "anantapur": ("liss3/anantapur", "eos04/anantapur", "cartodem/anantapur", "worldcover/anantapur"),
    "bengaluru": ("liss3/bengaluru", "eos04/bengaluru", "cartodem/bengaluru", "worldcover/bengaluru"),
    "vizianagaram": (
        "liss3/vizianagaram_p104",
        "eos04/vizianagaram",
        "cartodem/vizianagaram",
        "worldcover/vizianagaram",
    ),
    "patna": ("liss3/patna", "eos04/patna", "cartodem/patna", "worldcover/patna"),
    "jaipur": ("liss3/jaipur", "eos04/jaipur", "cartodem/jaipur", "worldcover/jaipur"),
}

WORLDCOVER_TO_MACRO: dict[int, int] = {
    10: 1,
    20: 2,
    30: 2,
    40: 3,
    50: 4,
    60: 2,
    70: 2,
    80: 5,
    90: 5,
    95: 5,
    100: 2,
}

MACRO_LULC_NAMES: dict[int, str] = {
    0: "nodata",
    1: "tree",
    2: "shrub_grass_barren",
    3: "cropland",
    4: "builtup",
    5: "water_wetland",
}

_WC_LUT = np.zeros(256, dtype=np.uint8)
for _raw_code, _macro_id in WORLDCOVER_TO_MACRO.items():
    _WC_LUT[_raw_code] = _macro_id


def remap_worldcover_to_macro(wc_arr: np.ndarray) -> np.ndarray:
    """Vectorized uint8 remapping from ESA WorldCover codes to VISTAR macro-classes."""
    arr = np.asarray(wc_arr)
    if np.issubdtype(arr.dtype, np.floating):
        finite = np.isfinite(arr)
        safe = np.where(finite, arr, 0.0)
        in_range = finite & (safe >= 0.0) & (safe <= 255.0)
        idx = np.where(in_range, safe, 0.0).astype(np.int64)
    else:
        in_range = (arr >= 0) & (arr <= 255)
        idx = np.where(in_range, arr, 0).astype(np.int64)
    return _WC_LUT[idx]


def compute_spatial_hash(city: str, wgs84_bounds: tuple[float, float, float, float]) -> str:
    """Compute deterministic 16-char SHA-256 hex digest for a city chip's WGS84 bounds."""
    w, s, e, n = (float(x) for x in wgs84_bounds)
    payload = f"{city}:{w:.5f},{s:.5f},{e:.5f},{n:.5f}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Compute great-circle Haversine distance in kilometers between two WGS84 points."""
    r_earth_km = 6371.0
    phi1 = math.radians(float(lat1))
    phi2 = math.radians(float(lat2))
    dphi = math.radians(float(lat2) - float(lat1))
    dlam = math.radians(float(lon2) - float(lon1))
    a = math.sin(dphi * 0.5) ** 2 + math.cos(phi1) * math.cos(phi2) * (math.sin(dlam * 0.5) ** 2)
    return 2.0 * r_earth_km * math.asin(min(1.0, math.sqrt(a)))


def _safe_stat(arr: np.ndarray, mask: np.ndarray, fn: Any) -> float | None:
    if arr.shape != mask.shape:
        return None
    vals = arr[mask & np.isfinite(arr)]
    if vals.size == 0:
        return None
    return float(fn(vals))


def validate_chip_qa(
    opt_bands: dict[str, np.ndarray],
    hh_db: np.ndarray,
    hv_db: np.ndarray,
    elev_m: np.ndarray,
    slope_deg: np.ndarray,
    valid_mask: np.ndarray,
    crs: str,
    pixel_size_m: float,
    expected_chip_size: int,
    min_valid_frac: float = 0.95,
    expected_pixel_m_range: tuple[float, float] = (18.0, 30.0),
    sar_db_range: tuple[float, float] = (-45.0, 25.0),
    elev_m_range: tuple[float, float] = (-50.0, 4000.0),
    required_opt: tuple[str, ...] = ("G", "R", "NIR", "SWIR"),
) -> tuple[bool, list[str], dict[str, Any]]:
    """Run strict multi-sensor QA checks on a single aligned chip."""
    reasons: list[str] = []
    expected_shape = (int(expected_chip_size), int(expected_chip_size))

    if not isinstance(crs, str) or not crs.strip():
        reasons.append("empty_crs")

    px = float(pixel_size_m)
    if not (math.isfinite(px) and expected_pixel_m_range[0] <= px <= expected_pixel_m_range[1]):
        reasons.append("pixel_size_out_of_range")

    shape_ok = True
    for k in required_opt:
        if k not in opt_bands or np.asarray(opt_bands[k]).shape != expected_shape:
            shape_ok = False
            break
    for arr in (hh_db, hv_db, elev_m, slope_deg, valid_mask):
        if np.asarray(arr).shape != expected_shape:
            shape_ok = False
            break
    if not shape_ok:
        reasons.append("shape_mismatch")

    vm_arr = np.asarray(valid_mask, dtype=bool)
    valid_frac = float(vm_arr.mean()) if vm_arr.size > 0 else 0.0
    if vm_arr.sum() == 0:
        reasons.append("empty_valid_mask")
    elif valid_frac < float(min_valid_frac):
        reasons.append("low_valid_fraction")

    g_arr = np.asarray(opt_bands.get("G", np.empty(0)), dtype=np.float32)
    hh_arr = np.asarray(hh_db, dtype=np.float32)
    hv_arr = np.asarray(hv_db, dtype=np.float32)
    el_arr = np.asarray(elev_m, dtype=np.float32)
    sl_arr = np.asarray(slope_deg, dtype=np.float32)

    if shape_ok and vm_arr.sum() > 0:
        for k in required_opt:
            b = np.asarray(opt_bands[k], dtype=np.float32)[vm_arr]
            if not (np.all(np.isfinite(b)) and np.all(b > 0.0)):
                reasons.append("optical_nonfinite_or_nonpositive")
                break

        hh_v = hh_arr[vm_arr]
        hv_v = hv_arr[vm_arr]
        s_lo, s_hi = float(sar_db_range[0]), float(sar_db_range[1])
        if not (
            np.all(np.isfinite(hh_v))
            and np.all(np.isfinite(hv_v))
            and np.all((hh_v >= s_lo) & (hh_v <= s_hi))
            and np.all((hv_v >= s_lo) & (hv_v <= s_hi))
        ):
            reasons.append("sar_nonfinite_or_out_of_range")

        el_v = el_arr[vm_arr]
        e_lo, e_hi = float(elev_m_range[0]), float(elev_m_range[1])
        if not (np.all(np.isfinite(el_v)) and np.all((el_v >= e_lo) & (el_v <= e_hi))):
            reasons.append("elev_nonfinite_or_out_of_range")

        sl_v = sl_arr[vm_arr]
        if not (np.all(np.isfinite(sl_v)) and np.all((sl_v >= 0.0) & (sl_v <= 89.9))):
            reasons.append("slope_nonfinite_or_out_of_range")

    stats_mask = vm_arr if shape_ok else np.zeros((0,), dtype=bool)
    stats = {
        "valid_fraction": valid_frac,
        "opt_g_median": _safe_stat(g_arr, stats_mask, np.median) if shape_ok else None,
        "hh_db_mean": _safe_stat(hh_arr, stats_mask, np.mean) if shape_ok else None,
        "hv_db_mean": _safe_stat(hv_arr, stats_mask, np.mean) if shape_ok else None,
        "elev_m_median": _safe_stat(el_arr, stats_mask, np.median) if shape_ok else None,
        "slope_deg_mean": _safe_stat(sl_arr, stats_mask, np.mean) if shape_ok else None,
    }
    return len(reasons) == 0, reasons, stats


def _reproject_open_band(
    src_ds: Any,
    dst_crs: Any,
    dst_transform: Any,
    dst_shape: tuple[int, int],
    resampling: Resampling = Resampling.bilinear,
    src_band: int = 1,
) -> np.ndarray:
    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    reproject(
        source=rasterio.band(src_ds, src_band),
        destination=dst,
        src_transform=src_ds.transform,
        src_crs=src_ds.crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=resampling,
        dst_nodata=np.nan,
    )
    return dst


def _assign_city_spatial_blocks(records: list[dict[str, Any]], grid_n: int = 3) -> None:
    if not records:
        return
    rows = [int(r["row0"]) for r in records]
    cols = [int(r["col0"]) for r in records]
    min_r, max_r = min(rows), max(rows)
    min_c, max_c = min(cols), max(cols)
    span_r = max_r - min_r
    span_c = max_c - min_c
    for r in records:
        br = 0 if span_r == 0 else min(grid_n - 1, int(math.floor(grid_n * (r["row0"] - min_r) / span_r)))
        bc = 0 if span_c == 0 else min(grid_n - 1, int(math.floor(grid_n * (r["col0"] - min_c) / span_c)))
        r["spatial_block"] = [br, bc]


def _tile_multisensor_scene(
    city: str,
    opt_band_map: tuple[tuple[str, str], ...],
    opt_root: Path,
    eos04_root: Path,
    cartodem_root: Path,
    out_dir: Path,
    chip_size: int = 224,
    min_valid_frac: float = 0.95,
    worldcover_root: Path | None = None,
    max_chips: int = 0,
    prefilter_ds: int = 8,
    expected_pixel_m_range: tuple[float, float] = (18.0, 30.0),
    compute_water_mask: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Shared non-overlapping multi-sensor tiler for LISS-3 (4-band) and LISS-4 (3-band)."""
    opt_paths = {key: find_band_file(Path(opt_root), fname) for key, fname in opt_band_map}
    req_keys = tuple(key for key, _ in opt_band_map)

    hh_hits = sorted(Path(eos04_root).rglob("imagery_HH.tif"))
    hv_hits = sorted(Path(eos04_root).rglob("imagery_HV.tif"))
    if not hh_hits or not hv_hits:
        raise FileNotFoundError(f"Missing EOS-04 imagery_HH/HV.tif under {eos04_root}")
    hh_path, hv_path = hh_hits[0], hv_hits[0]
    k_db = parse_eos04_calibration_constant(Path(eos04_root))
    dem_path = find_cartodem_file(Path(cartodem_root))

    wc_paths: list[Path] = []
    if worldcover_root is not None and Path(worldcover_root).exists():
        wc_paths = sorted(
            p for p in Path(worldcover_root).rglob("*") if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
        )

    city_out_dir = Path(out_dir) / city
    city_out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    rejection_counts: Counter[str] = Counter()
    total_candidates = 0
    prefilter_skipped = 0
    rejected_count = 0
    total_water_px = 0
    total_valid_px = 0
    lulc_pixel_counts: Counter[int] = Counter()

    opt_datasets = {key: rasterio.open(p) for key, p in opt_paths.items()}
    wc_datasets = [rasterio.open(p) for p in wc_paths]
    try:
        with (
            rasterio.open(hh_path) as ds_hh,
            rasterio.open(hv_path) as ds_hv,
            rasterio.open(dem_path) as ds_dem,
        ):
            ds_ref = opt_datasets[req_keys[0]]
            h, w = ds_ref.height, ds_ref.width
            ref_crs = ds_ref.crs
            ref_crs_str = str(ref_crs) if ref_crs is not None else ""
            ref_transform = ds_ref.transform
            px_m = float(abs(ds_ref.res[0]))

            coarse_valid: np.ndarray | None = None
            ds_h, ds_w = 0, 0
            if prefilter_ds > 1 and h >= chip_size * 2 and w >= chip_size * 2:
                ds_h = max(1, h // prefilter_ds)
                ds_w = max(1, w // prefilter_ds)
                ds_transform = ref_transform @ Affine.scale(w / ds_w, h / ds_h)
                opt_ok = np.ones((ds_h, ds_w), dtype=bool)
                for key in req_keys:
                    arr_ds = opt_datasets[key].read(
                        1, out_shape=(ds_h, ds_w), resampling=Resampling.nearest
                    ).astype(np.float32)
                    opt_ok &= np.isfinite(arr_ds) & (arr_ds > 0.0)
                hh_ds = _reproject_open_band(ds_hh, ref_crs, ds_transform, (ds_h, ds_w), Resampling.nearest)
                hv_ds = _reproject_open_band(ds_hv, ref_crs, ds_transform, (ds_h, ds_w), Resampling.nearest)
                sar_ok = np.isfinite(hh_ds) & np.isfinite(hv_ds) & (hh_ds > 0.0) & (hv_ds > 0.0)
                dem_ds = _reproject_open_band(ds_dem, ref_crs, ds_transform, (ds_h, ds_w), Resampling.nearest)
                dem_ok = np.isfinite(dem_ds) & (dem_ds > -1000.0) & (dem_ds >= -50.0) & (dem_ds <= 4000.0)
                coarse_valid = opt_ok & sar_ok & dem_ok

            stop_early = False
            for row0 in range(0, h - chip_size + 1, chip_size):
                if stop_early:
                    break
                for col0 in range(0, w - chip_size + 1, chip_size):
                    total_candidates += 1
                    if coarse_valid is not None:
                        r0_c = int(math.floor(row0 * ds_h / h))
                        r1_c = max(r0_c + 1, int(math.ceil((row0 + chip_size) * ds_h / h)))
                        c0_c = int(math.floor(col0 * ds_w / w))
                        c1_c = max(c0_c + 1, int(math.ceil((col0 + chip_size) * ds_w / w)))
                        coarse_frac = float(coarse_valid[r0_c:r1_c, c0_c:c1_c].mean())
                        if coarse_frac < max(0.0, float(min_valid_frac) - 0.15):
                            prefilter_skipped += 1
                            rejected_count += 1
                            rejection_counts["prefilter_low_overlap"] += 1
                            continue

                    win = Window(col0, row0, chip_size, chip_size)
                    win_transform = ds_ref.window_transform(win)
                    win_shape = (chip_size, chip_size)

                    opt_bands = {
                        key: opt_datasets[key].read(1, window=win).astype(np.float32)
                        for key in req_keys
                    }
                    v_opt = np.ones(win_shape, dtype=bool)
                    for key in req_keys:
                        v_opt &= np.isfinite(opt_bands[key]) & (opt_bands[key] > 0.0)

                    hh_dn = _reproject_open_band(ds_hh, ref_crs, win_transform, win_shape, Resampling.bilinear)
                    hv_dn = _reproject_open_band(ds_hv, ref_crs, win_transform, win_shape, Resampling.bilinear)
                    v_sar = np.isfinite(hh_dn) & np.isfinite(hv_dn) & (hh_dn > 0.0) & (hv_dn > 0.0)
                    hh_db = np.where(v_sar, 20.0 * np.log10(np.maximum(hh_dn, 1.0)) - k_db, np.nan).astype(np.float32)
                    hv_db = np.where(v_sar, 20.0 * np.log10(np.maximum(hv_dn, 1.0)) - k_db, np.nan).astype(np.float32)

                    dem_raw = _reproject_open_band(ds_dem, ref_crs, win_transform, win_shape, Resampling.bilinear)
                    v_dem = np.isfinite(dem_raw) & (dem_raw > -1000.0) & (dem_raw >= -50.0) & (dem_raw <= 4000.0)
                    elev_m = np.where(v_dem, dem_raw, np.nan).astype(np.float32)
                    slope_deg = compute_dem_slope_deg(elev_m, pixel_size_m=px_m)

                    valid = v_opt & v_sar & v_dem
                    passed, reasons, qa_stats = validate_chip_qa(
                        opt_bands=opt_bands,
                        hh_db=hh_db,
                        hv_db=hv_db,
                        elev_m=elev_m,
                        slope_deg=slope_deg,
                        valid_mask=valid,
                        crs=ref_crs_str,
                        pixel_size_m=px_m,
                        expected_chip_size=chip_size,
                        min_valid_frac=min_valid_frac,
                        expected_pixel_m_range=expected_pixel_m_range,
                        required_opt=req_keys,
                    )
                    if not passed:
                        rejected_count += 1
                        for rsn in reasons:
                            rejection_counts[rsn] += 1
                        continue

                    water_mask: np.ndarray | None = None
                    if compute_water_mask and "SWIR" in opt_bands:
                        idx = compute_spectral_indices(
                            opt_bands["G"], opt_bands["R"], opt_bands["NIR"], opt_bands["SWIR"], valid
                        )
                        water_mask = (valid & (idx["mndwi"] > 0.0) & (idx["ndvi"] < 0.25)).astype(np.uint8)

                    lulc_mask: np.ndarray | None = None
                    lulc_present: list[str] = []
                    if wc_datasets:
                        wc_merged = np.full(win_shape, np.nan, dtype=np.float32)
                        for ds_wc in wc_datasets:
                            wc_part = _reproject_open_band(
                                ds_wc, ref_crs, win_transform, win_shape, Resampling.nearest
                            )
                            take = np.isnan(wc_merged) & np.isfinite(wc_part) & (wc_part > 0.0)
                            wc_merged[take] = wc_part[take]
                        lulc_mask = remap_worldcover_to_macro(wc_merged)
                        valid_lulc = lulc_mask[valid]
                        uniq_cls, cnt_cls = np.unique(valid_lulc, return_counts=True)
                        for cid, cnt in zip(uniq_cls.tolist(), cnt_cls.tolist()):
                            cid_int = int(cid)
                            if cid_int > 0 and cid_int in MACRO_LULC_NAMES:
                                lulc_pixel_counts[cid_int] += int(cnt)
                                lulc_present.append(MACRO_LULC_NAMES[cid_int])

                    chip_id = f"{city}_r{row0:05d}_c{col0:05d}"
                    npz_file = city_out_dir / f"{chip_id}.npz"
                    opt_dn = np.clip(
                        np.stack([opt_bands[k] for k in req_keys], axis=0),
                        0.0,
                        65535.0,
                    ).astype(np.uint16)
                    sar_stack = np.stack([hh_db, hv_db], axis=0).astype(np.float16)

                    payload: dict[str, Any] = {
                        "opt_dn": opt_dn,
                        "sar_db": sar_stack,
                        "dem_m": elev_m.astype(np.float16),
                        "slope_deg": slope_deg.astype(np.float16),
                        "valid_mask": valid.astype(np.uint8),
                    }
                    if water_mask is not None:
                        payload["water_mask"] = water_mask
                    if lulc_mask is not None:
                        payload["lulc_mask"] = lulc_mask
                    np.savez_compressed(npz_file, **payload)

                    utm_b = [float(x) for x in window_bounds(win, ref_transform)]
                    wgs_b = [float(x) for x in transform_bounds(ref_crs, "EPSG:4326", *utm_b)]
                    centroid = [0.5 * (wgs_b[0] + wgs_b[2]), 0.5 * (wgs_b[1] + wgs_b[3])]
                    s_hash = compute_spatial_hash(city, (wgs_b[0], wgs_b[1], wgs_b[2], wgs_b[3]))

                    v_px = int(valid.sum())
                    if water_mask is not None:
                        w_px = int(water_mask.sum())
                    elif lulc_mask is not None:
                        w_px = int((valid & (lulc_mask == 5)).sum())
                    else:
                        w_px = 0
                    total_valid_px += v_px
                    total_water_px += w_px
                    water_frac = float(w_px / max(v_px, 1))

                    rec: dict[str, Any] = {
                        "chip_id": chip_id,
                        "city": city,
                        "row0": int(row0),
                        "col0": int(col0),
                        "chip_size": int(chip_size),
                        "crs": ref_crs_str,
                        "pixel_size_m": px_m,
                        "utm_bounds": utm_b,
                        "wgs84_bounds": wgs_b,
                        "centroid_wgs84": centroid,
                        "spatial_hash": s_hash,
                        "spatial_block": [0, 0],
                        "valid_fraction": float(qa_stats["valid_fraction"]),
                        "water_fraction": water_frac,
                        "has_water": bool(water_frac >= 0.005),
                        "has_lulc": lulc_mask is not None,
                        "qa_stats": qa_stats,
                        "npz_path": npz_file.relative_to(Path(out_dir)).as_posix(),
                    }
                    if lulc_mask is not None:
                        rec["lulc_present_classes"] = lulc_present
                    records.append(rec)

                    if max_chips > 0 and len(records) >= max_chips:
                        stop_early = True
                        break
    finally:
        for ds_opt in opt_datasets.values():
            ds_opt.close()
        for ds_wc in wc_datasets:
            ds_wc.close()

    _assign_city_spatial_blocks(records, grid_n=3)

    def _agg_stat(key: str) -> float | None:
        vals = [r["qa_stats"][key] for r in records if r["qa_stats"].get(key) is not None]
        return float(np.mean(vals)) if vals else None

    city_summary: dict[str, Any] = {
        "city": city,
        "crs": ref_crs_str,
        "pixel_size_m": px_m,
        "scene_shape": [int(h), int(w)],
        "chip_size": int(chip_size),
        "total_candidate_windows": int(total_candidates),
        "prefilter_skipped": int(prefilter_skipped),
        "kept": len(records),
        "rejected": int(rejected_count),
        "rejection_reasons": {k: int(v) for k, v in sorted(rejection_counts.items())},
        "water_chips": int(sum(1 for r in records if r["has_water"])),
        "water_px_frac": float(total_water_px / max(total_valid_px, 1)) if records else 0.0,
        "has_worldcover": bool(wc_paths),
        "sensor_stats": {
            "valid_fraction_mean": _agg_stat("valid_fraction"),
            "opt_g_median_mean": _agg_stat("opt_g_median"),
            "hh_db_mean": _agg_stat("hh_db_mean"),
            "hv_db_mean": _agg_stat("hv_db_mean"),
            "elev_m_median_mean": _agg_stat("elev_m_median"),
            "slope_deg_mean": _agg_stat("slope_deg_mean"),
        },
    }
    if wc_paths and records:
        city_summary["lulc_class_fracs"] = {
            MACRO_LULC_NAMES[k]: float(lulc_pixel_counts[k] / max(total_valid_px, 1))
            for k in range(1, 6)
        }
    return records, city_summary


def tile_city_scene(
    city: str,
    liss3_root: Path,
    eos04_root: Path,
    cartodem_root: Path,
    out_dir: Path,
    chip_size: int = 224,
    min_valid_frac: float = 0.95,
    worldcover_root: Path | None = None,
    max_chips: int = 0,
    prefilter_ds: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Tile one city's aligned LISS-3 + EOS-04 + CartoDEM (+ optional WorldCover) into QA-verified .npz chips."""
    return _tile_multisensor_scene(
        city=city,
        opt_band_map=(("G", "BAND2.tif"), ("R", "BAND3.tif"), ("NIR", "BAND4.tif"), ("SWIR", "BAND5.tif")),
        opt_root=liss3_root,
        eos04_root=eos04_root,
        cartodem_root=cartodem_root,
        out_dir=out_dir,
        chip_size=chip_size,
        min_valid_frac=min_valid_frac,
        worldcover_root=worldcover_root,
        max_chips=max_chips,
        prefilter_ds=prefilter_ds,
        expected_pixel_m_range=(18.0, 30.0),
        compute_water_mask=True,
    )


def tile_liss4_eval_scene(
    city: str,
    liss4_root: Path,
    eos04_root: Path,
    cartodem_root: Path,
    worldcover_root: Path,
    out_dir: Path,
    chip_size: int = 224,
    min_valid_frac: float = 0.95,
    max_chips: int = 120,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Tile 3-band 5.8 m LISS-4 + EOS-04 + CartoDEM + WorldCover chips for cross-sensor zero-shot eval."""
    return _tile_multisensor_scene(
        city=city,
        opt_band_map=(("G", "BAND2.tif"), ("R", "BAND3.tif"), ("NIR", "BAND4.tif")),
        opt_root=liss4_root,
        eos04_root=eos04_root,
        cartodem_root=cartodem_root,
        out_dir=out_dir,
        chip_size=chip_size,
        min_valid_frac=min_valid_frac,
        worldcover_root=worldcover_root,
        max_chips=max_chips,
        prefilter_ds=8,
        expected_pixel_m_range=(4.0, 8.0),
        compute_water_mask=False,
    )


def build_loco_splits(
    chips: list[dict[str, Any]],
    val_ratio: float = 0.15,
    seed: int = 42,
    label_fractions: tuple[float, ...] = (0.10, 0.50, 1.00),
) -> dict[str, Any]:
    """Build Leave-One-City-Out folds with indivisible intra-city val blocks & nested label subsets."""
    cities = sorted({c["city"] for c in chips})
    if len(cities) < 2:
        raise ValueError(f"LOCO splits require at least 2 distinct cities; found {cities}")

    fracs_sorted = sorted(float(f) for f in label_fractions)
    folds: dict[str, Any] = {}

    for fold_idx, test_city in enumerate(cities):
        test_ids = [c["chip_id"] for c in chips if c["city"] == test_city]
        train_cities = [ct for ct in cities if ct != test_city]

        train_ids: list[str] = []
        val_ids: list[str] = []
        train_blocks: list[list[Any]] = []
        val_blocks: list[list[Any]] = []

        for city_idx, tr_city in enumerate(train_cities):
            city_chips = [c for c in chips if c["city"] == tr_city]
            blk_map: dict[tuple[int, int], list[str]] = defaultdict(list)
            for c in city_chips:
                blk = (int(c["spatial_block"][0]), int(c["spatial_block"][1]))
                blk_map[blk].append(c["chip_id"])

            blocks = sorted(blk_map.keys())
            if len(blocks) == 1:
                chosen_val_blks: set[tuple[int, int]] = set()
            else:
                city_total = max(len(city_chips), 1)
                blk_rng = np.random.default_rng(seed + fold_idx * 101 + city_idx * 17)
                best_val_blks: tuple[tuple[int, int], ...] = (blocks[0],)
                best_err = float("inf")
                for _ in range(64):
                    perm_blks = list(blocks)
                    blk_rng.shuffle(perm_blks)
                    running = 0
                    for k in range(1, len(perm_blks)):
                        running += len(blk_map[perm_blks[k - 1]])
                        err = abs((running / city_total) - float(val_ratio))
                        if err < best_err:
                            best_err = err
                            best_val_blks = tuple(perm_blks[:k])
                chosen_val_blks = set(best_val_blks)

            for blk in blocks:
                if blk in chosen_val_blks:
                    val_ids.extend(blk_map[blk])
                    val_blocks.append([tr_city, blk[0], blk[1]])
                else:
                    train_ids.extend(blk_map[blk])
                    train_blocks.append([tr_city, blk[0], blk[1]])

        # Nested deterministic stratified label_subsets from train_ids.
        train_id_set = set(train_ids)
        strata: dict[tuple[str, bool], list[str]] = defaultdict(list)
        for c in chips:
            if c["chip_id"] in train_id_set:
                strata[(c["city"], bool(c.get("has_water", False)))].append(c["chip_id"])

        rng = np.random.default_rng(seed)
        stratum_perms: dict[tuple[str, bool], list[str]] = {}
        for skey in sorted(strata.keys()):
            ids_sorted = sorted(strata[skey])
            perm_idx = rng.permutation(len(ids_sorted))
            stratum_perms[skey] = [ids_sorted[i] for i in perm_idx]

        label_subsets: dict[str, list[str]] = {}
        for frac in fracs_sorted:
            key = f"{int(round(frac * 100))}%"
            subset_ids: list[str] = []
            for skey in sorted(stratum_perms.keys()):
                perm_ids = stratum_perms[skey]
                n_s = len(perm_ids)
                if frac >= 1.0 - 1e-9:
                    k_take = n_s
                elif frac <= 0.0:
                    k_take = 0
                else:
                    k_take = min(n_s, max(1, int(round(n_s * frac))))
                subset_ids.extend(perm_ids[:k_take])
            label_subsets[key] = subset_ids

        folds[f"test_{test_city}"] = {
            "test_city": test_city,
            "train_cities": train_cities,
            "train_ids": train_ids,
            "val_ids": val_ids,
            "test_ids": test_ids,
            "train_blocks": train_blocks,
            "val_blocks": val_blocks,
            "label_subsets": label_subsets,
        }

    return folds


def _boxes_overlap_strict(a: list[float], b: list[float]) -> bool:
    return (a[0] < b[2]) and (a[2] > b[0]) and (a[1] < b[3]) and (a[3] > b[1])


def verify_loco_splits(
    chips: list[dict[str, Any]],
    folds: dict[str, Any],
    min_intercity_km: float = 20.0,
) -> dict[str, Any]:
    """Assert all 8 zero-leakage invariants across LOCO folds."""
    # 1. Unique chip_ids
    chip_by_id: dict[str, dict[str, Any]] = {}
    for c in chips:
        cid = c["chip_id"]
        assert cid not in chip_by_id, f"Duplicate chip_id detected: {cid}"
        chip_by_id[cid] = c
    all_ids = set(chip_by_id.keys())

    # 2. Intra-city pixel box non-overlap
    by_city: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in chips:
        by_city[c["city"]].append(c)
    for city, city_chips in by_city.items():
        ordered = sorted(city_chips, key=lambda x: (x["row0"], x["col0"]))
        for i in range(len(ordered)):
            a = ordered[i]
            ax0, ay0 = int(a["col0"]), int(a["row0"])
            ax1, ay1 = ax0 + int(a["chip_size"]), ay0 + int(a["chip_size"])
            for j in range(i + 1, len(ordered)):
                b = ordered[j]
                by0 = int(b["row0"])
                if by0 >= ay1:
                    break
                bx0 = int(b["col0"])
                bx1, by1 = bx0 + int(b["chip_size"]), by0 + int(b["chip_size"])
                overlap = (ax0 < bx1) and (ax1 > bx0) and (ay0 < by1) and (ay1 > by0)
                assert not overlap, (
                    f"Intra-city pixel overlap leakage in {city}: "
                    f"{a['chip_id']} ({ax0},{ay0},{ax1},{ay1}) vs {b['chip_id']} ({bx0},{by0},{bx1},{by1})"
                )

    min_intercity_observed = float("inf")
    fold_counts: dict[str, dict[str, int]] = {}

    for fold_name, fold in folds.items():
        tr_list = fold["train_ids"]
        va_list = fold["val_ids"]
        te_list = fold["test_ids"]

        tr_set, va_set, te_set = set(tr_list), set(va_list), set(te_list)
        assert len(tr_set) == len(tr_list), f"{fold_name}: duplicate chip_id in train_ids"
        assert len(va_set) == len(va_list), f"{fold_name}: duplicate chip_id in val_ids"
        assert len(te_set) == len(te_list), f"{fold_name}: duplicate chip_id in test_ids"

        # 3. Partition completeness & pairwise disjointness
        assert tr_set.isdisjoint(va_set), f"{fold_name}: train_ids overlaps val_ids"
        assert tr_set.isdisjoint(te_set), f"{fold_name}: train_ids overlaps test_ids"
        assert va_set.isdisjoint(te_set), f"{fold_name}: val_ids overlaps test_ids"
        assert (tr_set | va_set | te_set) == all_ids, f"{fold_name}: split union does not equal all chips"

        # 4. Zero shared city between (train U val) and test
        trval_cities = {chip_by_id[i]["city"] for i in (tr_set | va_set)}
        te_cities = {chip_by_id[i]["city"] for i in te_set}
        shared_cities = trval_cities & te_cities
        assert not shared_cities, f"{fold_name}: city crossover leakage between train/val and test: {shared_cities}"

        # 5. Zero shared spatial_hash across train, val, test
        tr_hashes = {chip_by_id[i]["spatial_hash"] for i in tr_set}
        va_hashes = {chip_by_id[i]["spatial_hash"] for i in va_set}
        te_hashes = {chip_by_id[i]["spatial_hash"] for i in te_set}
        assert tr_hashes.isdisjoint(va_hashes), f"{fold_name}: shared spatial_hash between train and val"
        assert tr_hashes.isdisjoint(te_hashes), f"{fold_name}: shared spatial_hash between train and test"
        assert va_hashes.isdisjoint(te_hashes), f"{fold_name}: shared spatial_hash between val and test"

        # 6. Zero shared (city, spatial_block) between train and val
        tr_blks = {(chip_by_id[i]["city"], tuple(chip_by_id[i]["spatial_block"])) for i in tr_set}
        va_blks = {(chip_by_id[i]["city"], tuple(chip_by_id[i]["spatial_block"])) for i in va_set}
        shared_blks = tr_blks & va_blks
        assert not shared_blks, f"{fold_name}: shared (city, spatial_block) between train and val: {shared_blks}"

        # 7. Zero WGS84 bbox overlap and minimum Haversine distance >= min_intercity_km
        trval_chips = [chip_by_id[i] for i in (tr_set | va_set)]
        te_chips = [chip_by_id[i] for i in te_set]
        for tc in te_chips:
            tb = tc["wgs84_bounds"]
            for rc in trval_chips:
                if _boxes_overlap_strict(tb, rc["wgs84_bounds"]):
                    raise AssertionError(
                        f"{fold_name}: WGS84 bbox intersection between test {tc['chip_id']} and {rc['chip_id']}"
                    )

        if te_chips and trval_chips:
            te_coords = np.deg2rad(np.array([[c["centroid_wgs84"][0], c["centroid_wgs84"][1]] for c in te_chips]))
            rv_coords = np.deg2rad(
                np.array([[c["centroid_wgs84"][0], c["centroid_wgs84"][1]] for c in trval_chips])
            )
            dlon = te_coords[:, 0:1] - rv_coords[None, :, 0]
            dlat = te_coords[:, 1:2] - rv_coords[None, :, 1]
            a_mat = (
                np.sin(dlat * 0.5) ** 2
                + np.cos(te_coords[:, 1:2]) * np.cos(rv_coords[None, :, 1]) * (np.sin(dlon * 0.5) ** 2)
            )
            dist_km = 2.0 * 6371.0 * np.arcsin(np.minimum(1.0, np.sqrt(a_mat)))
            fold_min_km = float(np.min(dist_km))
            min_intercity_observed = min(min_intercity_observed, fold_min_km)
            assert fold_min_km >= float(min_intercity_km), (
                f"{fold_name}: inter-city Haversine distance {fold_min_km:.2f} km < {min_intercity_km} km"
            )

        # 8. Strictly nested label_subsets and 100% == set(train_ids)
        subsets = fold["label_subsets"]
        assert "100%" in subsets, f"{fold_name}: missing '100%' in label_subsets"
        ordered_keys = sorted(subsets.keys(), key=lambda k: float(k.rstrip("%")))
        prev_sub: set[str] = set()
        for k in ordered_keys:
            cur_sub = set(subsets[k])
            assert cur_sub <= tr_set, f"{fold_name}: label_subset '{k}' contains non-train chip_ids"
            assert prev_sub <= cur_sub, f"{fold_name}: label_subset '{k}' breaks nesting invariant"
            prev_sub = cur_sub
        assert set(subsets["100%"]) == tr_set, f"{fold_name}: label_subset '100%' != set(train_ids)"

        fold_counts[fold_name] = {
            "train": len(tr_set),
            "val": len(va_set),
            "test": len(te_set),
        }

    return {
        "leakage_verified": True,
        "min_intercity_km_observed": None if min_intercity_observed == float("inf") else round(min_intercity_observed, 3),
        "num_folds": len(folds),
        "fold_counts": fold_counts,
    }


def load_chip_npz(
    npz_path: Path,
    optical_mask: np.ndarray | None = None,
    optical_scale_dn: float = 512.0,
) -> dict[str, Any]:
    """Load a compressed v2.1 chip .npz and assemble its (9, H, W) float32 multimodal tensor."""
    with np.load(Path(npz_path)) as data:
        opt_dn = data["opt_dn"].astype(np.float32)
        sar_db = data["sar_db"].astype(np.float32)
        dem_m = data["dem_m"].astype(np.float32)
        slope_deg = data["slope_deg"].astype(np.float32)
        valid_mask = data["valid_mask"].astype(bool)
        water_mask = data["water_mask"].astype(np.uint8)
        lulc_mask = data["lulc_mask"].astype(np.uint8) if "lulc_mask" in data.files else None

    tensor = build_multimodal_tensor(
        g=opt_dn[0],
        r=opt_dn[1],
        nir=opt_dn[2],
        swir=opt_dn[3],
        hh_db=sar_db[0],
        hv_db=sar_db[1],
        elev_m=dem_m,
        slope_deg=slope_deg,
        optical_mask=optical_mask,
        valid_mask=valid_mask,
        optical_scale_dn=optical_scale_dn,
    )
    return {
        "tensor": tensor,
        "valid_mask": valid_mask,
        "water_mask": water_mask,
        "lulc_mask": lulc_mask,
        "wavelengths_um": list(LISS3_WAVELENGTHS_UM),
        "sar_wavelength_token": float(EOS04_DOFA_WAVELENGTH_TOKEN),
        "channel_names": list(V21_CHANNEL_NAMES),
    }


def load_liss4_chip_npz(
    npz_path: Path,
    optical_mask: np.ndarray | None = None,
    optical_scale_dn: float = 512.0,
) -> dict[str, Any]:
    """Load a compressed LISS-4 eval chip .npz and assemble its (8, H, W) float32 tensor."""
    with np.load(Path(npz_path)) as data:
        opt_dn = data["opt_dn"].astype(np.float32)
        sar_db = data["sar_db"].astype(np.float32)
        dem_m = data["dem_m"].astype(np.float32)
        slope_deg = data["slope_deg"].astype(np.float32)
        valid_mask = data["valid_mask"].astype(bool)
        lulc_mask = data["lulc_mask"].astype(np.uint8) if "lulc_mask" in data.files else None

    tensor = build_liss4_multimodal_tensor(
        g=opt_dn[0],
        r=opt_dn[1],
        nir=opt_dn[2],
        hh_db=sar_db[0],
        hv_db=sar_db[1],
        elev_m=dem_m,
        slope_deg=slope_deg,
        optical_mask=optical_mask,
        valid_mask=valid_mask,
        optical_scale_dn=optical_scale_dn,
    )
    return {
        "tensor": tensor,
        "valid_mask": valid_mask,
        "lulc_mask": lulc_mask,
        "wavelengths_um": list(LISS4_WAVELENGTHS_UM),
        "sar_wavelength_token": float(EOS04_DOFA_WAVELENGTH_TOKEN),
        "channel_names": list(LISS4_CHANNEL_NAMES),
    }
