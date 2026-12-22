"""SAR + optical raster alignment and feature tensor assembly for VISTAR.

Aligns free ISRO ResourceSat-2A LISS-3 (G, R, NIR, SWIR @ ~24 m) with optional
EOS-04 MRS SAR (HH, HV in dB) and optical cloud mask onto a common UTM grid:
    X = [G, R, NIR, SWIR, HH_dB, HV_dB, m_opt]  -> shape (7, H, W)
Also supports optional LISS-4 (~5.8 m) fine-grid resampling helpers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

CHANNEL_NAMES: tuple[str, ...] = ("G", "R", "NIR", "SWIR", "HH_dB", "HV_dB", "m_opt")


def find_band_file(scene_root: Path, band_name: str) -> Path:
    """Locate a band GeoTIFF (e.g. ``BAND2.tif``) anywhere under ``scene_root``."""
    hits = sorted(scene_root.rglob(band_name))
    if not hits:
        raise FileNotFoundError(f"Could not find {band_name} under {scene_root}")
    return hits[0]


def normalize_optical_band(band: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Robustly scale a single optical band into [0, 1] using 2nd-98th percentiles."""
    arr = np.asarray(band, dtype=np.float32)
    vals = arr[valid_mask & np.isfinite(arr)]
    if vals.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    lo = float(np.percentile(vals, 2.0))
    hi = float(np.percentile(vals, 98.0))
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    scaled = (arr - lo) / (hi - lo)
    return np.where(valid_mask, np.clip(scaled, 0.0, 1.0), 0.0).astype(np.float32)


def normalize_sar_db(band_db: np.ndarray, valid_mask: np.ndarray, lo: float = -28.0, hi: float = 0.0) -> np.ndarray:
    """Clip and scale SAR backscatter (dB) into [0, 1] for fusion network input."""
    arr = np.asarray(band_db, dtype=np.float32)
    scaled = (arr - float(lo)) / max(float(hi - lo), 1e-6)
    return np.where(valid_mask & np.isfinite(arr), np.clip(scaled, 0.0, 1.0), 0.0).astype(np.float32)


def compute_spectral_indices(
    g: np.ndarray,
    r: np.ndarray,
    nir: np.ndarray,
    swir: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute NDWI, MNDWI, and NDVI from co-registered optical bands."""
    eps = 1e-6
    g_f = np.asarray(g, dtype=np.float32)
    r_f = np.asarray(r, dtype=np.float32)
    nir_f = np.asarray(nir, dtype=np.float32)
    swir_f = np.asarray(swir, dtype=np.float32)
    return {
        "ndwi": np.where(valid_mask, (g_f - nir_f) / np.maximum(g_f + nir_f, eps), np.nan),
        "mndwi": np.where(valid_mask, (g_f - swir_f) / np.maximum(g_f + swir_f, eps), np.nan),
        "ndvi": np.where(valid_mask, (nir_f - r_f) / np.maximum(nir_f + r_f, eps), np.nan),
    }


def load_liss3_chip(
    scene_root: Path,
    window: rasterio.windows.Window | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Load LISS-3 (BAND2=G, BAND3=R, BAND4=NIR, BAND5=SWIR) and validity mask."""
    band_map = {"G": "BAND2.tif", "R": "BAND3.tif", "NIR": "BAND4.tif", "SWIR": "BAND5.tif"}
    bands: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {}
    for key, fname in band_map.items():
        path = find_band_file(scene_root, fname)
        with rasterio.open(path) as ds:
            bands[key] = ds.read(1, window=window).astype(np.float32)
            if key == "G":
                meta = {
                    "crs": str(ds.crs),
                    "transform": ds.window_transform(window) if window is not None else ds.transform,
                    "res": ds.res,
                    "shape": bands[key].shape,
                    "path": str(path),
                }
    valid = (bands["G"] > 0) & (bands["R"] > 0) & (bands["NIR"] > 0) & (bands["SWIR"] > 0)
    return bands, valid, meta


def reproject_to_grid(
    src_path: Path,
    dst_crs: Any,
    dst_transform: Any,
    dst_shape: tuple[int, int],
    resampling: Resampling = Resampling.bilinear,
    src_band: int = 1,
) -> np.ndarray:
    """Reproject a single raster band onto a target UTM grid."""
    h, w = dst_shape
    dst = np.full((h, w), np.nan, dtype=np.float32)
    with rasterio.open(src_path) as src:
        reproject(
            source=rasterio.band(src, src_band),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=resampling,
            dst_nodata=np.nan,
        )
    return dst


def build_fusion_tensor(
    g: np.ndarray,
    r: np.ndarray,
    nir: np.ndarray,
    swir: np.ndarray,
    hh_db: np.ndarray,
    hv_db: np.ndarray,
    optical_mask: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Stack aligned bands into a (7, H, W) float32 tensor with cloud mask zeroing.

    Optical channels [G, R, NIR, SWIR] are explicitly zeroed wherever ``m_opt == 0``.
    """
    h, w = g.shape
    v = np.ones((h, w), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    m_opt = v.astype(np.float32) if optical_mask is None else (np.asarray(optical_mask, dtype=np.float32) * v)
    m_bool = m_opt > 0.5

    gn = np.where(m_bool, normalize_optical_band(g, v), 0.0)
    rn = np.where(m_bool, normalize_optical_band(r, v), 0.0)
    nn = np.where(m_bool, normalize_optical_band(nir, v), 0.0)
    sn = np.where(m_bool, normalize_optical_band(swir, v), 0.0)
    hhn = normalize_sar_db(hh_db, v)
    hvn = normalize_sar_db(hv_db, v)

    return np.stack([gn, rn, nn, sn, hhn, hvn, m_opt.astype(np.float32)], axis=0).astype(np.float32)


def simulate_cloud_dropout_mask(
    shape: tuple[int, int],
    dropout_frac: float,
    rng: np.random.Generator,
    block_size: int = 32,
) -> np.ndarray:
    """Generate a spatially contiguous optical availability mask (1=clear, 0=cloud).

    ``dropout_frac=0.0`` returns all ones; ``dropout_frac=1.0`` returns all zeros.
    """
    frac = float(np.clip(dropout_frac, 0.0, 1.0))
    if frac <= 0.0:
        return np.ones(shape, dtype=np.float32)
    if frac >= 1.0:
        return np.zeros(shape, dtype=np.float32)

    h, w = shape
    gh = max(1, int(np.ceil(h / block_size)))
    gw = max(1, int(np.ceil(w / block_size)))
    grid = rng.random((gh, gw)) >= frac
    mask = np.repeat(np.repeat(grid, block_size, axis=0), block_size, axis=1)
    return mask[:h, :w].astype(np.float32)


def parse_eos04_calibration_constant(scene_root: Path, default_db: float = 68.23) -> float:
    """Parse NRSC EOS-04 L2B calibration constant (dB) from ``product.xml``."""
    import re

    xml_hits = sorted(scene_root.rglob("product.xml"))
    if not xml_hits:
        return float(default_db)
    text = xml_hits[0].read_text(encoding="utf-8", errors="ignore")
    # Prefer the explicit BackscatterConversionEq constant (Gamma-0 / Beta-0).
    m = re.search(r"10\*log10\(DN\^2\)\s*-\s*([0-9]+(?:\.[0-9]+)?)", text)
    if m:
        return float(m.group(1))
    m2 = re.search(r'<CalibrationConstant_Gamma0[^>]*>([0-9]+(?:\.[0-9]+)?)</CalibrationConstant_Gamma0>', text)
    if m2:
        return float(m2.group(1))
    return float(default_db)


def load_eos04_db_to_grid(
    eos04_root: Path,
    dst_crs: Any,
    dst_transform: Any,
    dst_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproject real EOS-04 MRS L2B HH/HV GeoTIFFs onto a target UTM grid in dB.

    Applies NRSC's radiometric conversion ``dB = 20 * log10(DN) - K_dB``.
    Returns ``(hh_db, hv_db, sar_valid_mask)``.
    """
    hh_path = sorted(eos04_root.rglob("imagery_HH.tif"))[0]
    hv_path = sorted(eos04_root.rglob("imagery_HV.tif"))[0]
    k_db = parse_eos04_calibration_constant(eos04_root)

    hh_dn = reproject_to_grid(hh_path, dst_crs, dst_transform, dst_shape)
    hv_dn = reproject_to_grid(hv_path, dst_crs, dst_transform, dst_shape)
    sar_valid = np.isfinite(hh_dn) & np.isfinite(hv_dn) & (hh_dn > 0.0) & (hv_dn > 0.0)

    hh_db = np.where(sar_valid, 20.0 * np.log10(np.maximum(hh_dn, 1.0)) - k_db, np.nan).astype(np.float32)
    hv_db = np.where(sar_valid, 20.0 * np.log10(np.maximum(hv_dn, 1.0)) - k_db, np.nan).astype(np.float32)
    return hh_db, hv_db, sar_valid


def synthesize_proxy_sar_db(
    water_mask: np.ndarray,
    ndvi: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate physics-motivated dual-pol C-band SAR proxy backscatter (dB).

    Used ONLY when coincident real EOS-04 MRS / Sentinel-1 rasters are not yet
    downloaded on disk; outputs are always flagged with ``data_mode`` in reports.
    Open water acts as a specular reflector (~-19 dB HH, ~-25 dB HV); rough land
    and vegetation backscatter more strongly (~-9 dB HH, ~-15 dB HV) with speckle.
    """
    g = np.random.default_rng(42) if rng is None else rng
    w = np.asarray(water_mask, dtype=bool)
    veg = np.zeros_like(w, dtype=np.float32) if ndvi is None else np.clip(np.nan_to_num(ndvi, nan=0.0), 0.0, 1.0)

    hh_mean = np.where(w, -19.2, -9.0 + 1.8 * veg)
    hv_mean = np.where(w, -24.8, -15.2 + 2.6 * veg)
    # Realistic ~1.8–2.2 dB speckle noise.
    hh_db = hh_mean + g.normal(0.0, 2.0, size=w.shape)
    hv_db = hv_mean + g.normal(0.0, 2.1, size=w.shape)
    return hh_db.astype(np.float32), hv_db.astype(np.float32)
