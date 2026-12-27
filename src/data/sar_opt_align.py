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
from scipy.ndimage import distance_transform_edt

CHANNEL_NAMES: tuple[str, ...] = ("G", "R", "NIR", "SWIR", "HH_dB", "HV_dB", "m_opt")
LISS3_WAVELENGTHS_UM: tuple[float, ...] = (0.555, 0.650, 0.815, 1.625)
LISS4_WAVELENGTHS_UM: tuple[float, ...] = (0.555, 0.650, 0.815)
EOS04_FREQ_GHZ: float = 5.405
EOS04_DOFA_WAVELENGTH_TOKEN: float = 3.75
V21_CHANNEL_NAMES: tuple[str, ...] = (
    "G",
    "R",
    "NIR",
    "SWIR",
    "HH_dB",
    "HV_dB",
    "m_opt",
    "dem_elev",
    "dem_slope",
)
LISS4_CHANNEL_NAMES: tuple[str, ...] = (
    "G",
    "R",
    "NIR",
    "HH_dB",
    "HV_dB",
    "m_opt",
    "dem_elev",
    "dem_slope",
)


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


def _load_optical_band_dict(
    scene_root: Path,
    band_map: dict[str, str],
    window: rasterio.windows.Window | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Load optical bands specified by ``band_map`` and compute joint positive validity."""
    bands: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {}
    valid: np.ndarray | None = None
    for idx, (key, fname) in enumerate(band_map.items()):
        path = find_band_file(scene_root, fname)
        with rasterio.open(path) as ds:
            arr = ds.read(1, window=window).astype(np.float32)
            bands[key] = arr
            band_valid = np.isfinite(arr) & (arr > 0.0)
            valid = band_valid if valid is None else (valid & band_valid)
            if idx == 0:
                meta = {
                    "crs": str(ds.crs),
                    "transform": ds.window_transform(window) if window is not None else ds.transform,
                    "res": ds.res,
                    "shape": arr.shape,
                    "path": str(path),
                }
    assert valid is not None
    return bands, valid, meta


def load_liss3_chip(
    scene_root: Path,
    window: rasterio.windows.Window | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Load LISS-3 (BAND2=G, BAND3=R, BAND4=NIR, BAND5=SWIR) and validity mask."""
    band_map = {"G": "BAND2.tif", "R": "BAND3.tif", "NIR": "BAND4.tif", "SWIR": "BAND5.tif"}
    return _load_optical_band_dict(scene_root, band_map, window=window)


def load_liss4_chip(
    scene_root: Path,
    window: rasterio.windows.Window | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Load LISS-4 (BAND2=G, BAND3=R, BAND4=NIR; no SWIR) and validity mask."""
    band_map = {"G": "BAND2.tif", "R": "BAND3.tif", "NIR": "BAND4.tif"}
    return _load_optical_band_dict(scene_root, band_map, window=window)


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


def find_cartodem_file(cartodem_root: Path) -> Path:
    """Locate the primary CartoDEM GeoTIFF under ``cartodem_root``."""
    root = Path(cartodem_root)
    if not root.exists():
        raise FileNotFoundError(f"CartoDEM root does not exist: {cartodem_root}")
    tifs = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".tif", ".tiff"})
    if not tifs:
        raise FileNotFoundError(f"Could not find any CartoDEM GeoTIFF under {cartodem_root}")
    dem_hits = [p for p in tifs if "dem" in p.name.lower()]
    candidates = dem_hits if dem_hits else tifs
    return max(candidates, key=lambda p: (p.stat().st_size, p.name))


def compute_dem_slope_deg(dem_m: np.ndarray, pixel_size_m: float = 24.0) -> np.ndarray:
    """Compute NaN-safe finite-difference terrain slope in degrees (float32)."""
    dem = np.asarray(dem_m, dtype=np.float32)
    finite = np.isfinite(dem)
    if not np.any(finite):
        return np.full(dem.shape, np.nan, dtype=np.float32)
    if dem.ndim != 2 or dem.shape[0] < 2 or dem.shape[1] < 2:
        return np.where(finite, 0.0, np.nan).astype(np.float32)

    if np.all(finite):
        filled = dem
    else:
        _, indices = distance_transform_edt(~finite, return_distances=True, return_indices=True)
        filled = dem[tuple(indices)].copy()
        # Refine non-finite pixels adjacent to finite cells with their 3x3 local finite median.
        padded = np.pad(dem, 1, mode="constant", constant_values=np.nan)
        h, w = dem.shape
        nbrs = np.stack(
            [padded[dr : dr + h, dc : dc + w] for dr in range(3) for dc in range(3)],
            axis=0,
        )
        has_nbr = (~finite) & np.any(np.isfinite(nbrs), axis=0)
        if np.any(has_nbr):
            filled[has_nbr] = np.nanmedian(nbrs[:, has_nbr], axis=0).astype(np.float32)

    gy, gx = np.gradient(filled.astype(np.float64), float(pixel_size_m))
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    slope_deg[~finite] = np.nan
    return slope_deg


def load_cartodem_to_grid(
    cartodem_root: Path,
    dst_crs: Any,
    dst_transform: Any,
    dst_shape: tuple[int, int],
    pixel_size_m: float = 24.0,
    min_valid_elev_m: float = -50.0,
    max_valid_elev_m: float = 4000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproject CartoDEM onto target UTM grid, mask voids, and compute slope."""
    dem_path = find_cartodem_file(cartodem_root)
    elev_m = reproject_to_grid(
        dem_path,
        dst_crs=dst_crs,
        dst_transform=dst_transform,
        dst_shape=dst_shape,
        resampling=Resampling.bilinear,
    )
    dem_valid = (
        np.isfinite(elev_m)
        & (elev_m > -1000.0)
        & (elev_m >= float(min_valid_elev_m))
        & (elev_m <= float(max_valid_elev_m))
    )
    elev_clean = np.where(dem_valid, elev_m, np.nan).astype(np.float32)
    slope_deg = compute_dem_slope_deg(elev_clean, pixel_size_m=pixel_size_m)
    return elev_clean, slope_deg, dem_valid


def normalize_optical_fixed(
    band: np.ndarray,
    valid_mask: np.ndarray,
    scale_dn: float = 512.0,
) -> np.ndarray:
    """Leak-free fixed physical scaling ``clip(band / scale_dn, 0, 1)``."""
    arr = np.asarray(band, dtype=np.float32)
    v = np.asarray(valid_mask, dtype=bool) & np.isfinite(arr)
    denom = max(float(scale_dn), 1e-6)
    scaled = np.clip(arr / denom, 0.0, 1.0)
    return np.where(v, scaled, 0.0).astype(np.float32)


def normalize_dem_features(
    elev_m: np.ndarray,
    slope_deg: np.ndarray,
    valid_mask: np.ndarray,
    elev_range: tuple[float, float] = (0.0, 1500.0),
    slope_max_deg: float = 45.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale DEM elevation and slope into [0, 1] on ``valid_mask & isfinite``."""
    v = np.asarray(valid_mask, dtype=bool)
    elev_arr = np.asarray(elev_m, dtype=np.float32)
    slope_arr = np.asarray(slope_deg, dtype=np.float32)

    e_lo, e_hi = float(elev_range[0]), float(elev_range[1])
    e_span = max(e_hi - e_lo, 1e-6)
    elev_norm = np.where(
        v & np.isfinite(elev_arr),
        np.clip((elev_arr - e_lo) / e_span, 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    s_max = max(float(slope_max_deg), 1e-6)
    slope_norm = np.where(
        v & np.isfinite(slope_arr),
        np.clip(slope_arr / s_max, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    return elev_norm, slope_norm


def _stack_multimodal_bands(
    opt_bands: list[np.ndarray],
    hh_db: np.ndarray,
    hv_db: np.ndarray,
    elev_m: np.ndarray,
    slope_deg: np.ndarray,
    optical_mask: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    optical_scale_dn: float = 512.0,
) -> np.ndarray:
    """Assemble ``[opt_bands..., HH_dB, HV_dB, m_opt, dem_elev, dem_slope]`` float32 tensor."""
    h, w = opt_bands[0].shape
    v = np.ones((h, w), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    m_bool = v if optical_mask is None else ((np.asarray(optical_mask, dtype=np.float32) > 0.5) & v)
    m_opt = m_bool.astype(np.float32)

    opt_norm = [
        np.where(m_bool, normalize_optical_fixed(b, v, scale_dn=optical_scale_dn), 0.0)
        for b in opt_bands
    ]
    hhn = normalize_sar_db(hh_db, v)
    hvn = normalize_sar_db(hv_db, v)
    elev_n, slope_n = normalize_dem_features(elev_m, slope_deg, v)

    return np.stack([*opt_norm, hhn, hvn, m_opt, elev_n, slope_n], axis=0).astype(np.float32)


def build_multimodal_tensor(
    g: np.ndarray,
    r: np.ndarray,
    nir: np.ndarray,
    swir: np.ndarray,
    hh_db: np.ndarray,
    hv_db: np.ndarray,
    elev_m: np.ndarray,
    slope_deg: np.ndarray,
    optical_mask: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    optical_scale_dn: float = 512.0,
) -> np.ndarray:
    """Stack aligned bands into a (9, H, W) float32 tensor matching ``V21_CHANNEL_NAMES``.

    Optical channels [0..3] use leak-free fixed scaling and are zeroed wherever
    ``m_opt <= 0.5``. SAR [4..5] and DEM [7..8] stay active under optical clouds.
    """
    return _stack_multimodal_bands(
        [g, r, nir, swir],
        hh_db=hh_db,
        hv_db=hv_db,
        elev_m=elev_m,
        slope_deg=slope_deg,
        optical_mask=optical_mask,
        valid_mask=valid_mask,
        optical_scale_dn=optical_scale_dn,
    )


def build_liss4_multimodal_tensor(
    g: np.ndarray,
    r: np.ndarray,
    nir: np.ndarray,
    hh_db: np.ndarray,
    hv_db: np.ndarray,
    elev_m: np.ndarray,
    slope_deg: np.ndarray,
    optical_mask: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    optical_scale_dn: float = 512.0,
) -> np.ndarray:
    """Stack aligned LISS-4 + EOS-04 + DEM bands into an (8, H, W) float32 tensor."""
    return _stack_multimodal_bands(
        [g, r, nir],
        hh_db=hh_db,
        hv_db=hv_db,
        elev_m=elev_m,
        slope_deg=slope_deg,
        optical_mask=optical_mask,
        valid_mask=valid_mask,
        optical_scale_dn=optical_scale_dn,
    )
