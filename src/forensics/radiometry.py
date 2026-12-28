"""Radiometric calibration, Rayleigh DOS, dynamic-range & PTC/SNR estimators.

All conversions preserve physical units (DN -> W m^-2 sr^-1 um^-1 -> TOA reflectance)
and propagate heteroscedastic noise variance Var(I) = sigma_r^2 + g * I linearly
under affine radiometric scaling so downstream inverse-variance solvers stay exact.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


def parse_meta_txt(path: str | Path) -> Dict[str, str]:
    """Parse key=value ISRO Cartosat BAND_META.txt files."""
    meta: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or "=" not in line:
                continue
            key, val = line.split("=", 1)
            meta[key.strip()] = val.strip()
    return meta


def parse_acc_rep(path: str | Path) -> Dict[str, float]:
    """Parse ISRO ACC_REP.txt accuracy report (values stored in km)."""
    out: Dict[str, float] = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            try:
                km = float(val.strip())
            except ValueError:
                continue
            k = key.strip().lower()
            if "across" in k:
                out["across_track_m"] = km * 1000.0
            elif "along" in k:
                out["along_track_m"] = km * 1000.0
    return out


def earth_sun_distance_au(day_of_year: int) -> float:
    """Earth-Sun distance in AU using Spencer/NASA approximation."""
    return 1.0 - 0.01672 * math.cos(2.0 * math.pi * (day_of_year - 4) / 365.25636)


def dn_to_radiance(
    dn: np.ndarray,
    lmin: float,
    lmax: float,
    bit_depth: int = 11,
    nodata: Optional[float] = 0.0,
) -> Tuple[np.ndarray, float]:
    """Convert raw DN to spectral radiance (W m^-2 sr^-1 um^-1).

    Returns (radiance_float32, alpha_gain) where L = lmin + alpha_gain * DN.
    """
    dn_f = np.asarray(dn, dtype=np.float32)
    q_max = float((1 << bit_depth) - 1)
    gain = (float(lmax) - float(lmin)) / q_max
    rad = float(lmin) + gain * dn_f
    if nodata is not None:
        rad = np.where(dn_f == nodata, np.nan, rad).astype(np.float32)
    return rad, float(gain)


def radiance_to_toa(
    radiance: np.ndarray,
    esun: float,
    sun_elev_deg: float,
    earth_sun_dist_au: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Convert spectral radiance to TOA reflectance (unitless, [0..~1.5]).

    Returns (toa_float32, beta_scale) where rho_TOA = beta_scale * L.
    """
    sin_el = math.sin(math.radians(float(sun_elev_deg)))
    if sin_el <= 0.05:
        raise ValueError(f"Invalid/too-low sun elevation angle: {sun_elev_deg} deg")
    beta = (math.pi * (float(earth_sun_dist_au) ** 2)) / (float(esun) * sin_el)
    toa = np.asarray(radiance, dtype=np.float32) * np.float32(beta)
    return toa, float(beta)


def rayleigh_dos(
    arr: np.ndarray,
    percentile: float = 0.1,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Dark-Object Subtraction (DOS) baseline removing additive path haze floor.

    Clips corrected values below zero to 0.0 to avoid unphysical negative reflectance.
    """
    data = np.asarray(arr, dtype=np.float32)
    if valid_mask is None:
        mask = np.isfinite(data) & (data > 0.0)
    else:
        mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(data)
    if not np.any(mask):
        return data.copy(), 0.0
    floor = float(np.percentile(data[mask], percentile))
    out = np.where(np.isfinite(data), np.maximum(data - floor, 0.0), np.nan).astype(np.float32)
    return out, floor


def dynamic_range_and_saturation(
    dn: np.ndarray,
    bit_depth: int = 11,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute bit-depth dynamic range stats and exact saturation/zero rates."""
    arr = np.asarray(dn, dtype=np.float32)
    q_max = float((1 << bit_depth) - 1)
    total = float(arr.size) if arr.size else 1.0
    zero_frac = float(np.sum(arr == 0)) / total
    if valid_mask is None:
        mask = np.isfinite(arr) & (arr > 0)
    else:
        mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(arr)
    if not np.any(mask):
        return {
            "bit_depth": bit_depth,
            "q_max": q_max,
            "n_valid": 0,
            "zero_frac": zero_frac,
            "sat_frac": 0.0,
            "p01": 0.0,
            "p50": 0.0,
            "p99": 0.0,
            "max_dn": 0.0,
            "effective_bits": 0.0,
        }
    vals = arr[mask]
    p01, p50, p99 = [float(v) for v in np.percentile(vals, [1.0, 50.0, 99.0])]
    sat_frac = float(np.sum(vals >= q_max)) / float(vals.size)
    max_dn = float(np.max(vals))
    n_unique = float(np.unique(vals.astype(np.int32)).size)
    return {
        "bit_depth": bit_depth,
        "q_max": q_max,
        "n_valid": int(vals.size),
        "zero_frac": zero_frac,
        "sat_frac": sat_frac,
        "min_dn": float(np.min(vals)),
        "mean_dn": float(np.mean(vals)),
        "std_dn": float(np.std(vals)),
        "p01": p01,
        "p50": p50,
        "p99": p99,
        "max_dn": max_dn,
        "dynamic_range_ratio": float(p99 / max(p01, 1e-6)),
        "effective_bits": float(math.log2(max(n_unique, 1.0))),
    }


def _irls_linear_fit(x: np.ndarray, y: np.ndarray, n_iter: int = 5) -> Tuple[float, float, float]:
    """Robust Huber-style IRLS fit for y = a + b*x, returning (a, b, r2)."""
    w = np.ones_like(x, dtype=np.float64)
    a, b = 0.0, 0.0
    for _ in range(n_iter):
        sw = np.sum(w)
        if sw <= 1e-12:
            break
        mx = np.sum(w * x) / sw
        my = np.sum(w * y) / sw
        dx = x - mx
        denom = np.sum(w * dx * dx)
        if denom <= 1e-12:
            b = 0.0
            a = float(my)
            break
        b = float(np.sum(w * dx * (y - my)) / denom)
        a = float(my - b * mx)
        res = y - (a + b * x)
        mad = float(np.median(np.abs(res - np.median(res))))
        scale = max(1.4826 * mad, 1e-6)
        delta = 1.345 * scale
        abs_r = np.abs(res)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))

    # Clamp unphysical negative read-noise variance or negative gain only at caller if desired.
    y_hat = a + b * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return float(a), float(b), float(r2)


def estimate_ptc_noise(
    dn: np.ndarray,
    patch_size: int = 16,
    valid_mask: Optional[np.ndarray] = None,
    sat_dn: float = 2047.0,
    min_dn: float = 5.0,
    keep_quantile: float = 0.35,
    n_bins: int = 12,
    flatness_percentile: Optional[float] = None,
) -> Dict[str, object]:
    """Estimate Photon-Transfer Curve proxy Var(DN) = sigma_r^2 + g * mean(DN).

    Uses detrended (plane-subtracted) local variance on the most homogeneous patches
    across brightness bins so real scene texture does not inflate the shot/read noise fit.
    Optionally applies a global gradient-flatness gate (`flatness_percentile`) to reject
    urban/roof edges before binning.
    """
    arr = np.asarray(dn, dtype=np.float64)
    h, w = arr.shape
    if valid_mask is None:
        mask = np.isfinite(arr) & (arr >= min_dn) & (arr < sat_dn)
    else:
        mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(arr) & (arr >= min_dn) & (arr < sat_dn)

    # Coordinate basis for fast bilinear plane detrending inside each patch.
    yy, xx = np.mgrid[0:patch_size, 0:patch_size]
    yc = (yy - (patch_size - 1) / 2.0).ravel()
    xc = (xx - (patch_size - 1) / 2.0).ravel()
    design = np.stack([np.ones_like(xc), xc, yc], axis=1)
    pinv = np.linalg.pinv(design)  # (3, N)

    means = []
    vars_ = []
    grad_p95s = []
    for r in range(0, h - patch_size + 1, patch_size):
        for c in range(0, w - patch_size + 1, patch_size):
            m = mask[r : r + patch_size, c : c + patch_size]
            if not np.all(m):
                continue
            p2d = arr[r : r + patch_size, c : c + patch_size]
            p = p2d.ravel()
            # Filter out patches with high residual structure via plane-detrended variance.
            coeff = pinv @ p
            res = p - design @ coeff
            # Degrees of freedom correction (N - 3).
            v = float(np.sum(res * res) / max(p.size - 3, 1))
            mu = float(np.mean(p))
            if v > 0.0 and np.isfinite(mu):
                means.append(mu)
                vars_.append(v)
                if flatness_percentile is not None:
                    # Fast finite-difference edge energy gate (avoids full-image Sobel overhead).
                    gx = np.abs(np.diff(p2d, axis=1))
                    gy = np.abs(np.diff(p2d, axis=0))
                    grad_p95s.append(float(max(np.percentile(gx, 95), np.percentile(gy, 95))))

    if flatness_percentile is not None and len(grad_p95s) >= 24:
        g_arr = np.asarray(grad_p95s, dtype=np.float64)
        g_thr = float(np.percentile(g_arr, flatness_percentile))
        keep_f = g_arr <= g_thr
        means = [m for m, k in zip(means, keep_f) if k]
        vars_ = [v for v, k in zip(vars_, keep_f) if k]

    if len(means) < 12:
        return {
            "sigma_r2_dn2": 0.0,
            "read_noise_dn": 0.0,
            "gain_dn_per_e_proxy": 0.0,
            "r2": 0.0,
            "n_patches_total": int(len(means)),
            "n_patches_used": 0,
            "bins": [],
        }

    means_arr = np.asarray(means, dtype=np.float64)
    vars_arr = np.asarray(vars_, dtype=np.float64)

    # Keep the lower-variance homogeneous quantile within brightness bins.
    edges = np.quantile(means_arr, np.linspace(0.0, 1.0, min(n_bins, max(4, len(means_arr) // 10)) + 1))
    edges = np.unique(edges)
    sel_mu = []
    sel_var = []
    bins_out = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        idx = (means_arr >= lo) & (means_arr <= hi if i == len(edges) - 2 else means_arr < hi)
        if np.sum(idx) < 3:
            continue
        bm = means_arr[idx]
        bv = vars_arr[idx]
        thresh = np.quantile(bv, keep_quantile)
        keep = bv <= thresh
        if np.sum(keep) == 0:
            keep = np.ones_like(bv, dtype=bool)
        mu_med = float(np.median(bm[keep]))
        var_med = float(np.median(bv[keep]))
        sel_mu.append(mu_med)
        sel_var.append(var_med)
        snr = mu_med / math.sqrt(max(var_med, 1e-12))
        bins_out.append({"mean_dn": mu_med, "var_dn2": var_med, "snr": float(snr), "n": int(np.sum(keep))})

    if len(sel_mu) < 3:
        mu_med = float(np.median(means_arr))
        var_med = float(np.median(vars_arr))
        return {
            "sigma_r2_dn2": var_med,
            "read_noise_dn": float(math.sqrt(max(var_med, 0.0))),
            "gain_dn_per_e_proxy": 0.0,
            "r2": 0.0,
            "n_patches_total": int(len(means)),
            "n_patches_used": int(len(sel_mu)),
            "bins": bins_out,
        }

    x = np.asarray(sel_mu, dtype=np.float64)
    y = np.asarray(sel_var, dtype=np.float64)
    a, b, r2 = _irls_linear_fit(x, y)
    sigma_r2 = max(a, 0.0)
    gain = max(b, 0.0)
    return {
        "sigma_r2_dn2": float(sigma_r2),
        "raw_intercept_dn2": float(a),
        "read_noise_dn": float(math.sqrt(sigma_r2)),
        "gain_dn_per_e_proxy": float(gain),
        "raw_slope": float(b),
        "r2": float(r2),
        "n_patches_total": int(len(means)),
        "n_patches_used": int(len(sel_mu)),
        "bins": bins_out,
    }


def scale_ptc_variance(
    sigma_r2_dn2: float,
    gain_dn_per_e: float,
    scale_alpha: float,
    offset: float = 0.0,
) -> Tuple[float, float]:
    """Transform Var(DN) = sigma_r^2 + g*DN to affine-scaled units I = offset + alpha * DN.

    Var(I) = alpha^2 * (sigma_r^2 + g * (I - offset) / alpha)
           = (alpha^2 * sigma_r^2 - alpha * g * offset) + (alpha * g) * I.
    Returns (sigma_r2_I, gain_I) clamped non-negative for numerical safety.
    """
    a = float(scale_alpha)
    sr2 = max((a * a) * float(sigma_r2_dn2) - a * float(gain_dn_per_e) * float(offset), 0.0)
    g_i = max(a * float(gain_dn_per_e), 0.0)
    return float(sr2), float(g_i)
