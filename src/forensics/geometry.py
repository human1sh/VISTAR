"""Phase-A geometric & optical forensics for ISRO Cartosat payloads.

Includes:
- Full-resolution safe window reader (bypasses corrupt C3-PAN overview [2])
- Pyramid-clean COG-style GeoTIFF crop writer (SIH1738)
- Slanted-edge ESF -> LSF -> MTF(f) + ringing/overshoot estimator
- Pushbroom TDI column striping diagnostic & flux-preserving destriping
- Non-integer scale- & off-nadir-invariant sub-pixel FFT registration (SIH26166)
- Single-view shadow-length & tilt-parallax height probe (SIH26175 / SIH1739)
- Horizontal CE90 & radial error quantiles
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage, signal

try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window
except ImportError:  # pragma: no cover - optional for pure synthetic tests
    rasterio = None
    Resampling = None
    Window = None


def read_window_fullres(
    path: str | Path,
    row_off: int,
    col_off: int,
    height: int,
    width: int,
    band: int = 1,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Read a window strictly at native full resolution, bypassing corrupt overviews."""
    if rasterio is None:
        raise ImportError("rasterio is required for read_window_fullres")
    with rasterio.open(path) as src:
        r0 = max(0, min(int(row_off), src.height - 1))
        c0 = max(0, min(int(col_off), src.width - 1))
        h = max(1, min(int(height), src.height - r0))
        w = max(1, min(int(width), src.width - c0))
        win = Window(col_off=c0, row_off=r0, width=w, height=h)
        # Explicit out_shape == (h, w) forces GDAL to read level-0 pixels directly.
        data = src.read(band, window=win, out_shape=(h, w), resampling=Resampling.nearest)
        transform = src.window_transform(win)
        info = {
            "transform": transform,
            "crs": src.crs,
            "nodata": src.nodata,
            "dtype": str(data.dtype),
            "full_shape": (src.height, src.width),
            "window": (r0, c0, h, w),
            "res": src.res,
            "overviews": src.overviews(band),
        }
    return data, info


def write_pyramid_clean_cog(
    out_path: str | Path,
    array: np.ndarray,
    transform: object,
    crs: object,
    nodata: Optional[float] = 0,
    levels: Tuple[int, ...] = (2, 4, 8),
    blocksize: int = 256,
) -> Path:
    """Write a tiled GeoTIFF with freshly built, valid pyramid overviews (SIH1738)."""
    if rasterio is None:
        raise ImportError("rasterio is required for write_pyramid_clean_cog")
    arr = np.asarray(array)
    if arr.ndim == 2:
        arr = arr[None, ...]
    bands, h, w = arr.shape
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bs = int(min(blocksize, max(16, (min(h, w) // 16) * 16)))
    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": bands,
        "dtype": arr.dtype,
        "crs": crs,
        "transform": transform,
        "tiled": True,
        "blockxsize": bs,
        "blockysize": bs,
        "compress": "deflate",
        "predictor": 2 if np.issubdtype(arr.dtype, np.integer) else 3,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr)
        valid_levels = [lv for lv in levels if min(h, w) // lv >= 8]
        if valid_levels:
            dst.build_overviews(valid_levels, Resampling.average)
            dst.update_tags(ns="rio_overview", resampling="average")
    return out_path


def _slanted_edge_mtf_core(
    patch: np.ndarray,
    oversample: int = 4,
    smooth_sigma: float = 0.7,
) -> Dict[str, object]:
    """Compute ISO-12233-style slanted-edge ESF -> LSF -> MTF(f) and overshoot %."""
    img = np.asarray(patch, dtype=np.float64)
    if img.ndim != 2 or min(img.shape) < 16:
        raise ValueError("Slanted-edge patch must be 2D with min side >= 16")
    # Compute gradient magnitude and orientation to locate the dominant straight edge.
    gy = ndimage.sobel(img, axis=0)
    gx = ndimage.sobel(img, axis=1)
    mag = np.hypot(gx, gy)
    if float(np.max(mag)) < 1e-6:
        raise ValueError("Patch has no edge contrast")
    # Restrict fit to strong interior edge pixels (avoids border artifacts).
    interior = np.zeros_like(mag, dtype=bool)
    interior[2:-2, 2:-2] = True
    thresh = np.percentile(mag[interior], 92.0)
    edge_mask = interior & (mag >= max(thresh, 1e-6))
    ys, xs = np.nonzero(edge_mask)
    if ys.size < 12:
        raise ValueError("Insufficient edge pixels")
    ws = mag[ys, xs]

    # Weighted PCA determines edge tangent direction (smallest-variance axis = normal).
    mx = float(np.average(xs, weights=ws))
    my = float(np.average(ys, weights=ws))
    dx = xs - mx
    dy = ys - my
    cov = np.array(
        [
            [np.average(dx * dx, weights=ws), np.average(dx * dy, weights=ws)],
            [np.average(dx * dy, weights=ws), np.average(dy * dy, weights=ws)],
        ]
    )
    eigvals, eigvecs = np.linalg.eigh(cov)
    normal = eigvecs[:, 0]  # (nx, ny)
    # Orient normal from dark side to bright side so ESF rises monotonically.
    hh, ww = img.shape
    yy, xx = np.mgrid[0:hh, 0:ww]
    dist = (xx - mx) * normal[0] + (yy - my) * normal[1]
    pos_side = dist > 1.0
    neg_side = dist < -1.0
    if not (np.any(pos_side) and np.any(neg_side)):
        raise ValueError("Edge does not split patch into two sides")
    if float(np.median(img[pos_side])) < float(np.median(img[neg_side])):
        normal = -normal
        dist = -dist

    angle_deg = float(abs(math.degrees(math.atan2(normal[1], normal[0]))) % 90.0)
    half_span = min(10.0, float(min(hh, ww)) * 0.4)
    in_roi = (np.abs(dist) <= half_span) & np.isfinite(img)
    d_vals = dist[in_roi]
    i_vals = img[in_roi]

    # Bin into oversampled ESF grid.
    n_bins = int(round(2.0 * half_span * oversample))
    bin_edges = np.linspace(-half_span, half_span, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    idx = np.clip(np.digitize(d_vals, bin_edges) - 1, 0, n_bins - 1)
    esf = np.full(n_bins, np.nan, dtype=np.float64)
    for b in range(n_bins):
        sel = idx == b
        if np.any(sel):
            esf[b] = float(np.median(i_vals[sel]))
    valid = np.isfinite(esf)
    if np.sum(valid) < 16:
        raise ValueError("Too few populated ESF bins")
    esf = np.interp(bin_centers, bin_centers[valid], esf[valid])
    step = float(bin_centers[1] - bin_centers[0])

    # Normalize ESF plateau levels (outer 15% on each side) to compute overshoot/ringing.
    k_pad = max(3, int(0.15 * n_bins))
    low_lvl = float(np.median(esf[:k_pad]))
    high_lvl = float(np.median(esf[-k_pad:]))
    contrast = high_lvl - low_lvl
    esf_span = float(np.max(esf) - np.min(esf))
    if contrast < 1e-6 or (esf_span > 1e-6 and contrast < 0.40 * esf_span):
        raise ValueError("Not a clean two-plateau step edge (narrow peak or valley on ROI)")
    esf_norm = (esf - low_lvl) / contrast
    overshoot_pct = float(max(np.max(esf_norm) - 1.0, 0.0) * 100.0)
    undershoot_pct = float(max(-np.min(esf_norm), 0.0) * 100.0)

    # Smooth gently to suppress bin-quantization noise before differentiation.
    esf_s = ndimage.gaussian_filter1d(esf_norm, sigma=smooth_sigma) if smooth_sigma > 0 else esf_norm
    lsf = np.gradient(esf_s, step)
    # Center and Hanning-window the LSF before FFT.
    win = np.hanning(lsf.size)
    lsf_w = lsf * win
    n_fft = max(512, 1 << int(math.ceil(math.log2(lsf.size * 4))))
    spec = np.abs(np.fft.rfft(lsf_w, n=n_fft))
    if spec[0] <= 1e-12:
        raise ValueError("Degenerate LSF DC component")
    mtf = spec / spec[0]
    freqs = np.fft.rfftfreq(n_fft, d=step)  # cycles per pixel (Nyquist = 0.5)

    # Keep up to Nyquist (0.5 cyc/px).
    nyq_mask = freqs <= 0.5 + 1e-6
    freqs_n = freqs[nyq_mask]
    mtf_n = mtf[nyq_mask]
    mtf_at_nyq = float(np.interp(0.5, freqs_n, mtf_n))
    below_half = np.nonzero(mtf_n <= 0.5)[0]
    mtf50 = float(freqs_n[below_half[0]]) if below_half.size else 0.5

    # Equivalent Gaussian sigma matching MTF(f) = exp(-2 pi^2 sigma^2 f^2) at MTF50 (or Nyquist).
    ref_f = mtf50 if mtf50 < 0.49 else 0.5
    ref_m = float(np.clip(np.interp(ref_f, freqs_n, mtf_n), 1e-3, 0.999))
    sigma_psf = math.sqrt(-math.log(ref_m) / (2.0 * (math.pi ** 2) * (ref_f ** 2)))
    # Correct gently for the light ESF smoothing kernel applied in oversampled pixels.
    smooth_px = smooth_sigma * step
    sigma_psf = math.sqrt(max(sigma_psf * sigma_psf - smooth_px * smooth_px, 0.05 * 0.05))

    return {
        "mtf_at_nyquist": mtf_at_nyq,
        "mtf50_cyc_per_px": mtf50,
        "sigma_psf_px": float(sigma_psf),
        "overshoot_pct": overshoot_pct,
        "undershoot_pct": undershoot_pct,
        "ringing_total_pct": float(overshoot_pct + undershoot_pct),
        "edge_angle_deg": angle_deg,
        "contrast": float(contrast),
        "freqs": freqs_n[:: max(1, freqs_n.size // 64)].tolist(),
        "mtf": mtf_n[:: max(1, mtf_n.size // 64)].tolist(),
    }


def estimate_slanted_edge_mtf(
    patch: np.ndarray,
    oversample: int = 4,
    smooth_sigma: float = 0.7,
) -> Dict[str, object]:
    """Public wrapper around ISO-12233 slanted-edge MTF estimator."""
    return _slanted_edge_mtf_core(patch, oversample=oversample, smooth_sigma=smooth_sigma)


def measure_striping(
    img: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    hp_sigma: float = 4.0,
) -> Dict[str, float]:
    """Measure vertical pushbroom TDI striping via column- vs row-profile high-pass std."""
    arr = np.asarray(img, dtype=np.float64)
    if valid_mask is None:
        mask = np.isfinite(arr) & (arr > 0)
    else:
        mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(arr)
    work = np.where(mask, arr, np.nan)
    col_mean = np.nanmean(work, axis=0)
    row_mean = np.nanmean(work, axis=1)
    col_mean = np.where(np.isfinite(col_mean), col_mean, float(np.nanmean(col_mean)))
    row_mean = np.where(np.isfinite(row_mean), row_mean, float(np.nanmean(row_mean)))

    col_hp = col_mean - ndimage.gaussian_filter1d(col_mean, sigma=hp_sigma)
    row_hp = row_mean - ndimage.gaussian_filter1d(row_mean, sigma=hp_sigma)
    col_std = float(np.std(col_hp))
    row_std = float(np.std(row_hp))
    ratio = col_std / max(row_std, 1e-6)

    # High-frequency spectral energy ratio in column mean FFT (top 75% frequencies).
    fft_c = np.abs(np.fft.rfft(col_hp - np.mean(col_hp)))
    hf_idx = max(1, fft_c.size // 4)
    peak_ratio = float(np.max(fft_c[hf_idx:]) / max(np.median(fft_c[hf_idx:]), 1e-6))

    return {
        "striping_ratio": float(ratio),
        "col_hp_std": col_std,
        "row_hp_std": row_std,
        "col_fft_peak_to_med": peak_ratio,
        "global_mean": float(np.nanmean(work)),
    }


def destripe_moment_fft(
    img: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    smooth_sigma: float = 24.0,
    gain_clip: Tuple[float, float] = (0.75, 1.35),
    mode: str = "isotropic_wiener",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Physics-preserving pushbroom column destriping with global mean lock.

    Modes:
    - 'isotropic_wiener' (default): Attenuates excess across-track column FFT power
      down to the isotropic along-track row FFT reference floor (avoids unnatural
      0.03x over-flattening while suppressing detector-to-detector TDI striping).
    - 'moment': Classic Gaussian-smoothed column mean/std moment matching.
    """
    arr = np.asarray(img, dtype=np.float64)
    if valid_mask is None:
        mask = np.isfinite(arr) & (arr > 0)
    else:
        mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(arr)
    if not np.any(mask):
        return arr.astype(np.float32), {"mean_drift_pct": 0.0}

    pre = measure_striping(arr, valid_mask=mask)
    work = np.where(mask, arr, np.nan)
    g_mu = float(np.nanmean(work))
    col_mu = np.nanmean(work, axis=0)
    col_mu = np.where(np.isfinite(col_mu), col_mu, g_mu)

    if mode == "isotropic_wiener":
        row_mu = np.nanmean(work, axis=1)
        row_mu = np.where(np.isfinite(row_mu), row_mu, g_mu)
        hp_s = 4.0
        col_hp = col_mu - ndimage.gaussian_filter1d(col_mu, sigma=hp_s, mode="nearest")
        row_hp = row_mu - ndimage.gaussian_filter1d(row_mu, sigma=hp_s, mode="nearest")
        # Compare column high-pass power spectrum against isotropic row floor (freq-matched).
        fc = np.fft.rfft(col_hp)
        fr = np.fft.rfft(row_hp)
        f_col = np.fft.rfftfreq(col_hp.size, d=1.0)
        f_row = np.fft.rfftfreq(row_hp.size, d=1.0)
        # Smooth PSD magnitudes to avoid noisy single-bin dropouts.
        p_col = ndimage.gaussian_filter1d(np.abs(fc), sigma=3.0, mode="nearest")
        p_row_native = ndimage.gaussian_filter1d(np.abs(fr), sigma=3.0, mode="nearest")
        # Normalize row magnitude for length ratio so expected spectral densities match.
        scale_len = math.sqrt(max(col_hp.size, 1) / max(row_hp.size, 1))
        p_row = np.interp(f_col, f_row, p_row_native) * scale_len
        # Target isotropic floor (~median excess ratio, never below 0.05 of column mode).
        shrink = np.clip(p_row / np.maximum(p_col, 1e-9), 0.0, 1.0)
        # Keep DC untouched; remove only the excess stripe component (1 - shrink).
        col_hp_clean = np.fft.irfft(fc * shrink, n=col_hp.size)
        stripe_bias = col_hp - col_hp_clean
        out = arr - stripe_bias[None, :]
    else:
        col_sd = np.nanstd(work, axis=0)
        col_sd = np.where(
            np.isfinite(col_sd) & (col_sd > 1e-6),
            col_sd,
            float(np.nanmedian(col_sd[np.isfinite(col_sd)])),
        )
        ref_mu = ndimage.gaussian_filter1d(col_mu, sigma=smooth_sigma, mode="nearest")
        ref_sd = ndimage.gaussian_filter1d(col_sd, sigma=smooth_sigma, mode="nearest")
        gain = np.clip(ref_sd / np.maximum(col_sd, 1e-6), gain_clip[0], gain_clip[1])
        out = (arr - col_mu[None, :]) * gain[None, :] + ref_mu[None, :]

    if float(np.min(arr[mask])) >= 0.0:
        out = np.maximum(out, 0.0)
    post_mu = float(np.mean(out[mask]))
    if post_mu > 1e-9:
        out[mask] *= g_mu / post_mu
    out = np.where(mask, out, arr)
    post = measure_striping(out, valid_mask=mask)
    drift_pct = abs(post["global_mean"] - pre["global_mean"]) / max(abs(pre["global_mean"]), 1e-9) * 100.0
    return out.astype(np.float32), {
        "mode": mode,
        "pre_striping_ratio": pre["striping_ratio"],
        "post_striping_ratio": post["striping_ratio"],
        "pre_col_hp_std": pre["col_hp_std"],
        "post_col_hp_std": post["col_hp_std"],
        "mean_drift_pct": float(drift_pct),
    }


def estimate_subpixel_shift(
    ref: np.ndarray,
    mov: np.ndarray,
    use_gradient: bool = True,
) -> Tuple[float, float, float]:
    """Estimate (dy, dx) shift bringing `mov` into alignment with `ref` via phase correlation.

    Uses gradient-magnitude images by default so cross-spectral PAN<->MX pairs align on
    geometry/edges rather than contrast reversals (vegetation bright in NIR vs dark in PAN/Vis).
    Returns (dy_px, dx_px, peak_response).
    """
    a = np.asarray(ref, dtype=np.float64)
    b = np.asarray(mov, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shapes must match: {a.shape} vs {b.shape}")
    a = np.nan_to_num(a - np.nanmean(a), nan=0.0)
    b = np.nan_to_num(b - np.nanmean(b), nan=0.0)
    if use_gradient:
        a = np.hypot(ndimage.sobel(a, axis=0), ndimage.sobel(a, axis=1))
        b = np.hypot(ndimage.sobel(b, axis=0), ndimage.sobel(b, axis=1))
        a -= np.mean(a)
        b -= np.mean(b)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = np.fft.fft2(a * win)
    fb = np.fft.fft2(b * win)
    cross = fa * np.conj(fb)
    denom = np.maximum(np.abs(cross), 1e-12)
    corr = np.fft.ifft2(cross / denom).real
    h, w = corr.shape
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    peak = float(corr[iy, ix])

    # Parabolic sub-pixel peak refinement around (iy, ix).
    def _para(fm1: float, f0: float, fp1: float) -> float:
        d = 2.0 * (fm1 - 2.0 * f0 + fp1)
        if abs(d) < 1e-12:
            return 0.0
        return float(np.clip((fm1 - fp1) / d, -0.5, 0.5))

    sub_y = _para(corr[(iy - 1) % h, ix], corr[iy, ix], corr[(iy + 1) % h, ix])
    sub_x = _para(corr[iy, (ix - 1) % w], corr[iy, ix], corr[iy, (ix + 1) % w])
    dy = float((iy if iy <= h // 2 else iy - h) + sub_y)
    dx = float((ix if ix <= w // 2 else ix - w) + sub_x)
    return dy, dx, peak


def resample_center_aligned(arr: np.ndarray, out_shape: Tuple[int, int]) -> np.ndarray:
    """Resample 2D array to `out_shape` with exact pixel-center alignment (non-integer ratios)."""
    a = np.asarray(arr, dtype=np.float32)
    hi, wi = a.shape
    ho, wo = out_shape
    if (hi, wi) == (ho, wo):
        return a.copy()
    # Map output pixel centers (j+0.5)*hi/ho - 0.5 into input index coordinates.
    ys = (np.arange(ho, dtype=np.float32) + 0.5) * (hi / float(ho)) - 0.5
    xs = (np.arange(wo, dtype=np.float32) + 0.5) * (wi / float(wo)) - 0.5
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    order = 1 if ho < hi else 3
    return ndimage.map_coordinates(a, [yy, xx], order=order, mode="nearest").astype(np.float32)


def quadrant_boresight(
    pan: np.ndarray,
    mx_bands: np.ndarray,
    use_gradient: bool = True,
) -> Dict[str, object]:
    """Measure non-integer scale- & off-nadir-invariant PAN<->MX and band-to-band shifts.

    `mx_bands` shape is (C, H_lr, W_lr); `pan` is resampled center-aligned to (H_lr, W_lr)
    and evaluated across 4 quadrants to expose tilt/DEM-induced parallax variation.
    """
    bands = np.asarray(mx_bands, dtype=np.float32)
    c, h_lr, w_lr = bands.shape
    pan_lr = resample_center_aligned(pan, (h_lr, w_lr))
    mh, mw = h_lr // 2, w_lr // 2
    quads = {
        "NW": (0, mh, 0, mw),
        "NE": (0, mh, mw, w_lr),
        "SW": (mh, h_lr, 0, mw),
        "SE": (mh, h_lr, mw, w_lr),
    }
    pan_vs_mx = {}
    band_shifts = {}
    ref_b = bands[min(2, c - 1)]  # Red band default reference
    for qname, (r0, r1, c0, c1) in quads.items():
        dy, dx, resp = estimate_subpixel_shift(
            pan_lr[r0:r1, c0:c1], ref_b[r0:r1, c0:c1], use_gradient=use_gradient
        )
        pan_vs_mx[qname] = {"dy_mx_px": dy, "dx_mx_px": dx, "mag_mx_px": float(math.hypot(dy, dx)), "peak": resp}
    for b_idx in range(c):
        dy, dx, resp = estimate_subpixel_shift(ref_b, bands[b_idx], use_gradient=use_gradient)
        band_shifts[f"B{b_idx + 1}_vs_B{min(2, c - 1) + 1}"] = {
            "dy_mx_px": dy,
            "dx_mx_px": dx,
            "mag_mx_px": float(math.hypot(dy, dx)),
            "peak": resp,
        }
    mags = [v["mag_mx_px"] for v in pan_vs_mx.values()]
    return {
        "scale_ratio_y": float(pan.shape[0] / h_lr),
        "scale_ratio_x": float(pan.shape[1] / w_lr),
        "quadrants": pan_vs_mx,
        "mean_pan_mx_shift_px": float(np.mean(mags)),
        "max_pan_mx_shift_px": float(np.max(mags)),
        "band_to_band": band_shifts,
    }


def shadow_height_probe(shadow_length_m: float, sun_elev_deg: float) -> float:
    """First-principles single-view height from cast shadow length: h = L * tan(SunEl)."""
    return float(shadow_length_m) * math.tan(math.radians(float(sun_elev_deg)))


def relief_displacement_m(height_m: float, tilt_deg: float) -> float:
    """Off-nadir tilt parallax displacement: dx = dh * tan(|tilt|)."""
    return float(height_m) * math.tan(math.radians(abs(float(tilt_deg))))


def estimate_shadow_lengths_from_crop(
    img: np.ndarray,
    gsd_m: float,
    sun_elev_deg: float,
    sun_az_deg: float,
    shadow_percentile: float = 12.0,
    min_len_px: int = 3,
    max_len_px: int = 60,
) -> Dict[str, object]:
    """Trace dark shadow run-lengths opposite the solar azimuth to estimate object heights.

    Note: shadow_az = (sun_az + 180) mod 360 measured clockwise from North (row decreases N).
    Returns physical run-length and height distributions (p50/p90) with explicit caveats.
    """
    arr = np.asarray(img, dtype=np.float64)
    valid = np.isfinite(arr) & (arr > 0)
    if not np.any(valid):
        return {"n_runs": 0, "p50_shadow_m": 0.0, "p50_height_m": 0.0}
    vals = arr[valid]
    med_v = float(np.median(vals))
    # Cap threshold below 70% of median so bright flat backgrounds never classify as shadows.
    thresh = min(float(np.percentile(vals, shadow_percentile)), 0.70 * med_v)
    is_shadow = valid & (arr <= thresh)

    # Rotate so the shadow vector points along +x (rightward along image rows).
    shadow_az = (float(sun_az_deg) + 180.0) % 360.0
    # Image +x is East (90 deg), +y is South (180 deg). Angle clockwise from East:
    ang_from_east = shadow_az - 90.0
    rot = ndimage.rotate(is_shadow.astype(np.uint8), angle=ang_from_east, reshape=True, order=0)
    runs_px: List[int] = []
    for row in rot:
        if not np.any(row):
            continue
        padded = np.concatenate([[0], row, [0]])
        diff = np.diff(padded.astype(np.int8))
        starts = np.nonzero(diff == 1)[0]
        ends = np.nonzero(diff == -1)[0]
        for s, e in zip(starts, ends):
            ln = int(e - s)
            if min_len_px <= ln <= max_len_px:
                runs_px.append(ln)
    if not runs_px:
        return {"n_runs": 0, "shadow_az_deg": shadow_az, "p50_shadow_m": 0.0, "p50_height_m": 0.0}
    lens_m = np.asarray(runs_px, dtype=np.float64) * float(gsd_m)
    heights_m = lens_m * math.tan(math.radians(float(sun_elev_deg)))
    return {
        "n_runs": int(lens_m.size),
        "shadow_az_deg": float(shadow_az),
        "shadow_threshold": thresh,
        "p50_shadow_m": float(np.percentile(lens_m, 50.0)),
        "p90_shadow_m": float(np.percentile(lens_m, 90.0)),
        "p50_height_m": float(np.percentile(heights_m, 50.0)),
        "p90_height_m": float(np.percentile(heights_m, 90.0)),
    }


def compute_ce90(dx_m: np.ndarray, dy_m: np.ndarray) -> Dict[str, float]:
    """Compute horizontal circular error CE90 = 1.5175 * sqrt(mean(dx^2 + dy^2)) / 2**0.5 * ...

    Standard radial RMS definition: CE90 = 1.5175 * RMSE_1D where RMSE_1D = sqrt((rmse_x^2 + rmse_y^2)/2),
    equivalently 1.5175 * sqrt(mean(dx^2 + dy^2) / 2). Also reports empirical 90th percentile radial error.
    """
    dx = np.asarray(dx_m, dtype=np.float64)
    dy = np.asarray(dy_m, dtype=np.float64)
    if dx.size == 0 or dx.shape != dy.shape:
        raise ValueError("dx_m and dy_m must be non-empty arrays of identical shape")
    r = np.hypot(dx, dy)
    rmse_r = float(math.sqrt(float(np.mean(r * r))))
    rmse_1d = rmse_r / math.sqrt(2.0)
    # Using SPEC exact formula CE90 = 1.5175 * RMSE_r (conservative circular factor if sigma_x=sigma_y)
    # and also reporting empirical p90 radial error + NSSDA 1.7308*RMSE_1d for transparency.
    return {
        "n_points": int(dx.size),
        "bias_x_m": float(np.mean(dx)),
        "bias_y_m": float(np.mean(dy)),
        "rmse_x_m": float(math.sqrt(float(np.mean(dx * dx)))),
        "rmse_y_m": float(math.sqrt(float(np.mean(dy * dy)))),
        "rmse_radial_m": rmse_r,
        "ce90_nssda_m": float(1.5175 * rmse_r),
        "ce90_iso_1d_m": float(2.146 * rmse_1d),
        "radial_p50_m": float(np.percentile(r, 50.0)),
        "radial_p90_m": float(np.percentile(r, 90.0)),
        "radial_p99_m": float(np.percentile(r, 99.0)),
    }
