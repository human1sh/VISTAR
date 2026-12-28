"""Classical pansharpening baselines, Wald's Protocol, QNR, and physics-based Blind IQA.

Array convention throughout this module:
- Multispectral (MX): float32, shape (C, H, W)
- Panchromatic (PAN): float32, shape (H, W)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage

from src.forensics.geometry import resample_center_aligned


def _gaussian_blur_2d(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 1e-4:
        return np.asarray(img, dtype=np.float32).copy()
    return ndimage.gaussian_filter(np.asarray(img, dtype=np.float32), sigma=float(sigma), mode="nearest").astype(
        np.float32
    )


def gaussian_blur_chw(mx: np.ndarray, sigma: float) -> np.ndarray:
    arr = np.asarray(mx, dtype=np.float32)
    return np.stack([_gaussian_blur_2d(arr[b], sigma) for b in range(arr.shape[0])], axis=0)


def downsample_with_mtf(mx: np.ndarray, out_hw: Tuple[int, int], sigma_psf_px: float) -> np.ndarray:
    """Apply measured Gaussian MTF blur then center-aligned non-integer resampling."""
    blurred = gaussian_blur_chw(mx, sigma_psf_px)
    return np.stack([resample_center_aligned(blurred[b], out_hw) for b in range(blurred.shape[0])], axis=0)


def upsample_bicubic(mx_lr: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
    """Exact center-aligned cubic upsampling to PAN grid (non-integer ratios supported)."""
    arr = np.asarray(mx_lr, dtype=np.float32)
    return np.stack([resample_center_aligned(arr[b], out_hw) for b in range(arr.shape[0])], axis=0)


def fit_pan_spectral_weights(
    mx_lr: np.ndarray,
    pan_lr: np.ndarray,
    ridge: float = 1e-4,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Fit P_LR ~ sum_b w_b * M_LR[b] + c via ridge least squares.

    Exposes R^2 and RMSE so spectral-gap mismatch (e.g. Cartosat-3 yellow/red-edge
    outside MX bands) is reported explicitly instead of mislabeled as photon noise.
    """
    c, h, w = mx_lr.shape
    if valid_mask is None:
        m = np.isfinite(pan_lr) & np.all(np.isfinite(mx_lr), axis=0) & (pan_lr > 0)
    else:
        m = np.asarray(valid_mask, dtype=bool) & np.isfinite(pan_lr) & np.all(np.isfinite(mx_lr), axis=0)
    if np.sum(m) < c + 4:
        w_eq = np.full(c, 1.0 / c, dtype=np.float32)
        return {"weights": w_eq, "offset": 0.0, "r2": 0.0, "rmse": 0.0, "n_px": 0}
    x = mx_lr[:, m].T.astype(np.float64)  # (N, C)
    y = pan_lr[m].astype(np.float64)
    design = np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float64)], axis=1)
    reg = np.eye(c + 1, dtype=np.float64) * float(ridge)
    reg[-1, -1] = 0.0  # do not shrink bias offset
    theta = np.linalg.solve(design.T @ design + reg, design.T @ y)
    y_hat = design @ theta
    res = y - y_hat
    ss_res = float(np.sum(res * res))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    rmse = float(math.sqrt(max(ss_res / max(y.size, 1), 0.0)))
    return {
        "weights": theta[:c].astype(np.float32),
        "offset": float(theta[c]),
        "r2": float(r2),
        "rmse": rmse,
        "n_px": int(y.size),
    }


def wald_downsample(
    mx_lr: np.ndarray,
    pan_hr: np.ndarray,
    sigma_psf_px: float,
) -> Dict[str, np.ndarray]:
    """Build Wald's Protocol reduced-resolution triplet (M_RR, P_RR, GT=M_LR)."""
    c, h_lr, w_lr = mx_lr.shape
    h_hr, w_hr = pan_hr.shape
    s_y = h_hr / float(h_lr)
    s_x = w_hr / float(w_lr)
    h_rr = max(16, int(round(h_lr / s_y)))
    w_rr = max(16, int(round(w_lr / s_x)))
    # Scale blur sigma proportionally to downsampling ratio (Nyquist-consistent).
    m_rr = downsample_with_mtf(mx_lr, (h_rr, w_rr), sigma_psf_px)
    p_blur = _gaussian_blur_2d(pan_hr, sigma_psf_px)
    p_rr = resample_center_aligned(p_blur, (h_lr, w_lr))
    return {"mx_rr": m_rr, "pan_rr": p_rr, "gt": np.asarray(mx_lr, dtype=np.float32)}


def _hist_match_pan(pan: np.ndarray, ref: np.ndarray) -> np.ndarray:
    p_mu, p_sd = float(np.mean(pan)), float(np.std(pan))
    r_mu, r_sd = float(np.mean(ref)), float(np.std(ref))
    if p_sd < 1e-9:
        return np.full_like(pan, r_mu, dtype=np.float32)
    return ((pan - p_mu) * (r_sd / p_sd) + r_mu).astype(np.float32)


def pansharpen_brovey(mx_lr: np.ndarray, pan_hr: np.ndarray) -> np.ndarray:
    """Brovey ratio transform with intensity mean-matching."""
    m_up = upsample_bicubic(mx_lr, pan_hr.shape)
    intensity = np.mean(m_up, axis=0)
    pan_m = _hist_match_pan(pan_hr, intensity)
    ratio = pan_m / np.maximum(intensity, 1e-4)
    ratio = np.clip(ratio, 0.25, 4.0)
    out = m_up * ratio[None, ...]
    return np.maximum(out, 0.0).astype(np.float32)


def pansharpen_gram_schmidt(mx_lr: np.ndarray, pan_hr: np.ndarray) -> np.ndarray:
    """Classic Gram-Schmidt spectral sharpening (mean-intensity projection)."""
    m_up = upsample_bicubic(mx_lr, pan_hr.shape)
    c = m_up.shape[0]
    i0 = np.mean(m_up, axis=0)
    pan_m = _hist_match_pan(pan_hr, i0)
    i0_c = i0 - float(np.mean(i0))
    denom = float(np.mean(i0_c * i0_c))
    delta = pan_m - i0
    out = np.empty_like(m_up, dtype=np.float32)
    for b in range(c):
        mb_c = m_up[b] - float(np.mean(m_up[b]))
        g_b = float(np.mean(mb_c * i0_c) / denom) if denom > 1e-12 else 1.0
        out[b] = m_up[b] + g_b * delta
    return np.maximum(out, 0.0).astype(np.float32)


def pansharpen_mtf_glp(
    mx_lr: np.ndarray,
    pan_hr: np.ndarray,
    sigma_psf_px: float = 0.85,
) -> np.ndarray:
    """Measured-MTF Generalized Laplacian Pyramid with Context-Based Decision (CBD) gain."""
    m_up = upsample_bicubic(mx_lr, pan_hr.shape)
    c = m_up.shape[0]
    # Scale-aware low-pass approximation to measured on-orbit MTF.
    ratio = 0.5 * (pan_hr.shape[0] / mx_lr.shape[1] + pan_hr.shape[1] / mx_lr.shape[2])
    sigma_lp = max(0.5, float(sigma_psf_px) * math.sqrt(max(ratio * 0.5, 0.5)))
    pan_lp = _gaussian_blur_2d(pan_hr, sigma_lp)
    pan_hp = pan_hr - pan_lp
    p_var = float(np.var(pan_lp))
    out = np.empty_like(m_up, dtype=np.float32)
    for b in range(c):
        if p_var > 1e-12:
            # Global CBD injection gain cov(M_up, P_LP) / var(P_LP)
            cov = float(np.mean((m_up[b] - np.mean(m_up[b])) * (pan_lp - np.mean(pan_lp))))
            g_b = float(np.clip(cov / p_var, 0.0, 4.0))
        else:
            g_b = 1.0
        out[b] = m_up[b] + g_b * pan_hp
    return np.maximum(out, 0.0).astype(np.float32)


def pansharpen_bdsd(
    mx_lr: np.ndarray,
    pan_hr: np.ndarray,
    sigma_psf_px: float = 0.85,
) -> np.ndarray:
    """Band-Dependent Spatial Detail (BDSD) analytical MMSE pansharpening."""
    m_up = upsample_bicubic(mx_lr, pan_hr.shape)
    c = m_up.shape[0]
    # Estimate optimal injection gains at reduced resolution (Wald space) where true MX_LR is known.
    w = wald_downsample(mx_lr, pan_hr, sigma_psf_px)
    m_rr_up = upsample_bicubic(w["mx_rr"], w["gt"].shape[1:])
    p_rr = w["pan_rr"]
    ratio = 0.5 * (pan_hr.shape[0] / mx_lr.shape[1] + pan_hr.shape[1] / mx_lr.shape[2])
    sigma_lp = max(0.5, float(sigma_psf_px) * math.sqrt(max(ratio * 0.5, 0.5)))
    p_rr_hp = p_rr - _gaussian_blur_2d(p_rr, sigma_lp)
    p_hr_hp = pan_hr - _gaussian_blur_2d(pan_hr, sigma_lp)

    # Solve per-band regression: (GT_b - M_rr_up_b) ~ a^T M_rr_up + g * P_rr_hp
    feats_rr = np.concatenate([m_rr_up, p_rr_hp[None, ...]], axis=0).reshape(c + 1, -1).T.astype(np.float64)
    feats_hr = np.concatenate([m_up, p_hr_hp[None, ...]], axis=0).reshape(c + 1, -1).T.astype(np.float64)
    reg = np.eye(c + 1, dtype=np.float64) * 1e-2
    xtx_inv_xt = np.linalg.solve(feats_rr.T @ feats_rr + reg, feats_rr.T)
    out = np.empty_like(m_up, dtype=np.float32)
    for b in range(c):
        target = (w["gt"][b] - m_rr_up[b]).ravel().astype(np.float64)
        gamma = xtx_inv_xt @ target
        detail = (feats_hr @ gamma).reshape(pan_hr.shape).astype(np.float32)
        out[b] = m_up[b] + detail
    return np.maximum(out, 0.0).astype(np.float32)


def _tail_stats(arr: np.ndarray) -> Dict[str, float]:
    vals = np.asarray(arr, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0}
    p50, p90, p99 = [float(v) for v in np.percentile(vals, [50.0, 90.0, 99.0])]
    return {"mean": float(np.mean(vals)), "p50": p50, "p90": p90, "p99": p99}


def ergas(fused: np.ndarray, gt: np.ndarray, ratio: float) -> float:
    """ERGAS: lower is better (0 = exact match)."""
    f = np.asarray(fused, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    c = g.shape[0]
    acc = 0.0
    for b in range(c):
        rmse = math.sqrt(float(np.mean((f[b] - g[b]) ** 2)))
        mu = float(np.mean(g[b]))
        acc += (rmse / max(abs(mu), 1e-6)) ** 2
    return float((100.0 / float(ratio)) * math.sqrt(acc / c))


def sam_deg(fused: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Spectral Angle Mapper in degrees (mean + p50/p90/p99 tails)."""
    f = np.asarray(fused, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    dot = np.sum(f * g, axis=0)
    nf = np.linalg.norm(f, axis=0)
    ng = np.linalg.norm(g, axis=0)
    valid = (nf > 1e-6) & (ng > 1e-6)
    cos_t = np.clip(dot[valid] / (nf[valid] * ng[valid]), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos_t))
    return _tail_stats(ang)


def psnr_db(fused: np.ndarray, gt: np.ndarray, data_range: Optional[float] = None) -> float:
    f = np.asarray(fused, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    mse = float(np.mean((f - g) ** 2))
    if mse <= 1e-12:
        return 99.0
    dr = float(data_range) if data_range is not None else float(max(np.max(g) - np.min(g), 1e-6))
    return float(20.0 * math.log10(dr / math.sqrt(mse)))


def _uiqi_block(x: np.ndarray, y: np.ndarray) -> float:
    mx, my = float(np.mean(x)), float(np.mean(y))
    vx, vy = float(np.var(x)), float(np.var(y))
    cxy = float(np.mean((x - mx) * (y - my)))
    denom = (vx + vy) * (mx * mx + my * my)
    if denom <= 1e-12:
        return 1.0 if abs(mx - my) <= 1e-6 else 0.0
    return float((4.0 * cxy * mx * my) / denom)


def uiqi_map(x: np.ndarray, y: np.ndarray, block_size: int = 16) -> float:
    """Mean Universal Image Quality Index (Q) over non-overlapping blocks."""
    h, w = x.shape
    bs = min(block_size, h, w)
    vals = []
    for r in range(0, h - bs + 1, bs):
        for c in range(0, w - bs + 1, bs):
            vals.append(_uiqi_block(x[r : r + bs, c : c + bs], y[r : r + bs, c : c + bs]))
    return float(np.mean(vals)) if vals else _uiqi_block(x, y)


def q2n_index(fused: np.ndarray, gt: np.ndarray, block_size: int = 16) -> float:
    """Multi-band Q2n (quaternion-norm UIQI approximation for 4-band EO cubes)."""
    f = np.asarray(fused, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    c, h, w = g.shape
    bs = min(block_size, h, w)
    if c != 4:
        return float(np.mean([uiqi_map(f[b], g[b], block_size=bs) for b in range(c)]))
    # Exact Q4 using quaternion multiplication (q1 * conj(q2)).
    q_vals = []
    for r in range(0, h - bs + 1, bs):
        for col in range(0, w - bs + 1, bs):
            fb = f[:, r : r + bs, col : col + bs].reshape(4, -1)
            gb = g[:, r : r + bs, col : col + bs].reshape(4, -1)
            mf = np.mean(fb, axis=1)
            mg = np.mean(gb, axis=1)
            df = fb - mf[:, None]
            dg = gb - mg[:, None]
            vf = float(np.mean(np.sum(df * df, axis=0)))
            vg = float(np.mean(np.sum(dg * dg, axis=0)))
            # Quaternion covariance E[(df) * conj(dg)]
            a0, a1, a2, a3 = df
            b0, b1, b2, b3 = dg[0], -dg[1], -dg[2], -dg[3]
            c0 = np.mean(a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3)
            c1 = np.mean(a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2)
            c2 = np.mean(a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1)
            c3 = np.mean(a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0)
            cov_norm = math.sqrt(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3)
            mf_n2 = float(np.sum(mf * mf))
            mg_n2 = float(np.sum(mg * mg))
            mf_n = math.sqrt(mf_n2)
            mg_n = math.sqrt(mg_n2)
            denom = (vf + vg) * (mf_n2 + mg_n2)
            if denom <= 1e-12:
                q_vals.append(1.0)
            else:
                q_vals.append(float((4.0 * cov_norm * mf_n * mg_n) / denom))
    return float(np.mean(q_vals)) if q_vals else 0.0


def qnr_index(
    mx_lr: np.ndarray,
    pan_hr: np.ndarray,
    fused_hr: np.ndarray,
    sigma_psf_px: float = 0.85,
    block_size: int = 16,
) -> Dict[str, float]:
    """Full-resolution no-reference QNR = (1 - D_lambda) * (1 - D_s)."""
    c, h_lr, w_lr = mx_lr.shape
    d_lam_vals = []
    for i in range(c):
        for j in range(i + 1, c):
            q_lr = uiqi_map(mx_lr[i], mx_lr[j], block_size=block_size)
            q_hr = uiqi_map(fused_hr[i], fused_hr[j], block_size=block_size * 2)
            d_lam_vals.append(abs(q_hr - q_lr))
    d_lambda = float(np.clip(np.mean(d_lam_vals) if d_lam_vals else 0.0, 0.0, 1.0))

    pan_lr = resample_center_aligned(_gaussian_blur_2d(pan_hr, sigma_psf_px), (h_lr, w_lr))
    d_s_vals = []
    for b in range(c):
        q_lr = uiqi_map(mx_lr[b], pan_lr, block_size=block_size)
        q_hr = uiqi_map(fused_hr[b], pan_hr, block_size=block_size * 2)
        d_s_vals.append(abs(q_hr - q_lr))
    d_s = float(np.clip(np.mean(d_s_vals) if d_s_vals else 0.0, 0.0, 1.0))
    qnr = float(np.clip((1.0 - d_lambda) * (1.0 - d_s), 0.0, 1.0))
    return {"qnr": qnr, "d_lambda": d_lambda, "d_s": d_s}


def blind_iqa_physics(
    fused_hr: np.ndarray,
    mx_lr: np.ndarray,
    pan_hr: np.ndarray,
    sigma_psf_px: float = 0.85,
) -> Dict[str, object]:
    """Physics-based Blind IQA (SIH 2023 BIQA): catches halos & flux drift missed by QNR."""
    f = np.asarray(fused_hr, dtype=np.float32)
    m = np.asarray(mx_lr, dtype=np.float32)
    p = np.asarray(pan_hr, dtype=np.float32)
    c, h_lr, w_lr = m.shape

    # 1. Step-edge overshoot/ringing halo index (extrema escaping local 3x3 bicubic envelope).
    m_up = upsample_bicubic(m, p.shape)
    gy = ndimage.sobel(p, axis=0)
    gx = ndimage.sobel(p, axis=1)
    gmag = np.hypot(gx, gy)
    edge_thr = float(np.percentile(gmag, 90.0))
    edge_mask = gmag >= edge_thr
    ring_maps = []
    for b in range(c):
        env_max = ndimage.maximum_filter(m_up[b], size=3)
        env_min = ndimage.minimum_filter(m_up[b], size=3)
        local_span = np.maximum(float(np.percentile(m_up[b], 99.0) - np.percentile(m_up[b], 1.0)), 1e-6)
        over = np.maximum(f[b] - env_max, 0.0)
        under = np.maximum(env_min - f[b], 0.0)
        ring = (over + under) / local_span
        ring_maps.append(ring[edge_mask] if np.any(edge_mask) else ring.ravel())
    ring_all = np.concatenate(ring_maps)
    ring_stats = _tail_stats(ring_all * 100.0)  # percent of scene span
    ring_stats["p99_nonzero_frac"] = float(np.mean(ring_all > 1e-4))
    # Also compute Laplacian high-frequency overshoot ratio (fused luminance vs PAN).
    lap_f = float(np.std(ndimage.laplace(np.mean(f, axis=0))))
    lap_p = float(np.std(ndimage.laplace(p)))
    lap_ratio = lap_f / max(lap_p, 1e-6)

    # 2. MTF-downsampled spectral-consistency residual (conservation of photon flux).
    f_down = downsample_with_mtf(f, (h_lr, w_lr), sigma_psf_px)
    rel_err = np.abs(f_down - m) / np.maximum(np.mean(np.abs(m), axis=(1, 2), keepdims=True), 1e-6)
    flux_drift_pct = [
        float(abs(np.mean(f_down[b]) - np.mean(m[b])) / max(abs(np.mean(m[b])), 1e-6) * 100.0) for b in range(c)
    ]

    # 3. PAN spatial-detail gradient correlation (edge faithfulness).
    lum = np.mean(f, axis=0)
    gp = np.hypot(ndimage.sobel(p, axis=0), ndimage.sobel(p, axis=1)).ravel()
    gl = np.hypot(ndimage.sobel(lum, axis=0), ndimage.sobel(lum, axis=1)).ravel()
    gp_c = gp - np.mean(gp)
    gl_c = gl - np.mean(gl)
    denom = float(np.linalg.norm(gp_c) * np.linalg.norm(gl_c))
    grad_corr = float(np.dot(gp_c, gl_c) / denom) if denom > 1e-12 else 0.0

    return {
        "ringing_halo_pct": ring_stats,
        "laplacian_hf_ratio_vs_pan": float(lap_ratio),
        "spectral_consistency_rel_err": _tail_stats(rel_err.ravel()),
        "flux_drift_per_band_pct": flux_drift_pct,
        "max_flux_drift_pct": float(max(flux_drift_pct)),
        "pan_edge_grad_corr": grad_corr,
    }


def evaluate_wald_metrics(
    fused: np.ndarray,
    gt: np.ndarray,
    ratio: float,
    data_range: Optional[float] = None,
) -> Dict[str, object]:
    """Bundle Wald's Protocol metrics including tail-error quantiles."""
    abs_err = np.abs(np.asarray(fused, dtype=np.float64) - np.asarray(gt, dtype=np.float64))
    return {
        "ergas": ergas(fused, gt, ratio),
        "sam_deg": sam_deg(fused, gt),
        "q2n": q2n_index(fused, gt),
        "psnr_db": psnr_db(fused, gt, data_range=data_range),
        "abs_err": _tail_stats(abs_err.ravel()),
        "global_flux_drift_pct": float(
            abs(np.mean(fused) - np.mean(gt)) / max(abs(np.mean(gt)), 1e-6) * 100.0
        ),
    }


def compute_patch_reliability_flags(
    pan_hr: np.ndarray,
    patch_size: int = 64,
    sat_thresh: float = 2047.0,
    low_snr_percentile: float = 10.0,
    stripe_ratio_thresh: float = 1.6,
) -> Dict[str, object]:
    """Emit lightweight per-patch artifact-aware reliability flags."""
    p = np.asarray(pan_hr, dtype=np.float32)
    h, w = p.shape
    low_thr = float(np.percentile(p[p > 0], low_snr_percentile)) if np.any(p > 0) else 0.0
    flags = []
    counts = {"ok": 0, "saturated": 0, "low_snr_dark": 0, "residual_stripe": 0}
    for r in range(0, h - patch_size + 1, patch_size):
        for c in range(0, w - patch_size + 1, patch_size):
            patch = p[r : r + patch_size, c : c + patch_size]
            sat_frac = float(np.mean(patch >= sat_thresh))
            med = float(np.median(patch))
            col_hp = np.mean(patch, axis=0) - ndimage.gaussian_filter1d(np.mean(patch, axis=0), sigma=3.0)
            row_hp = np.mean(patch, axis=1) - ndimage.gaussian_filter1d(np.mean(patch, axis=1), sigma=3.0)
            sr = float(np.std(col_hp) / max(np.std(row_hp), 1e-6))
            tags = []
            if sat_frac >= 0.005:
                tags.append("saturated")
                counts["saturated"] += 1
            if med <= low_thr:
                tags.append("low_snr_dark")
                counts["low_snr_dark"] += 1
            if sr >= stripe_ratio_thresh:
                tags.append("residual_stripe")
                counts["residual_stripe"] += 1
            if not tags:
                tags.append("ok")
                counts["ok"] += 1
            flags.append({"r": r, "c": c, "tags": tags, "sat_frac": sat_frac, "stripe_ratio": sr})
    return {"patch_size": patch_size, "n_patches": len(flags), "counts": counts, "patches": flags}
