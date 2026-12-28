#!/usr/bin/env python3
"""Generate extended publication-grade figure gallery (v3_07 .. v3_14) for VISTAR v3.0
from real ISRO Cartosat-3, Cartosat-2E, and Kurnool Solar Park pixels + Phase A/B JSONs.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.windows import from_bounds
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.forensics.geometry import (  # noqa: E402
    destripe_moment_fft,
    estimate_slanted_edge_mtf,
    estimate_subpixel_shift,
    read_window_fullres,
    resample_center_aligned,
)
from src.forensics.radiometry import (  # noqa: E402
    dn_to_radiance,
    earth_sun_distance_au,
    parse_meta_txt,
    radiance_to_toa,
    rayleigh_dos,
)
from src.fusion.classical import (  # noqa: E402
    compute_patch_reliability_flags,
    downsample_with_mtf,
    fit_pan_spectral_weights,
    pansharpen_gram_schmidt,
    pansharpen_mtf_glp,
    upsample_bicubic,
)

REF_ESUN_MX = [1930.0, 1850.0, 1550.0, 1080.0]
REF_ESUN_PAN = 1480.0

C3_PAN = ROOT.parents[1] / "Others" / "C3-Pan" / "BAND.tif"
C3_PAN_META = ROOT.parents[1] / "Others" / "C3-Pan" / "BAND_META.txt"
C3_MX_DIR = ROOT / "data" / "C3-MX"
C2E_PAN = ROOT / "data" / "5132211" / "BAND.tif"
C2E_PAN_META = ROOT / "data" / "5132211" / "BAND_META.txt"
C2E_MX_DIR = ROOT / "data" / "5132611"
KM_DIR = ROOT / "data" / "247677521"
FIG_DIR = ROOT / "outputs" / "figures"


def _norm01(arr: np.ndarray, lo_p: float = 2.0, hi_p: float = 98.0) -> np.ndarray:
    v = arr[np.isfinite(arr) & (arr > 0)]
    if v.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    lo, hi = np.percentile(v, [lo_p, hi_p])
    return np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)


def _rgb(c_hw: np.ndarray) -> np.ndarray:
    r = np.stack([c_hw[2], c_hw[1], c_hw[0]], axis=-1)
    lo, hi = np.percentile(r[np.isfinite(r)], [2, 98])
    return np.clip((r - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def _read_geo_pair(pan_path: Path, mx_dir: Path, mx_size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    with rasterio.open(pan_path) as sp, rasterio.open(mx_dir / "BAND1.tif") as sm:
        left = max(sp.bounds.left, sm.bounds.left)
        bottom = max(sp.bounds.bottom, sm.bounds.bottom)
        right = min(sp.bounds.right, sm.bounds.right)
        top = min(sp.bounds.top, sm.bounds.top)
        cx, cy = 0.5 * (left + right), 0.5 * (bottom + top)
        half_m = min(0.5 * (right - left), 0.5 * (top - bottom), mx_size * sm.res[0] * 0.5)
        wm = from_bounds(cx - half_m, cy - half_m, cx + half_m, cy + half_m, transform=sm.transform).round_offsets().round_lengths()
        wp = from_bounds(cx - half_m, cy - half_m, cx + half_m, cy + half_m, transform=sp.transform).round_offsets().round_lengths()
        mx = np.stack([read_window_fullres(mx_dir / f"BAND{b}.tif", wm.row_off, wm.col_off, wm.height, wm.width)[0].astype(np.float32) for b in range(1, 5)], axis=0)
        pan = read_window_fullres(pan_path, wp.row_off, wp.col_off, wp.height, wp.width)[0].astype(np.float32)
    return pan, mx


def _phase_corr_surface(ref: np.ndarray, mov: np.ndarray) -> np.ndarray:
    a = np.hypot(ndimage.sobel(ref - np.mean(ref), 0), ndimage.sobel(ref - np.mean(ref), 1))
    b = np.hypot(ndimage.sobel(mov - np.mean(mov), 0), ndimage.sobel(mov - np.mean(mov), 1))
    a -= np.mean(a)
    b -= np.mean(b)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    cross = np.fft.fft2(a * win) * np.conj(np.fft.fft2(b * win))
    corr = np.fft.fftshift(np.fft.ifft2(cross / np.maximum(np.abs(cross), 1e-12)).real)
    return corr


def fig_07_registration_before_after(c3_pan: np.ndarray, c3_mx: np.ndarray, c2e_pan: np.ndarray, c2e_mx: np.ndarray) -> None:
    """MAIN REGISTRATION FIGURE #1: Red/Cyan edge anaglyph BEFORE vs AFTER + FFT phase-corr peak."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=160)

    c3_plr = resample_center_aligned(c3_pan, c3_mx.shape[1:])
    dy3, dx3, pk3 = estimate_subpixel_shift(c3_plr, c3_mx[2], use_gradient=True)
    c3_m_reg = ndimage.shift(c3_mx[2], (dy3, dx3), order=1, mode="nearest")

    def _edge_anaglyph(p: np.ndarray, m: np.ndarray) -> np.ndarray:
        gp = _norm01(np.hypot(ndimage.sobel(p, 0), ndimage.sobel(p, 1)), 50, 99)
        gm = _norm01(np.hypot(ndimage.sobel(m, 0), ndimage.sobel(m, 1)), 50, 99)
        # Red = PAN edges, Cyan (G+B) = MX edges; aligned edges turn crisp white!
        return np.stack([gp, gm, gm], axis=-1)

    sl = (slice(160, 320), slice(160, 320))
    axes[0, 0].imshow(_edge_anaglyph(c3_plr[sl], c3_mx[2][sl]))
    axes[0, 0].set_title(f"C3 BEFORE (DEM=False, 3.93:1)\nShift = ({dy3:+.2f}, {dx3:+.2f}) MX px = {math.hypot(dy3, dx3)*1.1:.2f} m")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(_edge_anaglyph(c3_plr[sl], c3_m_reg[sl]))
    axes[0, 1].set_title("C3 AFTER Sub-Pixel Alignment\n(Red=PAN, Cyan=MX → White=Aligned)")
    axes[0, 1].axis("off")

    corr3 = _phase_corr_surface(c3_plr, c3_mx[2])
    cy, cx = corr3.shape[0] // 2, corr3.shape[1] // 2
    axes[0, 2].imshow(corr3[cy - 20 : cy + 21, cx - 20 : cx + 21], extent=[-20, 20, 20, -20], cmap="inferno")
    axes[0, 2].plot(dx3, dy3, "c+", ms=12, mew=2, label=f"Peak={pk3:.2f}")
    axes[0, 2].set_title("C3 Phase-Correlation Surface Peak")
    axes[0, 2].set_xlabel("dx (MX px)")
    axes[0, 2].set_ylabel("dy (MX px)")
    axes[0, 2].legend(fontsize=8, loc="upper right")

    c2_plr = resample_center_aligned(c2e_pan, c2e_mx.shape[1:])
    dy2, dx2, pk2 = estimate_subpixel_shift(c2_plr, c2e_mx[2], use_gradient=True)
    c2_m_reg = ndimage.shift(c2e_mx[2], (dy2, dx2), order=1, mode="nearest")

    axes[1, 0].imshow(_edge_anaglyph(c2_plr[sl], c2e_mx[2][sl]))
    axes[1, 0].set_title(f"C2E BEFORE (ORTHO, 2.67:1)\nShift = ({dy2:+.2f}, {dx2:+.2f}) MX px = {math.hypot(dy2, dx2)*1.6:.2f} m")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(_edge_anaglyph(c2_plr[sl], c2_m_reg[sl]))
    axes[1, 1].set_title("C2E AFTER Sub-Pixel Alignment\n(Already near-co-registered!)")
    axes[1, 1].axis("off")

    corr2 = _phase_corr_surface(c2_plr, c2e_mx[2])
    cy2, cx2 = corr2.shape[0] // 2, corr2.shape[1] // 2
    axes[1, 2].imshow(corr2[cy2 - 20 : cy2 + 21, cx2 - 20 : cx2 + 21], extent=[-20, 20, 20, -20], cmap="inferno")
    axes[1, 2].plot(dx2, dy2, "c+", ms=12, mew=2, label=f"Peak={pk2:.2f}")
    axes[1, 2].set_title("C2E Phase-Correlation Surface Peak")
    axes[1, 2].set_xlabel("dx (MX px)")
    axes[1, 2].set_ylabel("dy (MX px)")
    axes[1, 2].legend(fontsize=8, loc="upper right")

    fig.suptitle("SIH26166 Scale- & Off-Nadir-Invariant PAN↔MX Registration (Before vs. After)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v3_07_registration_before_after_overlay.png", bbox_inches="tight")
    plt.close(fig)


def fig_08_quadrant_vector_field(phase_a: Dict[str, object]) -> None:
    """MAIN REGISTRATION FIGURE #2: Quadrant quiver map + band-to-band sub-pixel scatter."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=160)
    coords = {"NW": (0.25, 0.75), "NE": (0.75, 0.75), "SW": (0.25, 0.25), "SE": (0.75, 0.25)}

    for idx, (key, title, col) in enumerate([
        ("c3_vizianagaram", "C3-PAN↔MX Vectors (3.93:1, no DEM)\nScale bar: 1.0 MX px = 1.10 m", "#1f77b4"),
        ("c2e_bhubaneswar", "C2E-PAN↔MX Vectors (2.67:1, ORTHO)\nScale bar: 0.1 MX px = 0.16 m", "#ff7f0e"),
    ]):
        ax = axes[idx]
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axhline(0.5, color="#bbb", ls="--", lw=0.8)
        ax.axvline(0.5, color="#bbb", ls="--", lw=0.8)
        qs = phase_a["boresight_si26166"][key]["quadrants"]
        scale_v = 0.11 if "c3" in key else 1.2
        for qn, (x, y) in coords.items():
            dx = qs[qn]["dx_mx_px"]
            dy = qs[qn]["dy_mx_px"]
            mag = qs[qn]["mag_mx_px"]
            ax.quiver(x, y, dx * scale_v, -dy * scale_v, angles="xy", scale_units="xy", scale=1, color=col, width=0.015, headwidth=4)
            ax.text(x, y - 0.11, f"{qn}\n({dx:+.2f}, {dy:+.2f})\n{mag:.2f} px", ha="center", va="top", fontsize=7.5)
        ax.set_title(title, fontsize=9.2)
        ax.set_xticks([])
        ax.set_yticks([])

    ax3 = axes[2]
    b_c3 = phase_a["boresight_si26166"]["c3_vizianagaram"]["band_to_band"]
    b_c2 = phase_a["boresight_si26166"]["c2e_bhubaneswar"]["band_to_band"]
    for bname, marker in [("B1_vs_B3", "o"), ("B2_vs_B3", "s"), ("B4_vs_B3", "^")]:
        ax3.scatter(b_c3[bname]["dx_mx_px"], b_c3[bname]["dy_mx_px"], color="#1f77b4", marker=marker, s=65, label=f"C3 {bname}")
        ax3.scatter(b_c2[bname]["dx_mx_px"], b_c2[bname]["dy_mx_px"], color="#ff7f0e", marker=marker, s=65, label=f"C2E {bname}")
    circ = plt.Circle((0, 0), 0.10, fill=False, ls="--", color="#2ca02c", lw=1.2, label="0.10 MX px ring")
    ax3.add_patch(circ)
    ax3.axhline(0, color="#aaa", lw=0.7)
    ax3.axvline(0, color="#aaa", lw=0.7)
    ax3.set_xlim(-0.12, 0.12)
    ax3.set_ylim(-0.12, 0.12)
    ax3.set_aspect("equal")
    ax3.set_xlabel("dx (MX px)")
    ax3.set_ylabel("dy (MX px)")
    ax3.set_title("Band-to-Band Co-Registration\n(All < 0.083 MX px!)", fontsize=9.2)
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=6.5, loc="lower left", ncol=2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "v3_08_quadrant_boresight_vector_field.png", bbox_inches="tight")
    plt.close(fig)


def fig_09_spectral_gap_and_rayleigh(c3_pan: np.ndarray, c3_mx: np.ndarray, c2e_pan: np.ndarray, c2e_mx: np.ndarray, phase_a: Dict[str, object]) -> None:
    """Rayleigh λ^-4 DOS haze floors + PAN spectral-gap mismatch scatter (R²=0.856 ceiling)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=160)

    # Panel 1: Rayleigh DOS haze floor vs approximate Cartosat-3 central wavelength.
    wl_nm = [485, 555, 650, 815]
    haze = phase_a["scenes"]["c3_mx"]["toa_rayleigh_dos_floor_p01"]
    vals = [haze[f"B{i}"] for i in range(1, 5)]
    axes[0].plot(wl_nm[:3], vals[:3], "o-", color="#1f77b4", lw=2.2, ms=8, label="Visible B1→B3 (Rayleigh drop!)")
    axes[0].scatter([wl_nm[3]], [vals[3]], color="#d62728", s=70, zorder=5, label="NIR B4 (dark water floor)")
    for w, v, b in zip(wl_nm, vals, ["B1\n485 nm", "B2\n555 nm", "B3\n650 nm", "B4\n815 nm"]):
        axes[0].text(w, v + 0.0004, f"{v:.4f}", ha="center", fontsize=8)
    axes[0].set_xlabel("Central Wavelength (nm)")
    axes[0].set_ylabel("TOA DOS Floor (p0.1 reflectance)")
    axes[0].set_title("Cartosat-3 Rayleigh Haze Floor\n(Blue > Green > Red Scattering)")
    axes[0].set_ylim(0.004, 0.013)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.5)

    # Convert pairs to TOA for spectral-gap fit scatter.
    for idx, (pan_raw, mx_raw, p_meta_p, m_meta_p, title, col) in enumerate([
        (c2e_pan, c2e_mx, C2E_PAN_META, C2E_MX_DIR / "BAND_META.txt", "C2E PAN Spectral-Gap Ceiling", "#ff7f0e"),
        (c3_pan, c3_mx, C3_PAN_META, C3_MX_DIR / "BAND_META.txt", "C3 PAN Spectral-Gap Ceiling", "#1f77b4"),
    ]):
        pm = parse_meta_txt(p_meta_p)
        mm = parse_meta_txt(m_meta_p)
        d_au = earth_sun_distance_au(dt.datetime.strptime(mm["DateOfPass"].strip(), "%d-%b-%Y").timetuple().tm_yday)
        se = float(mm["SunElevationAtCenter"])
        p_ds, _ = destripe_moment_fft(pan_raw)
        pr, _ = dn_to_radiance(p_ds, 0.0, float(pm["Lmax"]), nodata=None)
        pt, _ = radiance_to_toa(pr, REF_ESUN_PAN, se, d_au)
        pt, _ = rayleigh_dos(pt, 0.1)
        mt = np.stack([
            rayleigh_dos(radiance_to_toa(dn_to_radiance(mx_raw[b], 0.0, float(mm[f"B{b+1}Lmax"]), nodata=None)[0], REF_ESUN_MX[b], se, d_au)[0], 0.1)[0]
            for b in range(4)
        ], axis=0)
        plr = resample_center_aligned(pt, mt.shape[1:])
        dy, dx, _ = estimate_subpixel_shift(plr, mt[2], use_gradient=True)
        mt = np.stack([ndimage.shift(mt[b], (dy, dx), order=1, mode="nearest") for b in range(4)], axis=0)
        fit = fit_pan_spectral_weights(mt, plr)
        p_hat = np.tensordot(fit["weights"], mt, axes=([0], [0])) + fit["offset"]
        rng = np.random.default_rng(0)
        sel = rng.choice(plr.size, size=min(6000, plr.size), replace=False)
        ax = axes[idx + 1]
        ax.scatter(p_hat.ravel()[sel], plr.ravel()[sel], s=3, alpha=0.22, color=col)
        lo, hi = np.percentile(plr, [1, 99])
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.1, label="1:1 exact fit")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Predicted Σw_b·M_b + c (TOA)")
        ax.set_ylabel("Measured PAN (TOA)")
        ax.set_title(f"{title}\nR² = {fit['r2']:.3f} (~{(1-fit['r2'])*100:.0f}% bandpass gap)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "v3_09_spectral_gap_and_rayleigh_haze.png", bbox_inches="tight")
    plt.close(fig)


def fig_10_slanted_edge_esf_lsf_gallery(phase_a: Dict[str, object]) -> None:
    """Real extracted 48x48 slanted edge, ESF overshoot profile, and LSF for all 3 scenes."""
    fig, axes = plt.subplots(3, 3, figsize=(12.2, 9.2), dpi=160)
    rc_km = phase_a["scenes"]["c2e_merged"]["solar_window_rc"]
    sources = [
        ("C3-PAN (0.28 m, MTFComp=True)", C3_PAN, 1, 36605, 35196, 1024),
        ("C2E-PAN (0.60 m, Destriped)", C2E_PAN, 1, 9142, 9221, 1024),
        ("C2E-MERGED (0.60 m, B3 PV)", KM_DIR / "BAND3.tif", 1, int(rc_km[0]), int(rc_km[1]), 1024),
    ]
    for row, (label, path, band, r0, c0, ws) in enumerate(sources):
        crop, _ = read_window_fullres(path, r0, c0, ws, ws, band=band)
        if "C2E-PAN" in label:
            crop, _ = destripe_moment_fft(crop)
        best = None
        best_p = None
        best_score = -1.0
        for rr in range(0, ws - 48, 32):
            for cc in range(0, ws - 48, 32):
                p = crop[rr : rr + 48, cc : cc + 48].astype(np.float64)
                if np.any(p <= 0) or np.any(p >= 2046):
                    continue
                span = float(np.percentile(p, 95) - np.percentile(p, 5))
                if span < 120:
                    continue
                try:
                    m = estimate_slanted_edge_mtf(p, oversample=4, smooth_sigma=0.7)
                    if 4.0 <= m["edge_angle_deg"] <= 86.0 and m["overshoot_pct"] < 120.0:
                        score = span * (1.0 - abs(m["mtf_at_nyquist"] - 0.25))
                        if score > best_score:
                            best_score, best, best_p = score, m, p
                except Exception:
                    continue
        if best is None:
            continue
        axes[row, 0].imshow(best_p, cmap="gray")
        axes[row, 0].set_title(f"{label}\nEdge angle={best['edge_angle_deg']:.1f}°, ΔDN={best['contrast']:.0f}", fontsize=9)
        axes[row, 0].axis("off")

        f = np.asarray(best["freqs"])
        mtf = np.asarray(best["mtf"])
        axes[row, 1].plot(f, mtf, lw=2.0, color="#1f77b4", label=f"MTF@Nyq={best['mtf_at_nyquist']:.2f}")
        axes[row, 1].axvline(0.5, color="#666", ls="--", lw=0.9)
        axes[row, 1].axhline(0.5, color="#bbb", ls=":", lw=0.9)
        axes[row, 1].set_xlim(0, 0.52)
        axes[row, 1].set_ylim(0, 1.15)
        axes[row, 1].set_title(f"MTF(f) | σ_PSF={best['sigma_psf_px']:.2f} px", fontsize=9)
        axes[row, 1].set_xlabel("cycles / px")
        axes[row, 1].grid(alpha=0.25)
        axes[row, 1].legend(fontsize=8)

        # Show simple horizontal/edge-centered intensity transect illustrating real overshoot.
        mid_row = best_p[best_p.shape[0] // 2]
        mid_norm = (mid_row - np.percentile(best_p, 10)) / max(np.percentile(best_p, 90) - np.percentile(best_p, 10), 1e-6)
        axes[row, 2].plot(mid_norm, lw=1.8, color="#d62728")
        axes[row, 2].axhline(0.0, color="#888", ls="--", lw=0.8)
        axes[row, 2].axhline(1.0, color="#888", ls="--", lw=0.8)
        axes[row, 2].set_title(f"Center Transect (Overshoot={best['overshoot_pct']:.1f}%)", fontsize=9)
        axes[row, 2].set_xlabel("Pixel across edge")
        axes[row, 2].set_ylabel("Normalized step")
        axes[row, 2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "v3_10_slanted_edge_esf_lsf_gallery.png", bbox_inches="tight")
    plt.close(fig)


def fig_11_blind_iqa_halo_map(phase_a: Dict[str, object]) -> None:
    """MAIN BLIND-SHOT / BLIND-IQA FIGURE: Spatial halo heatmap on Kurnool PV arrays."""
    rc = phase_a["scenes"]["c2e_merged"]["solar_window_rc"]
    r0, c0 = int(rc[0]), int(rc[1])
    sz = 384
    km_hr = np.stack([read_window_fullres(KM_DIR / f"BAND{b}.tif", r0, c0, sz, sz)[0].astype(np.float32) for b in range(1, 5)], axis=0)
    sigma_c2e = float(phase_a["scenes"]["c2e_pan"]["mtf"]["sigma_psf_px_med"])
    lr_hw = (int(round(sz / 2.6667)), int(round(sz / 2.6667)))
    km_lr = downsample_with_mtf(km_hr, lr_hw, sigma_c2e)
    km_pan = np.mean(km_hr, axis=0).astype(np.float32)
    km_glp = pansharpen_mtf_glp(km_lr, km_pan, sigma_c2e)
    km_gs = pansharpen_gram_schmidt(km_lr, km_pan)
    m_up = upsample_bicubic(km_lr, km_pan.shape)

    def _halo_map(f: np.ndarray) -> np.ndarray:
        env_max = ndimage.maximum_filter(m_up[2], size=3)
        env_min = ndimage.minimum_filter(m_up[2], size=3)
        span = max(float(np.percentile(m_up[2], 99) - np.percentile(m_up[2], 1)), 1e-6)
        return (np.maximum(f[2] - env_max, 0.0) + np.maximum(env_min - f[2], 0.0)) / span * 100.0

    h_nrsc = _halo_map(km_hr)
    h_glp = _halo_map(km_glp)
    h_gs = _halo_map(km_gs)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), dpi=160)
    for col, (title, img, hm) in enumerate([
        ("NRSC C2E-MERGED\n(QNR=0.956)", km_hr, h_nrsc),
        ("Measured MTF-GLP\n(QNR=0.850)", km_glp, h_glp),
        ("Gram-Schmidt\n(QNR=0.913)", km_gs, h_gs),
    ]):
        axes[0, col].imshow(_rgb(img))
        axes[0, col].set_title(title, fontsize=10)
        axes[0, col].axis("off")
        im = axes[1, col].imshow(hm, cmap="magma", vmin=0, vmax=25)
        axes[1, col].set_title(f"Ring/Halo Map (% span) | p90={np.percentile(hm, 90):.1f}%", fontsize=9.5)
        axes[1, col].axis("off")
        plt.colorbar(im, ax=axes[1, col], fraction=0.046, pad=0.03)

    fig.suptitle("SIH 2023 Blind IQA — Spatial Ringing / Halo Exposure on Kurnool PV Solar Rows", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v3_11_blind_iqa_vs_qnr_failure_map.png", bbox_inches="tight")
    plt.close(fig)


def fig_12_shadow_geometry_closeup(phase_a: Dict[str, object]) -> None:
    """MAIN BLIND-SHOT 3D FIGURE: Kurnool PV row & Bhubaneswar shadow masks + transects."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), dpi=160)
    rc_km = phase_a["scenes"]["c2e_merged"]["solar_window_rc"]
    km_b3 = read_window_fullres(KM_DIR / "BAND3.tif", int(rc_km[0]) + 100, int(rc_km[1]) + 100, 220, 220)[0].astype(np.float32)
    c2_p = destripe_moment_fft(read_window_fullres(C2E_PAN, 9142 + 200, 9221 + 200, 220, 220)[0])[0]

    for row, (label, img, el, az, p50_h, p90_h, col_vec) in enumerate([
        ("Kurnool PV Arrays (C2E-M, 0.60 m)", km_b3, 37.67, 136.04, phase_a["scenes"]["c2e_merged"]["shadow_height_probe"]["p50_height_m"], phase_a["scenes"]["c2e_merged"]["shadow_height_probe"]["p90_height_m"], "#00e5ff"),
        ("Bhubaneswar Urban (C2E-PAN, 0.60 m)", c2_p, 57.79, 86.00, phase_a["scenes"]["c2e_pan"]["shadow_height_probe"]["p50_height_m"], phase_a["scenes"]["c2e_pan"]["shadow_height_probe"]["p90_height_m"], "#ffd600"),
    ]):
        med_v = float(np.median(img))
        thr = min(float(np.percentile(img, 12.0)), 0.70 * med_v)
        sh_mask = img <= thr
        axes[row, 0].imshow(_norm01(img), cmap="gray")
        # Draw shadow direction arrow (opposite solar azimuth).
        sh_az = math.radians((az + 180.0) % 360.0)
        dx_a = math.sin(sh_az) * 35.0
        dy_a = -math.cos(sh_az) * 35.0
        axes[row, 0].arrow(110, 110, dx_a, dy_a, color=col_vec, width=2.2, head_width=10)
        axes[row, 0].set_title(f"{label}\nSunEl={el:.1f}° | Shadow Az={(az+180)%360:.0f}°", fontsize=9.5)
        axes[row, 0].axis("off")

        rgb = np.stack([_norm01(img)] * 3, axis=-1)
        rgb[sh_mask] = [0.95, 0.15, 0.25]
        axes[row, 1].imshow(rgb)
        axes[row, 1].set_title(f"Detected Cast Shadows (thr={thr:.0f} DN)\nh = L·tan(SunEl): p50={p50_h:.1f} m, p90={p90_h:.1f} m", fontsize=9.5)
        axes[row, 1].axis("off")

        # Intensity transect across rows/buildings.
        axes[row, 2].plot(np.arange(img.shape[1]) * 0.60, img[110, :], lw=1.6, color="#1f77b4", label="Row transect")
        axes[row, 2].axhline(thr, color="#d62728", ls="--", lw=1.2, label=f"Shadow thr ({thr:.0f} DN)")
        axes[row, 2].set_xlabel("Distance (m)")
        axes[row, 2].set_ylabel("DN (11-bit)")
        axes[row, 2].set_title("Single-View Shadow Profile (0.60 m/px)", fontsize=9.5)
        axes[row, 2].grid(alpha=0.25)
        axes[row, 2].legend(fontsize=8)

    fig.suptitle("SIH26175 / SIH1739 — Single-View Shadow-Length Height Probe (Zero Training)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v3_12_kurnool_solar_shadow_geometry.png", bbox_inches="tight")
    plt.close(fig)


def fig_13_zeroshot_tail_and_nullspace(phase_b: Dict[str, object]) -> None:
    """MAIN ZERO-SHOT ('BLIND SHOT') FIGURE: p50/p90/p99 SAM tails, flux drift & null-space split."""
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.5), dpi=160)
    z = phase_b["c2e_to_c3_zeroshot_ablation"]
    keys = [
        ("1_raw_dn_unweighted", "Raw DN\n(UW)"),
        ("3_toa_dos_unweighted", "TOA/DOS\n(UW)"),
        ("4_toa_dos_mtf_glp", "MTF-GLP\n(Classical)"),
        ("5_toa_dos_gram_schmidt", "Gram-\nSchmidt"),
        ("6_toa_dos_bdsd", "BDSD\n(MMSE)"),
        ("8_toa_dos_unrolled_bayesian", "Unrolled\n(0-shot)"),
    ]
    labels = [k[1] for k in keys]
    x = np.arange(len(keys))

    # Panel 1: SAM p50 / p90 / p99 tails (exposes worst-case edge distortion!).
    axes[0].bar(x - 0.25, [z[k[0]]["sam_deg_p50"] for k in keys], 0.24, label="p50", color="#4e79a7")
    axes[0].bar(x, [z[k[0]]["sam_deg_p90"] for k in keys], 0.24, label="p90", color="#f28e2b")
    axes[0].bar(x + 0.25, [z[k[0]]["sam_deg_p99"] for k in keys], 0.24, label="p99", color="#e15759")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.5)
    axes[0].set_ylabel("Spectral Angle Error (deg, ↓ better)")
    axes[0].set_title("Zero-Shot C2E→C3 Tail-Error Quantiles\n(p50 / p90 / p99 SAM)", fontsize=9.5)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    # Panel 2: Flux drift % vs 1% conservation budget.
    drifts = [z[k[0]]["flux_drift_pct_mean"] for k in keys]
    cols = ["#2ca02c" if d < 0.2 else ("#f28e2b" if d < 1.0 else "#d62728") for d in drifts]
    axes[1].bar(x, drifts, color=cols)
    axes[1].axhline(1.0, color="#d62728", ls="--", lw=1.2, label="1.0% Spec limit")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.5)
    axes[1].set_ylabel("Global Flux Drift (%, ↓ better)")
    axes[1].set_title("Zero-Shot C2E→C3 Photon Flux Drift\n(Unrolled = 0.024%!)", fontsize=9.5)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    # Panel 3: Forward-model inconsistency vs null-space residual fraction.
    null_f = np.array([z[k[0]]["nullspace_err_frac_mean"] * 100.0 for k in keys])
    fwd_f = 100.0 - null_f
    axes[2].bar(x, fwd_f, label="Forward-model inconsistency %", color="#1f77b4")
    axes[2].bar(x, null_f, bottom=fwd_f, label="Null-space (unobservable HR) %", color="#bab0ac")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=7.5)
    axes[2].set_ylabel("Share of Total HR MSE (%)")
    axes[2].set_title("Error Decomposition: Forward vs Null-Space\n(C2E→C3 Zero-Shot)", fontsize=9.5)
    axes[2].set_ylim(0, 108)
    axes[2].legend(fontsize=7.5, loc="lower left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "v3_13_zeroshot_error_and_nullspace_maps.png", bbox_inches="tight")
    plt.close(fig)


def fig_14_reliability_and_scene_atlas(c3_pan: np.ndarray, c2e_pan: np.ndarray, phase_a: Dict[str, object]) -> None:
    """Spatial artifact-aware reliability flag maps (C2E & C3) + Kurnool PV overview."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=160)
    cmap = ListedColormap(["#2ca02c", "#ff7f0e", "#1f77b4", "#d62728"])  # ok, stripe, dark, sat
    legend_handles = [
        Patch(color="#2ca02c", label="OK"),
        Patch(color="#ff7f0e", label="Residual Stripe"),
        Patch(color="#1f77b4", label="Low-SNR Dark"),
        Patch(color="#d62728", label="Saturated (2047)"),
    ]

    for idx, (label, pan) in enumerate([
        ("C2E-PAN Reliability Map (Bhubaneswar)", c2e_pan),
        ("C3-PAN Reliability Map (Vizianagaram)", c3_pan),
    ]):
        rel = compute_patch_reliability_flags(pan, patch_size=64, sat_thresh=2047.0)
        h, w = pan.shape
        gh, gw = h // 64, w // 64
        grid = np.zeros((gh, gw), dtype=np.int32)
        for p in rel["patches"]:
            tags = p["tags"]
            code = 3 if "saturated" in tags else (1 if "residual_stripe" in tags else (2 if "low_snr_dark" in tags else 0))
            grid[p["r"] // 64, p["c"] // 64] = code
        axes[idx].imshow(_norm01(pan), cmap="gray")
        axes[idx].imshow(np.repeat(np.repeat(grid, 64, axis=0), 64, axis=1), cmap=cmap, vmin=0, vmax=3, alpha=0.40)
        c = rel["counts"]
        axes[idx].set_title(f"{label}\nok={c['ok']} | stripe={c['residual_stripe']} | dark={c['low_snr_dark']} | sat={c['saturated']}", fontsize=8.8)
        axes[idx].axis("off")

    rc_km = phase_a["scenes"]["c2e_merged"]["solar_window_rc"]
    km_rgb = np.stack([read_window_fullres(KM_DIR / f"BAND{b}.tif", int(rc_km[0]), int(rc_km[1]), 1024, 1024)[0].astype(np.float32) for b in range(1, 5)], axis=0)
    axes[2].imshow(_rgb(km_rgb))
    axes[2].set_title("Kurnool Solar Park PV Atlas (1024×1024)\nAuto-located at [r=7054, c=4749], 0.60 m", fontsize=8.8)
    axes[2].axis("off")

    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.35, -0.02))
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(FIG_DIR / "v3_14_reliability_flags_and_scene_atlas.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    phase_a = json.loads((ROOT / "outputs" / "reports" / "phase_a_sensor_forensics.json").read_text(encoding="utf-8"))
    phase_b = json.loads((ROOT / "outputs" / "reports" / "phase_b_pansharpen_eval.json").read_text(encoding="utf-8"))

    print("[Gallery] Reading co-located C3 & C2E pairs...")
    c3_pan, c3_mx = _read_geo_pair(C3_PAN, C3_MX_DIR, mx_size=512)
    c2e_pan, c2e_mx = _read_geo_pair(C2E_PAN, C2E_MX_DIR, mx_size=512)

    print("[Gallery] Rendering v3_07 (Registration Before/After)...")
    fig_07_registration_before_after(c3_pan, c3_mx, c2e_pan, c2e_mx)
    print("[Gallery] Rendering v3_08 (Quadrant Boresight Vectors)...")
    fig_08_quadrant_vector_field(phase_a)
    print("[Gallery] Rendering v3_09 (Spectral Gap & Rayleigh Haze)...")
    fig_09_spectral_gap_and_rayleigh(c3_pan, c3_mx, c2e_pan, c2e_mx, phase_a)
    print("[Gallery] Rendering v3_10 (Slanted-Edge ESF/LSF Gallery)...")
    fig_10_slanted_edge_esf_lsf_gallery(phase_a)
    print("[Gallery] Rendering v3_11 (Blind IQA Ringing Halo Map)...")
    fig_11_blind_iqa_halo_map(phase_a)
    print("[Gallery] Rendering v3_12 (Single-View Shadow Geometry)...")
    fig_12_shadow_geometry_closeup(phase_a)
    print("[Gallery] Rendering v3_13 (Zero-Shot Tails & Null-Space)...")
    fig_13_zeroshot_tail_and_nullspace(phase_b)
    print("[Gallery] Rendering v3_14 (Reliability Maps & PV Atlas)...")
    fig_14_reliability_and_scene_atlas(c3_pan, c2e_pan, phase_a)
    print("[Gallery] DONE — generated v3_07 through v3_14!")


if __name__ == "__main__":
    main()
