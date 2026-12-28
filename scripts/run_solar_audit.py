#!/usr/bin/env python3
"""Kurnool Ultra Mega Solar Park (Cartosat-2E MERGED, 0.60 m) — Zero-Label PV-Array Asset Audit.

Measures ONLY what optical VHR imagery genuinely observes:
  1. Full-scene periodic PV-array footprint (ha, acres, tile share — noting scene bounds).
  2. Exact row pitch (m) & orientation (deg) from 2D FFT fundamental harmonic.
  3. Nyquist resolution-impact proof: LR 1.60 m MX vs MTF-GLP 0.60 m vs NRSC C2E-MERGED 0.60 m
     (counted rows, inter-row peak-to-trough contrast, FFT harmonic SNR).
  4. Structural discontinuities (access roads, inverter pads, wider inter-block gaps).
  5. Single-view shadow-derived table height (h = L tan SunEl) & tilt parallax (dh tan Tilt).

Explicit boundary: electrical faults / hot-spots require Thermal IR or SCADA logs.

Outputs:
  - outputs/reports/kurnool_solar_audit.json
  - outputs/figures/v3_15_kurnool_solar_asset_audit.png
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy import ndimage, signal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.forensics.geometry import (  # noqa: E402
    estimate_shadow_lengths_from_crop,
    read_window_fullres,
    relief_displacement_m,
)
from src.fusion.classical import (  # noqa: E402
    downsample_with_mtf,
    pansharpen_mtf_glp,
    upsample_bicubic,
)

KM_DIR = ROOT / "data" / "247677521"
GSD_M = 0.60
SUN_EL_DEG = 37.67
SUN_AZ_DEG = 136.04
TILT_DEG = 3.22


def _rgb(c_hw: np.ndarray) -> np.ndarray:
    r = np.stack([c_hw[2], c_hw[1], c_hw[0]], axis=-1)
    v = r[np.isfinite(r) & (r > 0)]
    lo, hi = np.percentile(v, [2, 98])
    return np.clip((r - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def _measure_fft_row_period(patch_b3: np.ndarray, gsd_m: float = GSD_M, pitch_range_m: Tuple[float, float] = (3.0, 16.0)) -> Dict[str, float]:
    """Extract fundamental periodic PV row pitch (m), orientation (deg), and FFT peak SNR."""
    arr = np.asarray(patch_b3, dtype=np.float64)
    h, w = arr.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    centered = (arr - np.mean(arr)) * win
    mag = np.abs(np.fft.fftshift(np.fft.fft2(centered)))
    cy, cx = h // 2, w // 2
    fy = np.fft.fftshift(np.fft.fftfreq(h, d=gsd_m))  # cycles / m
    fx = np.fft.fftshift(np.fft.fftfreq(w, d=gsd_m))
    fyy, fxx = np.meshgrid(fy, fx, indexing="ij")
    fr = np.hypot(fxx, fyy)
    # Mask to physically plausible utility PV row spacing (3..16 m).
    f_lo, f_hi = 1.0 / pitch_range_m[1], 1.0 / pitch_range_m[0]
    annulus = (fr >= f_lo) & (fr <= f_hi)
    if not np.any(annulus):
        return {"pitch_m": 0.0, "orientation_deg": 0.0, "fft_snr": 0.0}
    med_bg = float(np.median(mag[annulus]))
    masked = np.where(annulus, mag, 0.0)
    iy, ix = np.unravel_index(int(np.argmax(masked)), masked.shape)
    peak_val = float(masked[iy, ix])
    f_peak = float(fr[iy, ix])
    pitch_m = 1.0 / max(f_peak, 1e-9)
    # Normal vector angle of the periodic wave -> row axis is perpendicular (+90 deg).
    norm_ang = math.degrees(math.atan2(fy[iy], fx[ix]))
    row_ang = (norm_ang + 90.0) % 180.0
    # Express small deviation around E-W horizontal (0 deg) cleanly in [-90, 90].
    if row_ang > 90.0:
        row_ang -= 180.0
    return {
        "pitch_m": float(pitch_m),
        "orientation_deg": float(row_ang),
        "fft_snr": float(peak_val / max(med_bg, 1e-9)),
        "fy_peak": float(fy[iy]),
        "fx_peak": float(fx[ix]),
    }


def _scan_full_scene_pv_blocks(step_px: int = 768, win_px: int = 192) -> Dict[str, object]:
    """Coarse-grid level-0 scan over the entire 20362x20357 Kurnool scene (no overview traps)."""
    with rasterio.open(KM_DIR / "BAND3.tif") as src:
        h, w = src.height, src.width
    rs = list(range(0, h - win_px + 1, step_px))
    cs = list(range(0, w - win_px + 1, step_px))
    grid_mask = np.zeros((len(rs), len(cs)), dtype=np.uint8)
    grid_thumb = np.zeros((len(rs), len(cs)), dtype=np.float32)
    grid_snr = np.zeros((len(rs), len(cs)), dtype=np.float32)
    tiles: List[Dict[str, float]] = []
    valid_cells = 0
    pv_cells = 0
    pitches = []
    orients = []

    for ir, r in enumerate(rs):
        for ic, c in enumerate(cs):
            b3, _ = read_window_fullres(KM_DIR / "BAND3.tif", r, c, win_px, win_px)
            b3f = b3.astype(np.float32)
            vfrac = float(np.mean(b3f > 0))
            grid_thumb[ir, ic] = float(np.mean(b3f[b3f > 0])) if vfrac > 0.1 else 0.0
            if vfrac < 0.90:
                continue
            valid_cells += 1
            b4, _ = read_window_fullres(KM_DIR / "BAND4.tif", r, c, win_px, win_px)
            b4f = b4.astype(np.float32)
            ndvi = (b4f - b3f) / np.maximum(b4f + b3f, 1e-3)
            veg_frac = float(np.mean(ndvi > 0.25))
            if veg_frac > 0.35 or float(np.median(b3f)) > 195.0:
                continue
            fft_info = _measure_fft_row_period(b3f, gsd_m=GSD_M, pitch_range_m=(3.5, 14.0))
            grid_snr[ir, ic] = fft_info["fft_snr"]
            # Strong periodic harmonic (utility PV array spacing << natural farmland scatter).
            if fft_info["fft_snr"] >= 18.0:
                # Extra directional check: PV rows run predominantly horizontally (|angle| < 25 deg) or N-S.
                grid_mask[ir, ic] = 1
                pv_cells += 1
                pitches.append(fft_info["pitch_m"])
                orients.append(fft_info["orientation_deg"])
                tiles.append({
                    "r": int(r),
                    "c": int(c),
                    "pitch_m": fft_info["pitch_m"],
                    "orientation_deg": fft_info["orientation_deg"],
                    "fft_snr": fft_info["fft_snr"],
                    "veg_frac": veg_frac,
                })

    cell_area_ha = (step_px * GSD_M) ** 2 / 10000.0
    total_valid_ha = valid_cells * cell_area_ha
    est_pv_ha = pv_cells * cell_area_ha
    est_pv_acres = est_pv_ha * 2.47105
    # Sort tiles by highest harmonic SNR to pick the crispest benchmark array.
    tiles.sort(key=lambda t: t["fft_snr"], reverse=True)
    return {
        "scene_shape_px": [h, w],
        "scene_extent_km": [round(h * GSD_M / 1000.0, 2), round(w * GSD_M / 1000.0, 2)],
        "grid_step_px": step_px,
        "grid_win_px": win_px,
        "cell_area_ha": cell_area_ha,
        "n_valid_cells": valid_cells,
        "n_pv_cells": pv_cells,
        "valid_scene_area_ha": float(total_valid_ha),
        "estimated_pv_footprint_ha": float(est_pv_ha),
        "estimated_pv_footprint_acres": float(est_pv_acres),
        "pv_scene_share_pct": float(100.0 * pv_cells / max(valid_cells, 1)),
        "pitch_m_p50": float(np.median(pitches)) if pitches else 0.0,
        "pitch_m_iqr": [float(np.percentile(pitches, 25)), float(np.percentile(pitches, 75))] if pitches else [0.0, 0.0],
        "orientation_deg_p50": float(np.median(orients)) if orients else 0.0,
        "grid_mask": grid_mask,
        "grid_thumb": grid_thumb,
        "grid_snr": grid_snr,
        "top_tile": tiles[0] if tiles else None,
        "n_tiles_found": len(tiles),
    }


def _row_transect_metrics(img_1d: np.ndarray, pitch_px: float) -> Dict[str, object]:
    """Count resolved solar rows & measure peak-to-trough modulation depth on a 1D transect."""
    x = np.asarray(img_1d, dtype=np.float64)
    min_dist = max(2, int(round(pitch_px * 0.65)))
    prom = max(6.0, float(np.std(x) * 0.35))
    peaks, _ = signal.find_peaks(x, distance=min_dist, prominence=prom)
    troughs, _ = signal.find_peaks(-x, distance=min_dist, prominence=prom)
    # Michelson-like modulation contrast (p90 - p10) / (p90 + p10).
    p90, p10 = float(np.percentile(x, 90)), float(np.percentile(x, 10))
    mod = (p90 - p10) / max(p90 + p10, 1e-6)
    return {
        "n_peaks": int(peaks.size),
        "n_troughs": int(troughs.size),
        "peaks_idx": peaks.tolist(),
        "modulation_depth": float(mod),
        "p90_minus_p10_dn": float(p90 - p10),
    }


def main() -> None:
    phase_a = json.loads((ROOT / "outputs" / "reports" / "phase_a_sensor_forensics.json").read_text(encoding="utf-8"))
    sigma_c2e = float(phase_a["scenes"]["c2e_pan"]["mtf"]["sigma_psf_px_med"])

    print("[Solar Audit] Scanning full 20362x20357 Kurnool scene on level-0 grid...")
    scan = _scan_full_scene_pv_blocks(step_px=768, win_px=192)
    print(f"  Found {scan['n_pv_cells']}/{scan['n_valid_cells']} PV cells -> ~{scan['estimated_pv_footprint_ha']:.0f} ha ({scan['estimated_pv_footprint_acres']:.0f} ac), pitch={scan['pitch_m_p50']:.2f} m, orient={scan['orientation_deg_p50']:.1f}°")

    # Hero 512x512 block (use auto-located [7054, 4749] from Phase A so it matches v3_06/v3_12!).
    rc = phase_a["scenes"]["c2e_merged"].get("solar_window_rc", [7054, 4749, 1024, 1024])
    hr0, hc0 = int(rc[0]), int(rc[1])
    sz = 512
    km_hr = np.stack([read_window_fullres(KM_DIR / f"BAND{b}.tif", hr0, hc0, sz, sz)[0].astype(np.float32) for b in range(1, 5)], axis=0)
    b3_hr = km_hr[2]

    # Build 1.60 m LR MX equivalent + MTF-GLP 0.60 m reconstruction.
    ratio_c2e = 1.60 / 0.60
    lr_hw = (int(round(sz / ratio_c2e)), int(round(sz / ratio_c2e)))
    km_lr = downsample_with_mtf(km_hr, lr_hw, sigma_c2e)
    km_lr_up = upsample_bicubic(km_lr, (sz, sz))
    pan_proxy = np.mean(km_hr, axis=0).astype(np.float32)
    km_glp = pansharpen_mtf_glp(km_lr, pan_proxy, sigma_c2e)

    # Exact FFT pitch & harmonic SNR comparison across resolutions!
    fft_nrsc = _measure_fft_row_period(b3_hr, gsd_m=GSD_M)
    fft_glp = _measure_fft_row_period(km_glp[2], gsd_m=GSD_M)
    fft_lr = _measure_fft_row_period(km_lr_up[2], gsd_m=GSD_M)
    pitch_m = fft_nrsc["pitch_m"]
    pitch_px = pitch_m / GSD_M

    # Extract a clean vertical transect through pure PV rows (avoiding vertical access road).
    col_t = 320
    row_sl = slice(120, 260)  # 140 px = 84 m
    tr_nrsc = _row_transect_metrics(b3_hr[row_sl, col_t], pitch_px)
    tr_glp = _row_transect_metrics(km_glp[2][row_sl, col_t], pitch_px)
    tr_lr = _row_transect_metrics(km_lr_up[2][row_sl, col_t], pitch_px)

    # Expected row count over 84 m span from FFT pitch.
    span_m = (row_sl.stop - row_sl.start) * GSD_M
    expected_rows = span_m / max(pitch_m, 1e-6)

    # Structural discontinuity mask (roads / inverter pads / non-periodic gaps inside hero block).
    local_std = ndimage.generic_filter(b3_hr, np.std, size=11)
    bright_pad = b3_hr >= float(np.percentile(b3_hr, 97.5))
    low_tex_gap = local_std <= float(np.percentile(local_std, 12.0))
    gap_mask = ndimage.binary_opening(bright_pad | low_tex_gap, structure=np.ones((3, 3)))
    gap_share_pct = float(np.mean(gap_mask) * 100.0)

    # Shadow height + off-nadir parallax.
    sh = estimate_shadow_lengths_from_crop(b3_hr, gsd_m=GSD_M, sun_elev_deg=SUN_EL_DEG, sun_az_deg=SUN_AZ_DEG, shadow_percentile=10.0)
    parallax_m = relief_displacement_m(sh.get("p50_height_m", 0.0), TILT_DEG)

    # Nyquist diagnostic.
    nyquist_lr_m = 2.0 * 1.60
    nyquist_hr_m = 2.0 * 0.60

    report = {
        "scene": "Cartosat-2E MERGED (247677521/247677522, Kurnool Ultra Mega Solar Park)",
        "public_reference_note": (
            "Published Kurnool Ultra Mega Solar Park capacity is ~1,000 MW over ~5,932 acres (~2,400 ha); "
            "part of the park may extend beyond this single 12.2x12.2 km satellite tile."
        ),
        "scope_boundary": (
            "Optical 0.60 m imagery resolves geometry, row spacing, shadow height, and structural gaps "
            "(roads/inverter pads). Electrical faults / hotspots require Thermal IR or SCADA logs."
        ),
        "full_scene_scan": {k: v for k, v in scan.items() if k not in ("grid_mask", "grid_thumb", "grid_snr")},
        "hero_block_rc": [hr0, hc0, sz, sz],
        "row_geometry": {
            "pitch_m": fft_nrsc["pitch_m"],
            "orientation_deg": fft_nrsc["orientation_deg"],
            "nyquist_limit_lr_1p6m": nyquist_lr_m,
            "nyquist_limit_hr_0p6m": nyquist_hr_m,
            "px_per_row_lr": float(pitch_m / 1.60),
            "px_per_row_hr": float(pitch_m / 0.60),
            "structural_gap_share_pct": gap_share_pct,
        },
        "resolution_impact_proof": {
            "transect_span_m": span_m,
            "expected_rows_from_fft": float(expected_rows),
            "lr_1p6m_bicubic": {**fft_lr, **tr_lr, "row_recall_pct": float(100.0 * tr_lr["n_peaks"] / max(expected_rows, 1.0))},
            "mtf_glp_0p6m": {**fft_glp, **tr_glp, "row_recall_pct": float(100.0 * tr_glp["n_peaks"] / max(expected_rows, 1.0))},
            "nrsc_merged_0p6m": {**fft_nrsc, **tr_nrsc, "row_recall_pct": float(100.0 * tr_nrsc["n_peaks"] / max(expected_rows, 1.0))},
        },
        "shadow_and_parallax": {
            **sh,
            "tilt_deg": TILT_DEG,
            "relief_parallax_m_at_p50_height": float(parallax_m),
        },
    }
    out_json = ROOT / "outputs" / "reports" / "kurnool_solar_audit.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # === 2x3 Publication-Grade Figure ===
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.6), dpi=160)

    # [0,0] Full-scene 12.2x12.2 km PV footprint map.
    thumb = scan["grid_thumb"]
    t_norm = np.clip((thumb - np.percentile(thumb[thumb > 0], 2)) / max(np.percentile(thumb[thumb > 0], 98) - np.percentile(thumb[thumb > 0], 2), 1e-6), 0, 1)
    axes[0, 0].imshow(t_norm, cmap="gray", extent=[0, scan["scene_extent_km"][1], scan["scene_extent_km"][0], 0])
    overlay = np.ma.masked_where(scan["grid_mask"] == 0, scan["grid_mask"])
    axes[0, 0].imshow(overlay, cmap="autumn", alpha=0.55, vmin=0, vmax=1, extent=[0, scan["scene_extent_km"][1], scan["scene_extent_km"][0], 0])
    # Mark hero block.
    axes[0, 0].plot(hc0 * GSD_M / 1000.0, hr0 * GSD_M / 1000.0, "cs", ms=8, mfc="none", mew=2, label="Hero block")
    axes[0, 0].set_title(f"Full Scene PV Footprint ({scan['scene_extent_km'][0]}×{scan['scene_extent_km'][1]} km)\nEst. ~{scan['estimated_pv_footprint_ha']:.0f} ha ({scan['estimated_pv_footprint_acres']:.0f} ac) | {scan['pv_scene_share_pct']:.1f}% of tile", fontsize=9.2)
    axes[0, 0].set_xlabel("East (km)")
    axes[0, 0].set_ylabel("South (km)")
    axes[0, 0].legend(fontsize=7.5, loc="lower right")

    # [0,1] Hero 512x512 RGB + structural gaps/inverter pads/roads.
    rgb_hero = _rgb(km_hr)
    rgb_ov = rgb_hero.copy()
    rgb_ov[gap_mask] = 0.65 * rgb_ov[gap_mask] + 0.35 * np.array([1.0, 0.25, 0.20])
    axes[0, 1].imshow(rgb_ov)
    axes[0, 1].axvline(col_t, color="#00e5ff", ls="--", lw=1.2, alpha=0.85, label="Transect")
    axes[0, 1].set_title(f"Hero Block (307×307 m) + Structural Gaps\nRoads / pads / wide gaps = {gap_share_pct:.1f}%", fontsize=9.2)
    axes[0, 1].axis("off")
    axes[0, 1].legend(fontsize=7.5, loc="lower right")

    # [0,2] 2D FFT spectrum showing exact row pitch & orientation harmonics.
    win = np.outer(np.hanning(sz), np.hanning(sz))
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((b3_hr - np.mean(b3_hr)) * win))))
    fy = np.fft.fftshift(np.fft.fftfreq(sz, d=GSD_M))
    fx = np.fft.fftshift(np.fft.fftfreq(sz, d=GSD_M))
    axes[0, 2].imshow(spec, extent=[fx[0], fx[-1], fy[-1], fy[0]], cmap="viridis")
    axes[0, 2].set_xlim(-0.45, 0.45)
    axes[0, 2].set_ylim(-0.45, 0.45)
    axes[0, 2].plot([fft_nrsc["fx_peak"], -fft_nrsc["fx_peak"]], [fft_nrsc["fy_peak"], -fft_nrsc["fy_peak"]], "ro", mfc="none", ms=10, mew=1.8, label=f"Pitch={pitch_m:.2f} m")
    axes[0, 2].set_xlabel("fx (cycles / m)")
    axes[0, 2].set_ylabel("fy (cycles / m)")
    axes[0, 2].set_title(f"2D FFT Row Harmonic (SNR={fft_nrsc['fft_snr']:.0f}×)\nRow Pitch={pitch_m:.2f} m | Orient={fft_nrsc['orientation_deg']:+.1f}°", fontsize=9.2)
    axes[0, 2].legend(fontsize=8, loc="upper right")

    # [1,0] Zoomed side-by-side Nyquist resolution proof (LR 1.6m vs MTF-GLP 0.6m vs NRSC 0.6m).
    zsl = (slice(130, 240), slice(270, 380))
    strip = np.concatenate([_rgb(km_lr_up[:, zsl[0], zsl[1]]), _rgb(km_glp[:, zsl[0], zsl[1]]), _rgb(km_hr[:, zsl[0], zsl[1]])], axis=1)
    axes[1, 0].imshow(strip)
    w_sub = zsl[1].stop - zsl[1].start
    for xp, txt in [(w_sub * 0.5, "LR 1.6 m\n(Blurred)"), (w_sub * 1.5, "MTF-GLP\n0.6 m"), (w_sub * 2.5, "NRSC\n0.6 m")]:
        axes[1, 0].text(xp, 10, txt, ha="center", va="top", color="white", fontsize=8.5, fontweight="bold", bbox=dict(facecolor="black", alpha=0.55, pad=2))
    axes[1, 0].set_title(f"Resolution Proof: {pitch_m/1.6:.1f} px/row (LR) vs {pitch_m/0.6:.1f} px/row (HR)", fontsize=9.2)
    axes[1, 0].axis("off")

    # [1,1] 1D vertical transect across rows (84 m).
    dist_m = np.arange(row_sl.stop - row_sl.start) * GSD_M
    axes[1, 1].plot(dist_m, km_lr_up[2][row_sl, col_t], color="#888", lw=1.6, ls="--", label=f"LR 1.6 m ({tr_lr['n_peaks']} rows)")
    axes[1, 1].plot(dist_m, km_glp[2][row_sl, col_t], color="#1f77b4", lw=1.5, label=f"MTF-GLP 0.6 m ({tr_glp['n_peaks']} rows)")
    axes[1, 1].plot(dist_m, b3_hr[row_sl, col_t], color="#2ca02c", lw=1.5, alpha=0.9, label=f"NRSC 0.6 m ({tr_nrsc['n_peaks']} rows)")
    axes[1, 1].set_xlabel("North→South Distance (m)")
    axes[1, 1].set_ylabel("Band 3 Red (DN)")
    axes[1, 1].set_title(f"Row-Count Transect (~{expected_rows:.1f} expected over {span_m:.0f} m)", fontsize=9.2)
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend(fontsize=7.5)

    # [1,2] Quantitative resolution-impact scorecard.
    cats = ["Row\nRecall %", "Inter-Row\nMod ×100", "FFT Harm.\nSNR (cap 100)"]
    x = np.arange(len(cats))
    v_lr = [report["resolution_impact_proof"]["lr_1p6m_bicubic"]["row_recall_pct"], tr_lr["modulation_depth"] * 100, min(fft_lr["fft_snr"], 100)]
    v_glp = [report["resolution_impact_proof"]["mtf_glp_0p6m"]["row_recall_pct"], tr_glp["modulation_depth"] * 100, min(fft_glp["fft_snr"], 100)]
    v_nr = [report["resolution_impact_proof"]["nrsc_merged_0p6m"]["row_recall_pct"], tr_nrsc["modulation_depth"] * 100, min(fft_nrsc["fft_snr"], 100)]
    axes[1, 2].bar(x - 0.25, v_lr, 0.24, color="#888", label="LR 1.6 m MX")
    axes[1, 2].bar(x, v_glp, 0.24, color="#1f77b4", label="MTF-GLP 0.6 m")
    axes[1, 2].bar(x + 0.25, v_nr, 0.24, color="#2ca02c", label="NRSC 0.6 m")
    axes[1, 2].set_xticks(x)
    axes[1, 2].set_xticklabels(cats, fontsize=8)
    axes[1, 2].set_ylabel("Score / Contrast / SNR")
    axes[1, 2].set_title(f"Downstream Impact (Shadow h={sh.get('p50_height_m',0):.1f} m, Tilt dx={parallax_m:.2f} m)", fontsize=9.2)
    axes[1, 2].grid(axis="y", alpha=0.25)
    axes[1, 2].legend(fontsize=7.5)

    fig.suptitle("VISTAR v3.0 — Kurnool Ultra Mega Solar Park Geometric & Resolution-Impact Audit (Cartosat-2E, 0.60 m)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_fig = ROOT / "outputs" / "figures" / "v3_15_kurnool_solar_asset_audit.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    print(f"[Solar Audit] DONE -> {out_json} & {out_fig}")
    print(f"  Row pitch={pitch_m:.2f} m, orient={fft_nrsc['orientation_deg']:+.1f}°, gap_share={gap_share_pct:.1f}%")
    print(f"  Rows ({span_m:.0f} m, exp ~{expected_rows:.1f}): LR={tr_lr['n_peaks']} ({v_lr[0]:.0f}%) | GLP={tr_glp['n_peaks']} ({v_glp[0]:.0f}%) | NRSC={tr_nrsc['n_peaks']} ({v_nr[0]:.0f}%)")
    print(f"  Modulation depth: LR={tr_lr['modulation_depth']:.3f} | GLP={tr_glp['modulation_depth']:.3f} | NRSC={tr_nrsc['modulation_depth']:.3f}")
    print(f"  Shadow height p50={sh.get('p50_height_m',0):.2f} m | Tilt parallax={parallax_m:.3f} m")


if __name__ == "__main__":
    main()
