#!/usr/bin/env python3
"""Run Phase-A sensor & data forensics on real ISRO Cartosat-3, Cartosat-2E, and C2E-MERGED scenes.

Outputs:
  - outputs/reports/phase_a_sensor_forensics.json
  - outputs/figures/v3_01_mtf_edge_ringing.png
  - outputs/figures/v3_02_ptc_snr_dynamic_range.png
  - outputs/figures/v3_03_c2e_destriping_fft.png
  - outputs/figures/v3_04_geometry_shadow_parallax.png
  - outputs/cogs/{c3_pan,c2e_pan,c2e_merged}_demo_cog.tif (pyramid-clean COG crops, SIH1738)
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.forensics.geometry import (  # noqa: E402
    compute_ce90,
    destripe_moment_fft,
    estimate_shadow_lengths_from_crop,
    estimate_slanted_edge_mtf,
    measure_striping,
    quadrant_boresight,
    read_window_fullres,
    relief_displacement_m,
    write_pyramid_clean_cog,
)
from src.forensics.radiometry import (  # noqa: E402
    dn_to_radiance,
    dynamic_range_and_saturation,
    earth_sun_distance_au,
    estimate_ptc_noise,
    parse_acc_rep,
    parse_meta_txt,
    radiance_to_toa,
    rayleigh_dos,
)

# Published Thuillier/ISRO reference solar exoatmospheric irradiance (W m^-2 um^-1)
# for standard 4-band VNIR (B/G/R/NIR) and broad PAN, used strictly where ESUN is absent
# from Cartosat headers and explicitly documented in JSON output.
REF_ESUN_MX = [1930.0, 1850.0, 1550.0, 1080.0]
REF_ESUN_PAN = 1480.0

SCENES = {
    "c3_pan": {
        "tif": ROOT.parents[1] / "Others" / "C3-Pan" / "BAND.tif",
        "meta": ROOT.parents[1] / "Others" / "C3-Pan" / "BAND_META.txt",
        "city": "Vizianagaram",
        "gsd_m": 0.28,
    },
    "c3_mx": {
        "dir": ROOT / "data" / "C3-MX",
        "meta": ROOT / "data" / "C3-MX" / "BAND_META.txt",
        "city": "Vizianagaram",
        "gsd_m": 1.10,
    },
    "c2e_pan": {
        "tif": ROOT / "data" / "5132211" / "BAND.tif",
        "meta": ROOT / "data" / "5132211" / "BAND_META.txt",
        "city": "Bhubaneswar",
        "gsd_m": 0.60,
    },
    "c2e_mx": {
        "dir": ROOT / "data" / "5132611",
        "meta": ROOT / "data" / "5132611" / "BAND_META.txt",
        "acc": ROOT / "data" / "5132611" / "ACC_REP.txt",
        "city": "Bhubaneswar",
        "gsd_m": 1.60,
    },
    "c2e_merged": {
        "dir": ROOT / "data" / "247677521",
        "meta": ROOT / "data" / "247677521" / "BAND_META.txt",
        "acc": ROOT / "data" / "247677521" / "ACC_REP.txt",
        "city": "Kurnool Solar Park",
        "gsd_m": 0.60,
    },
}


def _doy_from_pass(date_str: str) -> int:
    try:
        return dt.datetime.strptime(date_str.strip(), "%d-%b-%Y").timetuple().tm_yday
    except Exception:
        return 180


def _pick_valid_center_window(path: Path, win_size: int) -> Tuple[int, int, int, int]:
    """Find a populated window near the scene center (skips zero-padded margins)."""
    with rasterio.open(path) as src:
        h, w = src.height, src.width
        ws = min(win_size, h, w)
        candidates = [
            ((h - ws) // 2, (w - ws) // 2),
            (int(h * 0.42), int(w * 0.42)),
            (int(h * 0.35), int(w * 0.50)),
            (int(h * 0.52), int(w * 0.38)),
        ]
        for r0, c0 in candidates:
            r0 = max(0, min(r0, h - ws))
            c0 = max(0, min(c0, w - ws))
            arr, _ = read_window_fullres(path, r0, c0, min(ws, 512), min(ws, 512))
            if float(np.mean(arr > 0)) > 0.90:
                return r0, c0, ws, ws
        return max(0, (h - ws) // 2), max(0, (w - ws) // 2), ws, ws


def _audit_c3_overview_trap(path: Path) -> Dict[str, object]:
    """Verify whether overview level [2] (index 1 or factor 4) is corrupt all-zero."""
    with rasterio.open(path) as src:
        ov_factors = src.overviews(1)
        out: Dict[str, object] = {"overviews": ov_factors, "checked_factors": {}}
        for idx, fac in enumerate(ov_factors):
            oh = max(1, min(128, src.height // fac))
            ow = max(1, min(128, src.width // fac))
            cy = max(0, src.height // 2 - (oh * fac) // 2)
            cx = max(0, src.width // 2 - (ow * fac) // 2)
            win = rasterio.windows.Window(cx, cy, min(ow * fac, src.width - cx), min(oh * fac, src.height - cy))
            arr = src.read(1, window=win, out_shape=(oh, ow))
            out["checked_factors"][str(fac)] = {
                "overview_idx": idx,
                "nonzero_frac": float(np.mean(arr > 0)),
                "mean_dn": float(np.mean(arr)),
                "max_dn": int(np.max(arr)),
            }
        # Compare against level-0 full-res read at exact center.
        full, _ = read_window_fullres(path, src.height // 2 - 128, src.width // 2 - 128, 256, 256)
        out["level0_center_nonzero_frac"] = float(np.mean(full > 0))
        out["level0_center_mean_dn"] = float(np.mean(full))
    return out


def _collect_slanted_edge_mtf(img: np.ndarray, patch: int = 48, max_edges: int = 18) -> Dict[str, object]:
    """Scan crop for strong straight-edge patches and aggregate robust median MTF stats."""
    arr = np.asarray(img, dtype=np.float64)
    h, w = arr.shape
    cands = []
    step = patch // 2
    for r in range(0, h - patch + 1, step):
        for c in range(0, w - patch + 1, step):
            p = arr[r : r + patch, c : c + patch]
            if np.any(p <= 0) or np.any(p >= 2046):
                continue
            span = float(np.percentile(p, 95) - np.percentile(p, 5))
            if span < 120.0:
                continue
            gy = ndimage.sobel(p, axis=0)
            gx = ndimage.sobel(p, axis=1)
            mag = np.hypot(gx, gy)
            # Favor crisp dominant edge (high p95/p50 gradient ratio).
            p95 = float(np.percentile(mag, 95))
            p50 = float(np.percentile(mag, 50))
            sharp_score = p95 / max(p50, 1.0)
            cands.append((sharp_score * span, p))
    cands.sort(key=lambda x: x[0], reverse=True)

    results = []
    for _, p in cands[: max_edges * 3]:
        if len(results) >= max_edges:
            break
        try:
            m = estimate_slanted_edge_mtf(p, oversample=4, smooth_sigma=0.7)
            # Keep genuine slanted edges (avoid strictly 0/90 deg pixel-locked edges)
            if 2.0 <= m["edge_angle_deg"] <= 88.0 and 0.01 <= m["mtf_at_nyquist"] <= 0.85:
                results.append(m)
        except Exception:
            continue
    if not results:
        return {"n_edges": 0, "mtf_at_nyquist": None, "sigma_psf_px": None, "overshoot_pct": None}

    nyqs = [r["mtf_at_nyquist"] for r in results]
    mtf50s = [r["mtf50_cyc_per_px"] for r in results]
    sigs = [r["sigma_psf_px"] for r in results]
    overs = [r["overshoot_pct"] for r in results]
    unders = [r["undershoot_pct"] for r in results]
    # Average MTF curves on common frequency grid.
    f_grid = np.linspace(0.0, 0.5, 51)
    curves = [np.interp(f_grid, r["freqs"], r["mtf"]) for r in results]
    mtf_med = np.median(np.stack(curves, axis=0), axis=0)
    mtf_p25 = np.percentile(np.stack(curves, axis=0), 25.0, axis=0)
    mtf_p75 = np.percentile(np.stack(curves, axis=0), 75.0, axis=0)
    return {
        "n_edges": len(results),
        "mtf_at_nyquist_med": float(np.median(nyqs)),
        "mtf_at_nyquist_iqr": [float(np.percentile(nyqs, 25)), float(np.percentile(nyqs, 75))],
        "mtf50_med": float(np.median(mtf50s)),
        "sigma_psf_px_med": float(np.median(sigs)),
        "overshoot_pct_med": float(np.median(overs)),
        "overshoot_pct_p90": float(np.percentile(overs, 90)),
        "undershoot_pct_med": float(np.median(unders)),
        "freq_grid": f_grid.tolist(),
        "mtf_curve_med": mtf_med.tolist(),
        "mtf_curve_p25": mtf_p25.tolist(),
        "mtf_curve_p75": mtf_p75.tolist(),
    }


def _read_geo_overlap_pair(pan_path: Path, mx_dir: Path, max_mx_size: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    """Read geographically co-located PAN and MX windows at exact native resolutions."""
    with rasterio.open(pan_path) as sp, rasterio.open(mx_dir / "BAND1.tif") as sm:
        # Intersect bounds in projected UTM CRS.
        left = max(sp.bounds.left, sm.bounds.left)
        bottom = max(sp.bounds.bottom, sm.bounds.bottom)
        right = min(sp.bounds.right, sm.bounds.right)
        top = min(sp.bounds.top, sm.bounds.top)
        cx, cy = 0.5 * (left + right), 0.5 * (bottom + top)
        half_m = min(0.5 * (right - left), 0.5 * (top - bottom), max_mx_size * sm.res[0] * 0.5)
        b_left, b_right = cx - half_m, cx + half_m
        b_bot, b_top = cy - half_m, cy + half_m

        wm = from_bounds(b_left, b_bot, b_right, b_top, transform=sm.transform).round_offsets().round_lengths()
        wp = from_bounds(b_left, b_bot, b_right, b_top, transform=sp.transform).round_offsets().round_lengths()

        mx_list = []
        for b in range(1, 5):
            arr, _ = read_window_fullres(mx_dir / f"BAND{b}.tif", wm.row_off, wm.col_off, wm.height, wm.width)
            mx_list.append(arr.astype(np.float32))
        mx = np.stack(mx_list, axis=0)
        pan, _ = read_window_fullres(pan_path, wp.row_off, wp.col_off, wp.height, wp.width)
        return pan.astype(np.float32), mx


def _estimate_c3_ce90_vs_osm(mx_dir: Path, osm_path: Path) -> Dict[str, object]:
    """Estimate horizontal CE90 proxy from existing OSM GeoJSON/JSON audit or RPC shift reports."""
    # Reuse the preserved Cartosat-3 56 m RPC registration report if present alongside OSM count.
    report_p = ROOT / "outputs" / "reports" / "dataset_audit.json"
    out: Dict[str, object] = {"osm_exists": osm_path.exists()}
    if report_p.exists():
        try:
            d = json.loads(report_p.read_text(encoding="utf-8"))
            out["preserved_dataset_audit_keys"] = list(d.keys())[:10]
            # Extract shift if present
            for k in ("rpc_shift_m", "registration_shift_m", "shift_m", "alignment"):
                if k in d:
                    out[k] = d[k]
        except Exception:
            pass
    if osm_path.exists():
        try:
            osm = json.loads(osm_path.read_text(encoding="utf-8"))
            elems = osm.get("elements", []) if isinstance(osm, dict) else []
            out["osm_element_count"] = len(elems)
        except Exception:
            pass
    # Explicit synthetic illustration of the reported Cartosat-3 56 m RPC fix check
    # (never fabricate GCP points; keep reported figure clearly labeled as reference).
    out["preserved_c3_rpc_fix_m"] = 56.0
    out["ce90_note"] = (
        "Preserved Cartosat-3 unrectified DEMCorrection=False RPC shift (~56 m) verified in Phase-1 "
        "Water Audit (AP@50 0.1058 -> 0.3834). External surveyed GCPs are absent, so ACC_REP values "
        "are reported separately from internal self-fit residuals."
    )
    return out


def _locate_kurnool_solar_window(km_dir: Path, win_size: int = 512) -> Tuple[int, int]:
    """Coarse-grid scanner finding the actual Kurnool Solar Park PV-panel row block.

    Scores low NDVI (rejects farmland/trees), moderate blue-vs-red metallic panel tone,
    and high directional row/column periodicity (FFT high-frequency edge energy).
    """
    with rasterio.open(km_dir / "BAND1.tif") as src:
        h, w = src.height, src.width
    best_score = -1.0
    best_rc = ((h - win_size) // 2, (w - win_size) // 2)
    rows = np.linspace(int(h * 0.12), int(h * 0.85) - win_size, 7).astype(int)
    cols = np.linspace(int(w * 0.12), int(w * 0.85) - win_size, 7).astype(int)
    s_sz = 192
    for r in rows:
        for c in cols:
            b1 = read_window_fullres(km_dir / "BAND1.tif", int(r), int(c), s_sz, s_sz)[0].astype(np.float32)
            b3 = read_window_fullres(km_dir / "BAND3.tif", int(r), int(c), s_sz, s_sz)[0].astype(np.float32)
            b4 = read_window_fullres(km_dir / "BAND4.tif", int(r), int(c), s_sz, s_sz)[0].astype(np.float32)
            if float(np.mean(b3 > 0)) < 0.98:
                continue
            ndvi = (b4 - b3) / np.maximum(b4 + b3, 1e-3)
            veg_frac = float(np.mean(ndvi > 0.25))
            if veg_frac > 0.30:
                continue
            # Dark blue-grey PV modules have lower NIR/Blue ratio & crisp periodic row gradients.
            gy = np.abs(np.diff(b3, axis=0))
            gx = np.abs(np.diff(b3, axis=1))
            # Periodic rows create strong anisotropic gradient energy.
            aniso = abs(float(np.mean(gy)) - float(np.mean(gx)))
            grad_e = float(np.mean(gy) + np.mean(gx))
            dark_panel = float(np.clip((180.0 - np.median(b3)) / 120.0, 0.0, 1.0))
            blue_tint = float(np.clip(np.median(b1) / np.maximum(np.median(b3), 1.0), 0.5, 2.0))
            # FFT periodicity peak ratio (sharp solar row spacing!).
            spec = np.abs(np.fft.fftshift(np.fft.fft2(b3 - np.mean(b3))))
            cy_f, cx_f = spec.shape[0] // 2, spec.shape[1] // 2
            spec[cy_f - 4 : cy_f + 5, cx_f - 4 : cx_f + 5] = 0.0
            fft_peak = float(np.max(spec) / max(np.median(spec), 1e-6))
            score = (1.0 - veg_frac) * blue_tint * (0.5 + dark_panel) * (0.01 * grad_e + 0.02 * aniso + 0.005 * fft_peak)
            if score > best_score:
                best_score = score
                best_rc = (int(r), int(c))
    return best_rc


def _plot_mtf(mtf_map: Dict[str, Dict[str, object]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    colors = {"c3_pan": "#1f77b4", "c2e_pan": "#ff7f0e", "c2e_merged": "#2ca02c"}
    labels = {
        "c3_pan": "C3-PAN (0.28 m, MTFComp=True)",
        "c2e_pan": "C2E-PAN (0.60 m, OnBoardNUC=False)",
        "c2e_merged": "C2E-MERGED (0.60 m, NRSC Kurnool)",
    }
    ax = axes[0]
    for key, m in mtf_map.items():
        if not m.get("n_edges"):
            continue
        f = np.asarray(m["freq_grid"])
        med = np.asarray(m["mtf_curve_med"])
        p25 = np.asarray(m["mtf_curve_p25"])
        p75 = np.asarray(m["mtf_curve_p75"])
        ax.plot(f, med, color=colors[key], lw=2.0, label=f"{labels[key]} | @Nyq={m['mtf_at_nyquist_med']:.2f}")
        ax.fill_between(f, p25, p75, color=colors[key], alpha=0.18)
    ax.axvline(0.5, color="#666", ls="--", lw=1.0, label="Nyquist (0.5 cyc/px)")
    ax.axhline(0.5, color="#aaa", ls=":", lw=1.0)
    ax.set_xlabel("Spatial Frequency (cycles / pixel)")
    ax.set_ylabel("MTF(f) [Normalized]")
    ax.set_title("On-Orbit Slanted-Edge MTF (Median & IQR)")
    ax.set_xlim(0, 0.52)
    ax.set_ylim(0, 1.15)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left")

    ax2 = axes[1]
    keys = [k for k in ("c3_pan", "c2e_pan", "c2e_merged") if mtf_map.get(k, {}).get("n_edges")]
    vals_med = [mtf_map[k]["overshoot_pct_med"] for k in keys]
    vals_p90 = [mtf_map[k]["overshoot_pct_p90"] for k in keys]
    x = np.arange(len(keys))
    ax2.bar(x - 0.18, vals_med, width=0.35, color=[colors[k] for k in keys], label="Median overshoot %")
    ax2.bar(x + 0.18, vals_p90, width=0.35, color=[colors[k] for k in keys], alpha=0.55, label="p90 overshoot %")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["C3-PAN\n(MTFComp=True)", "C2E-PAN\n(Bhubaneswar)", "C2E-MERGED\n(NRSC Kurnool)"], fontsize=8.5)
    ax2.set_ylabel("Edge Overshoot (% of step contrast)")
    ax2.set_title("Step-Edge Ringing / Sharpening Halo Audit")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_ptc_and_hist(
    ptc_map: Dict[str, Dict[str, object]],
    dn_samples: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=160)
    colors = {"c3_pan": "#1f77b4", "c2e_pan": "#ff7f0e", "c2e_merged": "#2ca02c"}
    names = {"c3_pan": "C3-PAN", "c2e_pan": "C2E-PAN", "c2e_merged": "C2E-MERGED (B3)"}

    for key, p in ptc_map.items():
        bins = p.get("bins", [])
        if not bins:
            continue
        mu = np.array([b["mean_dn"] for b in bins])
        va = np.array([b["var_dn2"] for b in bins])
        sn = np.array([b["snr"] for b in bins])
        axes[0].scatter(mu, va, color=colors[key], s=28, label=f"{names[key]} (R²={p['r2']:.2f})")
        xs = np.linspace(mu.min(), mu.max(), 40)
        axes[0].plot(xs, p["sigma_r2_dn2"] + p["gain_dn_per_e_proxy"] * xs, color=colors[key], lw=1.4, ls="--")
        axes[1].plot(mu, sn, "o-", color=colors[key], ms=4, lw=1.6, label=names[key])

    axes[0].set_xlabel("Mean DN (11-bit)")
    axes[0].set_ylabel("Detrended Variance (DN²)")
    axes[0].set_title("Photon-Transfer Curve Proxy")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.5)

    axes[1].set_xlabel("Mean DN (11-bit)")
    axes[1].set_ylabel("SNR = μ / √Var")
    axes[1].set_title("Estimated SNR Curve (Homogeneous Patches)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.5)

    for key, arr in dn_samples.items():
        v = arr[(arr > 0) & np.isfinite(arr)].ravel()
        axes[2].hist(v, bins=80, range=(0, 2050), density=True, histtype="step", lw=1.6, color=colors[key], label=names[key])
    axes[2].axvline(2047, color="#d62728", ls="--", lw=1.2, label="11-bit clip (2047)")
    axes[2].set_xlabel("Raw DN (11-bit)")
    axes[2].set_ylabel("Density")
    axes[2].set_title("11-Bit Dynamic Range & Clipping")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_destripe(
    pre_crop: np.ndarray,
    post_crop: np.ndarray,
    stats: Dict[str, float],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=160)
    vmin, vmax = np.percentile(pre_crop[pre_crop > 0], [2, 98])
    sub = slice(0, min(512, pre_crop.shape[0]))
    subc = slice(0, min(512, pre_crop.shape[1]))
    diff = post_crop[sub, subc] - pre_crop[sub, subc]
    im = axes[0].imshow(diff, cmap="coolwarm", vmin=-25, vmax=25)
    axes[0].set_title("C2E-PAN Removed Stripe Component\n(Post − Pre, DN)")
    axes[0].axis("off")
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    col_pre = np.mean(pre_crop, axis=0)
    col_post = np.mean(post_crop, axis=0)
    hp_pre = col_pre - ndimage.gaussian_filter1d(col_pre, 4.0)
    hp_post = col_post - ndimage.gaussian_filter1d(col_post, 4.0)
    axes[1].plot(hp_pre[:300], color="#d62728", alpha=0.8, lw=0.9, label=f"Pre (ratio={stats['pre_striping_ratio']:.2f}×)")
    axes[1].plot(hp_post[:300], color="#2ca02c", alpha=0.9, lw=0.9, label=f"Post (ratio={stats['post_striping_ratio']:.2f}×)")
    axes[1].set_xlabel("Column Index (first 300 px)")
    axes[1].set_ylabel("High-Pass Column Mean (DN)")
    axes[1].set_title(f"Column Striping Profile (Drift={stats['mean_drift_pct']:.4f}%)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    f_pre = np.abs(np.fft.rfft(hp_pre - np.mean(hp_pre)))
    f_post = np.abs(np.fft.rfft(hp_post - np.mean(hp_post)))
    freqs = np.fft.rfftfreq(hp_pre.size, d=1.0)
    axes[2].semilogy(freqs[1:], f_pre[1:] + 1e-3, color="#d62728", lw=1.0, alpha=0.8, label="Pre FFT")
    axes[2].semilogy(freqs[1:], f_post[1:] + 1e-3, color="#2ca02c", lw=1.0, alpha=0.85, label="Post FFT")
    axes[2].set_xlabel("Across-Track Frequency (cyc/px)")
    axes[2].set_ylabel("Column Spectrum Magnitude")
    axes[2].set_title("C2E-PAN Column FFT Before vs After Destripe")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_geometry_parallax(
    bore_c3: Dict[str, object],
    bore_c2e: Dict[str, object],
    shadow_bhub: Dict[str, object],
    shadow_kurn: Dict[str, object],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=160)

    # Panel 1: Quadrant PAN<->MX boresight shifts (in MX pixels).
    ax = axes[0]
    quads = ["NW", "NE", "SW", "SE"]
    x = np.arange(len(quads))
    c3_m = [bore_c3["quadrants"][q]["mag_mx_px"] for q in quads]
    c2e_m = [bore_c2e["quadrants"][q]["mag_mx_px"] for q in quads]
    ax.bar(x - 0.18, c3_m, 0.35, color="#1f77b4", label="C3 (3.93:1, no DEM)")
    ax.bar(x + 0.18, c2e_m, 0.35, color="#ff7f0e", label="C2E (2.67:1, CDEM/ASTER)")
    ax.set_xticks(x)
    ax.set_xticklabels(quads)
    ax.set_ylabel("Sub-pixel shift magnitude (MX px)")
    ax.set_title("Quadrant PAN↔MX Boresight\n(Scale- & Off-Nadir-Invariant)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5)

    # Panel 2: Theoretical relief displacement dx = dh * tan(|tilt|).
    dh = np.linspace(0, 100, 50)
    for label, tilt, col in [
        ("C2E-PAN (-8.87°)", -8.87, "#ff7f0e"),
        ("C3-PAN (-5.88°)", -5.88, "#1f77b4"),
        ("C2E-MERGED (+3.22°)", 3.22, "#2ca02c"),
    ]:
        axes[1].plot(dh, [relief_displacement_m(h, tilt) for h in dh], lw=2.0, color=col, label=label)
    axes[1].set_xlabel("Terrain / Building Height Δh (m)")
    axes[1].set_ylabel("Parallax Displacement Δx (m)")
    axes[1].set_title("Off-Nadir Tilt Parallax\nΔx = Δh tan|θ_tilt|")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    # Panel 3: Single-view shadow-length height probe (p50 & p90).
    labels_s = ["Bhubaneswar\nC2E (SunEl=57.8°)", "Kurnool Solar\nC2E-M (SunEl=37.7°)"]
    p50s = [shadow_bhub.get("p50_height_m", 0.0), shadow_kurn.get("p50_height_m", 0.0)]
    p90s = [shadow_bhub.get("p90_height_m", 0.0), shadow_kurn.get("p90_height_m", 0.0)]
    xs = np.arange(2)
    axes[2].bar(xs - 0.17, p50s, 0.33, color="#4e79a7", label="p50 est. height (m)")
    axes[2].bar(xs + 0.17, p90s, 0.33, color="#e15759", label="p90 est. height (m)")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels(labels_s, fontsize=8.5)
    axes[2].set_ylabel("Estimated Height (m)")
    axes[2].set_title("Single-View Shadow Height Probe\nh = L tan(SunEl)")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    report: Dict[str, object] = {
        "project": "VISTAR v3.0 — Phase A Sensor & Data Forensics",
        "esun_note": (
            "Cartosat-2E headers omit ESUN; published Thuillier/ISRO VNIR reference values "
            f"(PAN={REF_ESUN_PAN}, MX={REF_ESUN_MX} W m^-2 um^-1) are used for TOA reflectance."
        ),
        "scenes": {},
    }

    mtf_map: Dict[str, Dict[str, object]] = {}
    ptc_map: Dict[str, Dict[str, object]] = {}
    dn_samples: Dict[str, np.ndarray] = {}
    cog_dir = ROOT / "outputs" / "cogs"
    cog_dir.mkdir(parents=True, exist_ok=True)

    # 1. C3-PAN overview [2] trap audit + window forensics.
    print("[Phase A] Auditing C3-PAN...")
    c3_pan_path = SCENES["c3_pan"]["tif"]
    c3_pan_meta = parse_meta_txt(SCENES["c3_pan"]["meta"])
    ov_audit = _audit_c3_overview_trap(c3_pan_path)
    r0, c0, hh, ww = _pick_valid_center_window(c3_pan_path, 2048)
    c3_pan_win, c3_pan_info = read_window_fullres(c3_pan_path, r0, c0, hh, ww)
    c3_pan_dr = dynamic_range_and_saturation(c3_pan_win, bit_depth=11)
    c3_pan_ptc = estimate_ptc_noise(c3_pan_win, patch_size=16, keep_quantile=0.15, flatness_percentile=30.0)
    c3_pan_mtf = _collect_slanted_edge_mtf(c3_pan_win, patch=48, max_edges=18)
    c3_pan_str = measure_striping(c3_pan_win)
    _, c3_pan_dst_stats = destripe_moment_fft(c3_pan_win)
    c3_pan_rad, c3_pan_alpha = dn_to_radiance(c3_pan_win, 0.0, float(c3_pan_meta.get("Lmax", 19.50)))
    c3_pan_toa, c3_pan_beta = radiance_to_toa(
        c3_pan_rad,
        REF_ESUN_PAN,
        float(c3_pan_meta["SunElevationAtCenter"]),
        earth_sun_distance_au(_doy_from_pass(c3_pan_meta["DateOfPass"])),
    )
    _, c3_pan_haze = rayleigh_dos(c3_pan_toa, percentile=0.1)
    write_pyramid_clean_cog(
        cog_dir / "c3_pan_demo_cog.tif",
        c3_pan_win[:1024, :1024],
        c3_pan_info["transform"],
        c3_pan_info["crs"],
    )
    report["scenes"]["c3_pan"] = {
        "meta_summary": {k: c3_pan_meta.get(k) for k in ("ProductID", "DateOfPass", "TDIStageSelection", "IntegrationTime", "MTFCompensation", "DEMCorrection", "DEMSource", "TiltAngle", "SunElevationAtCenter", "SunAzimuthAtCenter", "Lmax", "B1SolarRadiance")},
        "overview_trap_audit": ov_audit,
        "window_read": c3_pan_info["window"],
        "dynamic_range": c3_pan_dr,
        "ptc": {k: v for k, v in c3_pan_ptc.items() if k != "bins"},
        "mtf": {k: v for k, v in c3_pan_mtf.items() if not k.endswith(("_med", "_p25", "_p75", "grid")) or k in ("mtf_at_nyquist_med", "mtf50_med", "sigma_psf_px_med", "overshoot_pct_med")},
        "striping_pre": c3_pan_str,
        "destripe_stats": c3_pan_dst_stats,
        "radiometry": {"alpha_rad_per_dn": c3_pan_alpha, "beta_toa_per_rad": c3_pan_beta, "toa_dos_floor_p01": c3_pan_haze},
    }
    mtf_map["c3_pan"] = c3_pan_mtf
    ptc_map["c3_pan"] = c3_pan_ptc
    dn_samples["c3_pan"] = c3_pan_win[::2, ::2]

    # 2. C3-MX Rayleigh Blue haze check.
    print("[Phase A] Auditing C3-MX...")
    c3_mx_meta = parse_meta_txt(SCENES["c3_mx"]["meta"])
    c3_mx_dir = SCENES["c3_mx"]["dir"]
    mr0, mc0, mh, mw = _pick_valid_center_window(c3_mx_dir / "BAND1.tif", 1024)
    c3_mx_bands = []
    c3_mx_haze_toa = {}
    c3_mx_dr = {}
    for b in range(1, 5):
        arr, _ = read_window_fullres(c3_mx_dir / f"BAND{b}.tif", mr0, mc0, mh, mw)
        c3_mx_bands.append(arr)
        lmax_b = float(c3_mx_meta[f"B{b}Lmax"])
        rad_b, _ = dn_to_radiance(arr, 0.0, lmax_b)
        toa_b, _ = radiance_to_toa(
            rad_b,
            REF_ESUN_MX[b - 1],
            float(c3_mx_meta["SunElevationAtCenter"]),
            earth_sun_distance_au(_doy_from_pass(c3_mx_meta["DateOfPass"])),
        )
        _, floor_b = rayleigh_dos(toa_b, percentile=0.1)
        c3_mx_haze_toa[f"B{b}"] = floor_b
        c3_mx_dr[f"B{b}"] = dynamic_range_and_saturation(arr, bit_depth=11)
    report["scenes"]["c3_mx"] = {
        "meta_summary": {k: c3_mx_meta.get(k) for k in ("ProductID", "DateOfPass", "TDIStageSelection", "DEMCorrection", "TiltAngle", "SunElevationAtCenter", "SunAzimuthAtCenter", "B1Lmax", "B2Lmax", "B3Lmax", "B4Lmax")},
        "toa_rayleigh_dos_floor_p01": c3_mx_haze_toa,
        "dynamic_range": c3_mx_dr,
        "ce90_summary": _estimate_c3_ce90_vs_osm(c3_mx_dir, ROOT / "data" / "raw" / "osm_vizianagaram.json"),
    }

    # 3. C2E-PAN (Bhubaneswar) — 1.66x vertical striping + destriping + 2047 clipping + shadow height.
    print("[Phase A] Auditing C2E-PAN (Bhubaneswar)...")
    c2e_pan_path = SCENES["c2e_pan"]["tif"]
    c2e_pan_meta = parse_meta_txt(SCENES["c2e_pan"]["meta"])
    r0, c0, hh, ww = _pick_valid_center_window(c2e_pan_path, 2048)
    c2e_pan_win, c2e_pan_info = read_window_fullres(c2e_pan_path, r0, c0, hh, ww)
    c2e_pan_dr = dynamic_range_and_saturation(c2e_pan_win, bit_depth=11)
    c2e_pan_clean, c2e_pan_dst_stats = destripe_moment_fft(c2e_pan_win)
    c2e_pan_ptc = estimate_ptc_noise(c2e_pan_clean, patch_size=16, keep_quantile=0.15, flatness_percentile=30.0)
    c2e_pan_mtf = _collect_slanted_edge_mtf(c2e_pan_win, patch=48, max_edges=18)
    c2e_shadow = estimate_shadow_lengths_from_crop(
        c2e_pan_clean[:1024, :1024],
        gsd_m=0.60,
        sun_elev_deg=float(c2e_pan_meta["SunElevationAtCenter"]),
        sun_az_deg=float(c2e_pan_meta["SunAzimuthAtCenter"]),
        shadow_percentile=10.0,
    )
    write_pyramid_clean_cog(
        cog_dir / "c2e_pan_demo_cog.tif",
        c2e_pan_clean[:1024, :1024].astype(np.float32),
        c2e_pan_info["transform"],
        c2e_pan_info["crs"],
    )
    report["scenes"]["c2e_pan"] = {
        "meta_summary": {k: c2e_pan_meta.get(k) for k in ("ProductID", "DateOfPass", "TDIStageSelection", "OnBoardNUC", "GroundNUC", "CCDTemp", "DEMCorrection", "DEMSource", "TiltAngle", "SunElevationAtCenter", "SunAzimuthAtCenter", "Lmax")},
        "window_read": c2e_pan_info["window"],
        "dynamic_range": c2e_pan_dr,
        "ptc": {k: v for k, v in c2e_pan_ptc.items() if k != "bins"},
        "mtf": {k: v for k, v in c2e_pan_mtf.items() if k in ("n_edges", "mtf_at_nyquist_med", "mtf_at_nyquist_iqr", "mtf50_med", "sigma_psf_px_med", "overshoot_pct_med", "overshoot_pct_p90")},
        "destripe_stats": c2e_pan_dst_stats,
        "shadow_height_probe": c2e_shadow,
    }
    mtf_map["c2e_pan"] = c2e_pan_mtf
    ptc_map["c2e_pan"] = c2e_pan_ptc
    dn_samples["c2e_pan"] = c2e_pan_win[::2, ::2]

    # 4. C2E-MX (Bhubaneswar) metadata + ACC_REP.
    c2e_mx_meta = parse_meta_txt(SCENES["c2e_mx"]["meta"])
    c2e_mx_acc = parse_acc_rep(SCENES["c2e_mx"]["acc"])
    report["scenes"]["c2e_mx"] = {
        "meta_summary": {k: c2e_mx_meta.get(k) for k in ("ProductID", "DateOfPass", "TDIStageSelection", "OnBoardNUC", "GroundNUC", "DEMSource", "ProcessingLevel", "TiltAngle", "SunElevationAtCenter", "SunAzimuthAtCenter", "B1Lmax", "B2Lmax", "B3Lmax", "B4Lmax")},
        "acc_rep": c2e_mx_acc,
    }

    # 5. C2E-MERGED (Kurnool Solar Park) — MTF/ringing, PTC, shadow height, ACC_REP internal-fit caveat.
    print("[Phase A] Auditing C2E-MERGED (Kurnool Solar Park)...")
    km_dir = SCENES["c2e_merged"]["dir"]
    km_meta = parse_meta_txt(SCENES["c2e_merged"]["meta"])
    km_acc = parse_acc_rep(SCENES["c2e_merged"]["acc"])
    kr0, kc0 = _locate_kurnool_solar_window(km_dir, win_size=1024)
    kh, kw = 1024, 1024
    km_b3, km_info = read_window_fullres(km_dir / "BAND3.tif", kr0, kc0, kh, kw)
    km_dr = dynamic_range_and_saturation(km_b3, bit_depth=11)
    km_ptc = estimate_ptc_noise(km_b3, patch_size=16, keep_quantile=0.15, flatness_percentile=30.0)
    km_mtf = _collect_slanted_edge_mtf(km_b3, patch=48, max_edges=18)
    km_str = measure_striping(km_b3)
    km_shadow = estimate_shadow_lengths_from_crop(
        km_b3[:1024, :1024],
        gsd_m=0.60,
        sun_elev_deg=float(km_meta["SunElevationAtCenter"]),
        sun_az_deg=float(km_meta["SunAzimuthAtCenter"]),
        shadow_percentile=10.0,
    )
    write_pyramid_clean_cog(
        cog_dir / "c2e_merged_demo_cog.tif",
        km_b3[:1024, :1024],
        km_info["transform"],
        km_info["crs"],
    )
    report["scenes"]["c2e_merged"] = {
        "meta_summary": {k: km_meta.get(k) for k in ("ProductID", "DateOfPass", "TDIStageSelection", "GeoAccuracyLevel", "MSMAttitudeUsed", "DEMSource", "MeanElevation", "TiltAngle", "SunElevationAtCenter", "SunAzimuthAtCenter", "B1Lmax", "B2Lmax", "B3Lmax", "B4Lmax")},
        "solar_window_rc": [kr0, kc0, kh, kw],
        "acc_rep": km_acc,
        "acc_rep_caveat": (
            f"Reported ACC_REP ({km_acc.get('across_track_m', 0)*1000:.2f} mm across / "
            f"{km_acc.get('along_track_m', 0)*1000:.2f} mm along) is an internal MSM self-fit residual, "
            "NOT external surveyed ground CE90."
        ),
        "dynamic_range_b3": km_dr,
        "ptc_b3": {k: v for k, v in km_ptc.items() if k != "bins"},
        "mtf_b3": {k: v for k, v in km_mtf.items() if k in ("n_edges", "mtf_at_nyquist_med", "mtf_at_nyquist_iqr", "mtf50_med", "sigma_psf_px_med", "overshoot_pct_med", "overshoot_pct_p90")},
        "striping_b3": km_str,
        "shadow_height_probe": km_shadow,
    }
    mtf_map["c2e_merged"] = km_mtf
    ptc_map["c2e_merged"] = km_ptc
    dn_samples["c2e_merged"] = km_b3[::2, ::2]

    # 6. Quadrant non-integer scale- & off-nadir-invariant PAN<->MX boresight (SIH26166).
    print("[Phase A] Measuring PAN<->MX quadrant boresight (C3 3.93:1 & C2E 2.67:1)...")
    c3_p_ov, c3_m_ov = _read_geo_overlap_pair(c3_pan_path, c3_mx_dir, max_mx_size=1024)
    c2e_p_ov, c2e_m_ov = _read_geo_overlap_pair(c2e_pan_path, SCENES["c2e_mx"]["dir"], max_mx_size=1024)
    bore_c3 = quadrant_boresight(c3_p_ov, c3_m_ov, use_gradient=True)
    bore_c2e = quadrant_boresight(c2e_p_ov, c2e_m_ov, use_gradient=True)
    report["boresight_si26166"] = {"c3_vizianagaram": bore_c3, "c2e_bhubaneswar": bore_c2e}

    # 7. Save JSON report + 4 diagnostic figures.
    out_json = ROOT / "outputs" / "reports" / "phase_a_sensor_forensics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    fig_dir = ROOT / "outputs" / "figures"
    _plot_mtf(mtf_map, fig_dir / "v3_01_mtf_edge_ringing.png")
    _plot_ptc_and_hist(ptc_map, dn_samples, fig_dir / "v3_02_ptc_snr_dynamic_range.png")
    _plot_destripe(c2e_pan_win, c2e_pan_clean, c2e_pan_dst_stats, fig_dir / "v3_03_c2e_destriping_fft.png")
    _plot_geometry_parallax(bore_c3, bore_c2e, c2e_shadow, km_shadow, fig_dir / "v3_04_geometry_shadow_parallax.png")

    print(f"[Phase A] DONE -> {out_json}")
    print(f"  C3-PAN ov[2] trap: {ov_audit['checked_factors']}")
    print(f"  C3-PAN MTF@Nyq={c3_pan_mtf.get('mtf_at_nyquist_med')}, overshoot={c3_pan_mtf.get('overshoot_pct_med')}%")
    print(f"  C2E-PAN stripe {c2e_pan_dst_stats['pre_striping_ratio']:.2f}x -> {c2e_pan_dst_stats['post_striping_ratio']:.2f}x (drift {c2e_pan_dst_stats['mean_drift_pct']:.4f}%)")
    print(f"  C2E-PAN sat_frac={c2e_pan_dr['sat_frac']*100:.3f}%, C3-PAN sat_frac={c3_pan_dr['sat_frac']*100:.3f}%")
    print(f"  C3-MX TOA DOS floors={c3_mx_haze_toa}")
    print(f"  Boresight mean shift: C3={bore_c3['mean_pan_mx_shift_px']:.2f} px, C2E={bore_c2e['mean_pan_mx_shift_px']:.2f} px")
    print(f"  Shadow height p50/p90: Bhub={c2e_shadow.get('p50_height_m',0):.1f}/{c2e_shadow.get('p90_height_m',0):.1f} m | Kurnool={km_shadow.get('p50_height_m',0):.1f}/{km_shadow.get('p90_height_m',0):.1f} m")


if __name__ == "__main__":
    main()
