#!/usr/bin/env python3
"""Run Phase-B physics-constrained pansharpening, zero-shot C2E->C3 transfer,
NRSC C2E-MERGED Kurnool QNR/BIQA comparison, and ONNX CPU export.

Outputs:
  - outputs/reports/phase_b_pansharpen_eval.json
  - outputs/models/vistar_v3_unrolled_fp32.onnx
  - outputs/figures/v3_05_fusion_comparison_and_ablation.png
  - outputs/figures/v3_06_kurnool_solar_biqa.png
"""

from __future__ import annotations

import datetime as dt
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from rasterio.windows import from_bounds
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.forensics.geometry import (  # noqa: E402
    destripe_moment_fft,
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
    scale_ptc_variance,
)
from src.fusion.classical import (  # noqa: E402
    blind_iqa_physics,
    compute_patch_reliability_flags,
    downsample_with_mtf,
    evaluate_wald_metrics,
    fit_pan_spectral_weights,
    pansharpen_bdsd,
    pansharpen_brovey,
    pansharpen_gram_schmidt,
    pansharpen_mtf_glp,
    qnr_index,
    upsample_bicubic,
    wald_downsample,
)
from src.fusion.neural import (  # noqa: E402
    SeparableMTFDownsampler,
    UnrolledBayesianFusionNet,
    UnweightedResidualNet,
    build_inv_var_weights,
    decompose_forward_vs_nullspace,
    export_onnx_and_bench,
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


def _doy(date_str: str) -> int:
    try:
        return dt.datetime.strptime(date_str.strip(), "%d-%b-%Y").timetuple().tm_yday
    except Exception:
        return 180


def _read_aligned_geo_crop(pan_path: Path, mx_dir: Path, mx_size: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    """Read co-located PAN & MX full-res windows over scene overlap center."""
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
    # Apply global sub-pixel gradient boresight correction (register MX onto PAN grid).
    pan_lr = resample_center_aligned(pan, mx.shape[1:])
    dy, dx, _ = estimate_subpixel_shift(pan_lr, mx[2], use_gradient=True)
    if abs(dy) < 12.0 and abs(dx) < 12.0:
        mx = np.stack([ndimage.shift(mx[b], (dy, dx), order=1, mode="nearest") for b in range(4)], axis=0).astype(np.float32)
    return pan, mx


def _to_toa_cube(
    pan_dn: np.ndarray,
    mx_dn: np.ndarray,
    pan_meta: Dict[str, str],
    mx_meta: Dict[str, str],
    apply_dos: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[float], float]:
    """Convert DN pair to TOA reflectance (+ optional Rayleigh DOS) and return per-band gains."""
    d_au = earth_sun_distance_au(_doy(mx_meta["DateOfPass"]))
    sun_el = float(mx_meta["SunElevationAtCenter"])
    p_rad, p_a = dn_to_radiance(pan_dn, 0.0, float(pan_meta["Lmax"]), nodata=None)
    p_toa, p_b = radiance_to_toa(p_rad, REF_ESUN_PAN, sun_el, d_au)
    p_gain = p_a * p_b
    mx_toa = []
    mx_gains = []
    for b in range(4):
        lmax = float(mx_meta[f"B{b + 1}Lmax"])
        r_b, a_b = dn_to_radiance(mx_dn[b], 0.0, lmax, nodata=None)
        t_b, b_b = radiance_to_toa(r_b, REF_ESUN_MX[b], sun_el, d_au)
        if apply_dos:
            t_b, _ = rayleigh_dos(t_b, percentile=0.1)
        mx_toa.append(np.clip(t_b, 0.0, 1.5))
        mx_gains.append(a_b * b_b)
    if apply_dos:
        p_toa, _ = rayleigh_dos(p_toa, percentile=0.1)
    return np.clip(p_toa, 0.0, 1.5).astype(np.float32), np.stack(mx_toa, axis=0).astype(np.float32), mx_gains, p_gain


def _tile_wald_patches(
    mx_full: np.ndarray,
    pan_full: np.ndarray,
    sigma_psf: float,
    gt_size: int = 96,
    stride: int = 96,
    sat_mask_pan_full: np.ndarray | None = None,
) -> List[Dict[str, np.ndarray]]:
    """Create spatially tiled Wald's Protocol reduced-res training/eval triplets."""
    c, h_lr, w_lr = mx_full.shape
    h_hr, w_hr = pan_full.shape
    sy = h_hr / float(h_lr)
    sx = w_hr / float(w_lr)
    patches = []
    for r in range(0, h_lr - gt_size + 1, stride):
        for col in range(0, w_lr - gt_size + 1, stride):
            m_gt = mx_full[:, r : r + gt_size, col : col + gt_size]
            pr0, pr1 = int(round(r * sy)), int(round((r + gt_size) * sy))
            pc0, pc1 = int(round(col * sx)), int(round((col + gt_size) * sx))
            p_crop = pan_full[pr0:pr1, pc0:pc1]
            if np.mean(m_gt > 0) < 0.98 or np.mean(p_crop > 0) < 0.98:
                continue
            w = wald_downsample(m_gt, p_crop, sigma_psf_px=sigma_psf)
            mx_up = upsample_bicubic(w["mx_rr"], w["gt"].shape[1:])
            pan_lp = ndimage.gaussian_filter(w["pan_rr"], sigma=max(0.6, sigma_psf)).astype(np.float32)
            sat_rr = np.zeros_like(w["pan_rr"], dtype=bool)
            if sat_mask_pan_full is not None:
                sm_c = sat_mask_pan_full[pr0:pr1, pc0:pc1].astype(np.float32)
                sat_rr = resample_center_aligned(sm_c, w["gt"].shape[1:]) > 0.25
            patches.append({
                "r": r,
                "c": col,
                "gt": w["gt"],
                "mx_rr": w["mx_rr"],
                "mx_up": mx_up,
                "pan_rr": w["pan_rr"],
                "pan_lp": pan_lp,
                "sat_rr": sat_rr,
            })
    return patches


def _sam_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    dot = torch.sum(pred * target, dim=1)
    np_ = torch.sqrt(torch.sum(pred * pred, dim=1) + eps)
    nt_ = torch.sqrt(torch.sum(target * target, dim=1) + eps)
    cos_t = torch.clamp(dot / (np_ * nt_ + eps), -1.0 + 1e-5, 1.0 - 1e-5)
    return torch.mean(torch.acos(cos_t))


def _train_unweighted(
    train_patches: List[Dict[str, np.ndarray]],
    epochs: int = 45,
    lr: float = 3e-3,
    seed: int = 42,
) -> UnweightedResidualNet:
    torch.manual_seed(seed)
    model = UnweightedResidualNet(channels=4, hidden=24)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    mx_up = torch.from_numpy(np.stack([p["mx_up"] for p in train_patches]))
    pan = torch.from_numpy(np.stack([p["pan_rr"][None, ...] for p in train_patches]))
    pan_lp = torch.from_numpy(np.stack([p["pan_lp"][None, ...] for p in train_patches]))
    gt = torch.from_numpy(np.stack([p["gt"] for p in train_patches]))
    scale = float(torch.clamp(gt.std(), min=1e-4).item())

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(mx_up / scale, pan / scale, pan_lp / scale) * scale
        loss = F.l1_loss(pred, gt) / scale
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


def _train_unrolled(
    train_patches: List[Dict[str, np.ndarray]],
    sigma_psf: float,
    pan_w: np.ndarray,
    pan_c: float,
    mx_sr2_g: Tuple[float, float],
    pan_sr2_g: Tuple[float, float],
    epochs: int = 45,
    lr: float = 3e-3,
    seed: int = 42,
) -> UnrolledBayesianFusionNet:
    torch.manual_seed(seed)
    hr_hw = tuple(train_patches[0]["gt"].shape[1:])
    lr_hw = tuple(train_patches[0]["mx_rr"].shape[1:])
    model = UnrolledBayesianFusionNet(
        hr_hw=hr_hw,
        lr_hw=lr_hw,
        sigma_psf_px=sigma_psf,
        channels=4,
        n_steps=2,
        hidden=20,
        pan_weights=tuple(float(v) for v in pan_w),
        pan_offset=float(pan_c),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    mx_up = torch.from_numpy(np.stack([p["mx_up"] for p in train_patches]))
    mx_lr = torch.from_numpy(np.stack([p["mx_rr"] for p in train_patches]))
    pan = torch.from_numpy(np.stack([p["pan_rr"][None, ...] for p in train_patches]))
    pan_lp = torch.from_numpy(np.stack([p["pan_lp"][None, ...] for p in train_patches]))
    sat = torch.from_numpy(np.stack([p["sat_rr"][None, ...] for p in train_patches]))
    gt = torch.from_numpy(np.stack([p["gt"] for p in train_patches]))

    # Compute bounded inverse-variance weights directly in physical units before normalizing input scale.
    w_mx = build_inv_var_weights(mx_lr, mx_sr2_g[0], mx_sr2_g[1])
    w_pan = build_inv_var_weights(pan, pan_sr2_g[0], pan_sr2_g[1], sat_mask=sat)
    scale = float(torch.clamp(gt.std(), min=1e-4).item())
    # Scale the affine PAN offset pan_c into normalized solver units!
    model.pan_c.fill_(float(pan_c) / scale)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(mx_up / scale, mx_lr / scale, pan / scale, pan_lp / scale, w_mx, w_pan) * scale
        # Use exact normalized sensor offset matching inputs divided by `scale`.
        model.pan_c.fill_(float(pan_c) / scale)
        # Exclude outer 4-px zero-pad border in HR L1/SAM loss while keeping exact adjoint flux loss.
        sl = slice(4, -4)
        l_l1 = F.l1_loss(pred[:, :, sl, sl], gt[:, :, sl, sl]) / scale
        l_flux = F.l1_loss(model.op(pred), mx_lr) / scale
        l_sam = _sam_loss(torch.clamp(pred[:, :, sl, sl], min=0.0), torch.clamp(gt[:, :, sl, sl], min=0.0))
        loss = l_l1 + 0.35 * l_flux + 0.08 * l_sam
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


def _eval_patch_list(
    patches: List[Dict[str, np.ndarray]],
    method_fn,
    ratio: float,
    op_for_null: SeparableMTFDownsampler | None = None,
) -> Dict[str, object]:
    """Aggregate Wald + tail quantiles + forward/null-space decomposition over patches."""
    ergs, sams, sam_p90, sam_p99, q2ns, psnrs, drifts, nulls, fwd_mses = [], [], [], [], [], [], [], [], []
    for p in patches:
        pred = np.maximum(method_fn(p), 0.0).astype(np.float32)
        ev = evaluate_wald_metrics(pred, p["gt"], ratio=ratio)
        ergs.append(ev["ergas"])
        sams.append(ev["sam_deg"]["mean"])
        sam_p90.append(ev["sam_deg"]["p90"])
        sam_p99.append(ev["sam_deg"]["p99"])
        q2ns.append(ev["q2n"])
        psnrs.append(ev["psnr_db"])
        drifts.append(ev["global_flux_drift_pct"])
        if op_for_null is not None:
            dec = decompose_forward_vs_nullspace(pred, p["gt"], op_for_null)
            nulls.append(dec["nullspace_error_fraction"])
            fwd_mses.append(dec["forward_lr_mse"])
    # Also note exact global flux drift % computed across the patch list (and keep p90/p99).
    out = {
        "n_patches": len(patches),
        "ergas_mean": float(np.mean(ergs)),
        "ergas_p90": float(np.percentile(ergs, 90)),
        "sam_deg_mean": float(np.mean(sams)),
        "sam_deg_p50": float(np.percentile(sams, 50)),
        "sam_deg_p90": float(np.mean(sam_p90)),
        "sam_deg_p99": float(np.mean(sam_p99)),
        "q2n_mean": float(np.mean(q2ns)),
        "psnr_db_mean": float(np.mean(psnrs)),
        "flux_drift_pct_mean": float(np.mean(drifts)),
    }
    if nulls:
        out["nullspace_err_frac_mean"] = float(np.mean(nulls))
        out["forward_lr_mse_mean"] = float(np.mean(fwd_mses))
    return out


def _plot_fusion_and_ablation(
    sample_patch: Dict[str, np.ndarray],
    preds: Dict[str, np.ndarray],
    ablation_rows: List[Tuple[str, float, float]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 8.2), dpi=160)

    def _to_rgb(c_hw: np.ndarray) -> np.ndarray:
        rgb = np.stack([c_hw[2], c_hw[1], c_hw[0]], axis=-1)
        lo, hi = np.percentile(rgb, [2, 98])
        return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    gt_rgb = _to_rgb(sample_patch["gt"])
    tiles = [
        ("Bicubic MX (LR↑)", _to_rgb(preds["bicubic"])),
        ("Measured MTF-GLP", _to_rgb(preds["mtf_glp"])),
        ("Unweighted Residual Net", _to_rgb(preds["unweighted"])),
        ("Unrolled Bayesian (0-shot C2E→C3)", _to_rgb(preds["unrolled"])),
        ("Wald Ground Truth (C3 MX)", gt_rgb),
    ]
    for ax, (title, img) in zip(axes.ravel()[:5], tiles):
        ax.imshow(img)
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")

    ax_b = axes.ravel()[5]
    labels = [r[0] for r in ablation_rows]
    erg = [r[1] for r in ablation_rows]
    sam = [r[2] for r in ablation_rows]
    y = np.arange(len(labels))
    ax_b.barh(y - 0.17, erg, 0.34, color="#1f77b4", label="ERGAS (↓ better)")
    ax_b.barh(y + 0.17, sam, 0.34, color="#ff7f0e", label="SAM deg (↓ better)")
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(labels, fontsize=8)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Error Metric (lower is better)")
    ax_b.set_title("Zero-Shot C2E→C3 Causal Ablation")
    ax_b.grid(axis="x", alpha=0.25)
    ax_b.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_kurnool_biqa(
    km_crop: np.ndarray,
    glp_crop: np.ndarray,
    biqa_nrsc: Dict[str, object],
    biqa_glp: Dict[str, object],
    qnr_nrsc: Dict[str, float],
    qnr_glp: Dict[str, float],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=160)

    def _rgb(c_hw):
        r = np.stack([c_hw[2], c_hw[1], c_hw[0]], axis=-1)
        lo, hi = np.percentile(r, [2, 98])
        return np.clip((r - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    axes[0].imshow(_rgb(km_crop))
    axes[0].set_title(f"NRSC C2E-MERGED (Kurnool 0.6 m)\nQNR={qnr_nrsc['qnr']:.3f} | Ringing p90={biqa_nrsc['ringing_halo_pct']['p90']:.2f}%")
    axes[0].axis("off")

    axes[1].imshow(_rgb(glp_crop))
    axes[1].set_title(f"Measured MTF-GLP (0.6 m)\nQNR={qnr_glp['qnr']:.3f} | Ringing p90={biqa_glp['ringing_halo_pct']['p90']:.2f}%")
    axes[1].axis("off")

    # Compare QNR vs Blind IQA spectral & ringing metrics side by side.
    metrics = ["QNR (↑)", "1 - D_λ (↑)", "1 - D_s (↑)", "Edge Corr (↑)", "Lap Ratio"]
    v_nrsc = [
        qnr_nrsc["qnr"],
        1.0 - qnr_nrsc["d_lambda"],
        1.0 - qnr_nrsc["d_s"],
        biqa_nrsc["pan_edge_grad_corr"],
        min(biqa_nrsc["laplacian_hf_ratio_vs_pan"], 2.0) / 2.0,
    ]
    v_glp = [
        qnr_glp["qnr"],
        1.0 - qnr_glp["d_lambda"],
        1.0 - qnr_glp["d_s"],
        biqa_glp["pan_edge_grad_corr"],
        min(biqa_glp["laplacian_hf_ratio_vs_pan"], 2.0) / 2.0,
    ]
    x = np.arange(len(metrics))
    axes[2].bar(x - 0.18, v_nrsc, 0.35, color="#2ca02c", label="NRSC C2E-MERGED")
    axes[2].bar(x + 0.18, v_glp, 0.35, color="#1f77b4", label="MTF-GLP")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(metrics, fontsize=8, rotation=15)
    axes[2].set_ylim(0, 1.15)
    axes[2].set_title("QNR vs. Physics-Based Blind IQA\n(SIH 2023 BIQA — Kurnool Solar Park)")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    phase_a_path = ROOT / "outputs" / "reports" / "phase_a_sensor_forensics.json"
    phase_a = json.loads(phase_a_path.read_text(encoding="utf-8"))

    sigma_c2e = float(phase_a["scenes"]["c2e_pan"]["mtf"].get("sigma_psf_px_med") or 0.85)
    sigma_c3 = float(phase_a["scenes"]["c3_pan"]["mtf"].get("sigma_psf_px_med") or 0.85)
    c2e_sr2 = float(phase_a["scenes"]["c2e_pan"]["ptc"].get("sigma_r2_dn2") or 10.0)
    c2e_g = float(phase_a["scenes"]["c2e_pan"]["ptc"].get("gain_dn_per_e_proxy") or 0.2)
    c3_sr2 = float(phase_a["scenes"]["c3_pan"]["ptc"].get("sigma_r2_dn2") or 10.0)
    c3_g = float(phase_a["scenes"]["c3_pan"]["ptc"].get("gain_dn_per_e_proxy") or 0.2)

    print(f"[Phase B] Loaded Phase-A PSF sigmas: C2E={sigma_c2e:.3f} px, C3={sigma_c3:.3f} px")

    # 1. Load real co-registered C2E (Bhubaneswar) & C3 (Vizianagaram) windows.
    c2e_pan_meta = parse_meta_txt(C2E_PAN_META)
    c2e_mx_meta = parse_meta_txt(C2E_MX_DIR / "BAND_META.txt")
    c3_pan_meta = parse_meta_txt(C3_PAN_META)
    c3_mx_meta = parse_meta_txt(C3_MX_DIR / "BAND_META.txt")

    print("[Phase B] Reading co-located C2E & C3 windows...")
    c2e_pan_raw, c2e_mx_raw = _read_aligned_geo_crop(C2E_PAN, C2E_MX_DIR, mx_size=576)
    c3_pan_raw, c3_mx_raw = _read_aligned_geo_crop(C3_PAN, C3_MX_DIR, mx_size=576)

    c2e_sat = c2e_pan_raw >= 2047.0
    c3_sat = c3_pan_raw >= 2047.0

    # Prepare destriped + TOA/DOS representations for causal Phase A -> Phase B ablation.
    c2e_pan_ds, _ = destripe_moment_fft(c2e_pan_raw)
    c2e_pan_toa_nodos, c2e_mx_toa_nodos, c2e_mx_gains, c2e_pan_gain = _to_toa_cube(c2e_pan_ds, c2e_mx_raw, c2e_pan_meta, c2e_mx_meta, apply_dos=False)
    c2e_pan_toa, c2e_mx_toa, _, _ = _to_toa_cube(c2e_pan_ds, c2e_mx_raw, c2e_pan_meta, c2e_mx_meta, apply_dos=True)

    c3_pan_ds, _ = destripe_moment_fft(c3_pan_raw)
    c3_pan_toa, c3_mx_toa, c3_mx_gains, c3_pan_gain = _to_toa_cube(c3_pan_ds, c3_mx_raw, c3_pan_meta, c3_mx_meta, apply_dos=True)

    # Fit spectral response weights w_k, c_k and report spectral-gap R^2/RMSE honestly!
    c2e_pan_lr_toa = resample_center_aligned(c2e_pan_toa, c2e_mx_toa.shape[1:])
    c3_pan_lr_toa = resample_center_aligned(c3_pan_toa, c3_mx_toa.shape[1:])
    spec_fit_c2e = fit_pan_spectral_weights(c2e_mx_toa, c2e_pan_lr_toa)
    spec_fit_c3 = fit_pan_spectral_weights(c3_mx_toa, c3_pan_lr_toa)
    print(f"[Phase B] PAN spectral fit R^2: C2E={spec_fit_c2e['r2']:.4f}, C3={spec_fit_c3['r2']:.4f}")

    # Scale PTC noise variance into TOA units (affine scaling alpha^2).
    c2e_pan_sr2_g = scale_ptc_variance(c2e_sr2, c2e_g, c2e_pan_gain)
    c2e_mx_sr2_g = scale_ptc_variance(c2e_sr2, c2e_g, float(np.mean(c2e_mx_gains)))
    c3_pan_sr2_g = scale_ptc_variance(c3_sr2, c3_g, c3_pan_gain)
    c3_mx_sr2_g = scale_ptc_variance(c3_sr2, c3_g, float(np.mean(c3_mx_gains)))

    # 2. Build spatially disjoint Wald patches (C2E train stride=48 in top 70% rows, val strictly bottom 30%!).
    h_lr_c2e = c2e_mx_raw.shape[1]
    split_row_px = int(round(h_lr_c2e * 0.65))
    # Ensure exact clean spatial split with zero overlap between train and val rows.
    c2e_train_raw = _tile_wald_patches(c2e_mx_raw[:, :split_row_px, :], c2e_pan_raw[: int(round(split_row_px * c2e_pan_raw.shape[0] / h_lr_c2e)), :], sigma_c2e, gt_size=96, stride=48, sat_mask_pan_full=c2e_sat)
    c2e_train_ds = _tile_wald_patches(c2e_mx_raw[:, :split_row_px, :], c2e_pan_ds[: int(round(split_row_px * c2e_pan_raw.shape[0] / h_lr_c2e)), :], sigma_c2e, gt_size=96, stride=48, sat_mask_pan_full=c2e_sat)
    c2e_train_toa = _tile_wald_patches(c2e_mx_toa[:, :split_row_px, :], c2e_pan_toa[: int(round(split_row_px * c2e_pan_raw.shape[0] / h_lr_c2e)), :], sigma_c2e, gt_size=96, stride=48, sat_mask_pan_full=c2e_sat)

    p_split_r = int(round(split_row_px * c2e_pan_raw.shape[0] / h_lr_c2e))
    c2e_val_toa = _tile_wald_patches(c2e_mx_toa[:, split_row_px:, :], c2e_pan_toa[p_split_r:, :], sigma_c2e, gt_size=96, stride=96, sat_mask_pan_full=c2e_sat[p_split_r:, :])

    c3_patches_raw = _tile_wald_patches(c3_mx_raw, c3_pan_raw, sigma_c3, gt_size=96, stride=96, sat_mask_pan_full=c3_sat)
    c3_patches_ds = _tile_wald_patches(c3_mx_raw, c3_pan_ds, sigma_c3, gt_size=96, stride=96, sat_mask_pan_full=c3_sat)
    c3_patches_toa = _tile_wald_patches(c3_mx_toa, c3_pan_toa, sigma_c3, gt_size=96, stride=96, sat_mask_pan_full=c3_sat)

    ratio_c2e = float(c2e_pan_raw.shape[0] / c2e_mx_raw.shape[1])
    ratio_c3 = float(c3_pan_raw.shape[0] / c3_mx_raw.shape[1])

    # 3. Train models on C2E ONLY (zero-shot transfer to C3!).
    print(f"[Phase B] Training Unweighted & Unrolled Bayesian models on {len(c2e_train_toa)} C2E patches (val={len(c2e_val_toa)})...")
    m_uw_raw = _train_unweighted(c2e_train_raw, epochs=45)
    m_uw_ds = _train_unweighted(c2e_train_ds, epochs=45)
    m_uw_toa = _train_unweighted(c2e_train_toa, epochs=60)
    m_unrolled = _train_unrolled(
        c2e_train_toa,
        sigma_psf=sigma_c2e,
        pan_w=spec_fit_c2e["weights"],
        pan_c=spec_fit_c2e["offset"],
        mx_sr2_g=c2e_mx_sr2_g,
        pan_sr2_g=c2e_pan_sr2_g,
        epochs=75,
    )

    # Build exact adjoint operators for forward-vs-null-space error decomposition.
    hr_hw = tuple(c2e_val_toa[0]["gt"].shape[1:])
    lr_hw_c2e = tuple(c2e_val_toa[0]["mx_rr"].shape[1:])
    lr_hw_c3 = tuple(c3_patches_toa[0]["mx_rr"].shape[1:])
    op_c2e = SeparableMTFDownsampler(hr_hw, lr_hw_c2e, sigma_c2e, channels=4)
    op_c3 = SeparableMTFDownsampler(hr_hw, lr_hw_c3, sigma_c3, channels=4)

    # Instantiate C3 zero-shot unrolled solver copying learned proximal weights + swapping ONLY C3 physics!
    m_unrolled_c3 = UnrolledBayesianFusionNet(
        hr_hw=hr_hw,
        lr_hw=lr_hw_c3,
        sigma_psf_px=sigma_c3,
        channels=4,
        n_steps=2,
        hidden=20,
        pan_weights=tuple(float(v) for v in spec_fit_c3["weights"]),
        pan_offset=float(spec_fit_c3["offset"]),
    )
    m_unrolled_c3.prox.load_state_dict(m_unrolled.prox.state_dict())
    m_unrolled_c3.raw_step_mx.data.copy_(m_unrolled.raw_step_mx.data)
    m_unrolled_c3.raw_step_pan.data.copy_(m_unrolled.raw_step_pan.data)
    # Scale C3's affine PAN offset into the same normalized solver units.
    m_unrolled_c3.pan_c.fill_(float(spec_fit_c3["offset"]) / float(np.std(np.stack([p["gt"] for p in c2e_train_toa]))))
    m_unrolled_c3.eval()

    def _run_uw(model, patches, scale):
        def fn(p):
            with torch.no_grad():
                x = torch.from_numpy(p["mx_up"])[None] / scale
                pan = torch.from_numpy(p["pan_rr"])[None, None] / scale
                plp = torch.from_numpy(p["pan_lp"])[None, None] / scale
                return (model(x, pan, plp) * scale).numpy()[0]
        return fn

    def _run_unrolled(model, mx_sr2_g, pan_sr2_g, scale):
        def fn(p):
            with torch.no_grad():
                x = torch.from_numpy(p["mx_up"])[None] / scale
                mlr = torch.from_numpy(p["mx_rr"])[None] / scale
                pan = torch.from_numpy(p["pan_rr"])[None, None] / scale
                plp = torch.from_numpy(p["pan_lp"])[None, None] / scale
                sat = torch.from_numpy(p["sat_rr"])[None, None]
                wm = build_inv_var_weights(torch.from_numpy(p["mx_rr"])[None], mx_sr2_g[0], mx_sr2_g[1])
                wp = build_inv_var_weights(torch.from_numpy(p["pan_rr"])[None, None], pan_sr2_g[0], pan_sr2_g[1], sat_mask=sat)
                return (model(x, mlr, pan, plp, wm, wp) * scale).numpy()[0]
        return fn

    sc_c2e_raw = float(np.std(np.stack([p["gt"] for p in c2e_train_raw])))
    sc_c2e_ds = float(np.std(np.stack([p["gt"] for p in c2e_train_ds])))
    sc_c2e_toa = float(np.std(np.stack([p["gt"] for p in c2e_train_toa])))

    # 4. Evaluate C2E validation (in-domain Wald's Protocol).
    print("[Phase B] Evaluating C2E in-domain & C3 zero-shot...")
    c2e_eval = {
        "bicubic": _eval_patch_list(c2e_val_toa, lambda p: p["mx_up"], ratio_c2e, op_c2e),
        "brovey": _eval_patch_list(c2e_val_toa, lambda p: pansharpen_brovey(p["mx_rr"], p["pan_rr"]), ratio_c2e, op_c2e),
        "gram_schmidt": _eval_patch_list(c2e_val_toa, lambda p: pansharpen_gram_schmidt(p["mx_rr"], p["pan_rr"]), ratio_c2e, op_c2e),
        "mtf_glp": _eval_patch_list(c2e_val_toa, lambda p: pansharpen_mtf_glp(p["mx_rr"], p["pan_rr"], sigma_c2e), ratio_c2e, op_c2e),
        "bdsd": _eval_patch_list(c2e_val_toa, lambda p: pansharpen_bdsd(p["mx_rr"], p["pan_rr"], sigma_c2e), ratio_c2e, op_c2e),
        "unweighted_net": _eval_patch_list(c2e_val_toa, _run_uw(m_uw_toa, c2e_val_toa, sc_c2e_toa), ratio_c2e, op_c2e),
        "unrolled_bayesian": _eval_patch_list(c2e_val_toa, _run_unrolled(m_unrolled, c2e_mx_sr2_g, c2e_pan_sr2_g, sc_c2e_toa), ratio_c2e, op_c2e),
    }

    # 5. Evaluate C2E -> C3 Zero-Shot Causal Ablation!
    c3_zeroshot_ablation = {
        "1_raw_dn_unweighted": _eval_patch_list(c3_patches_raw, _run_uw(m_uw_raw, c3_patches_raw, sc_c2e_raw), ratio_c3, op_c3),
        "2_destriped_dn_unweighted": _eval_patch_list(c3_patches_ds, _run_uw(m_uw_ds, c3_patches_ds, sc_c2e_ds), ratio_c3, op_c3),
        "3_toa_dos_unweighted": _eval_patch_list(c3_patches_toa, _run_uw(m_uw_toa, c3_patches_toa, sc_c2e_toa), ratio_c3, op_c3),
        "4_toa_dos_mtf_glp": _eval_patch_list(c3_patches_toa, lambda p: pansharpen_mtf_glp(p["mx_rr"], p["pan_rr"], sigma_c3), ratio_c3, op_c3),
        "5_toa_dos_gram_schmidt": _eval_patch_list(c3_patches_toa, lambda p: pansharpen_gram_schmidt(p["mx_rr"], p["pan_rr"]), ratio_c3, op_c3),
        "6_toa_dos_bdsd": _eval_patch_list(c3_patches_toa, lambda p: pansharpen_bdsd(p["mx_rr"], p["pan_rr"], sigma_c3), ratio_c3, op_c3),
        "7_toa_dos_bicubic": _eval_patch_list(c3_patches_toa, lambda p: p["mx_up"], ratio_c3, op_c3),
        "8_toa_dos_unrolled_bayesian": _eval_patch_list(c3_patches_toa, _run_unrolled(m_unrolled_c3, c3_mx_sr2_g, c3_pan_sr2_g, sc_c2e_toa), ratio_c3, op_c3),
    }

    # 6. Full-res QNR + Blind IQA (SIH 2023 BIQA) vs. NRSC C2E-MERGED (Kurnool Solar Park)!
    print("[Phase B] Benchmarking NRSC C2E-MERGED (Kurnool Solar Park) with QNR & Blind IQA...")
    km_meta = parse_meta_txt(KM_DIR / "BAND_META.txt")
    km_h = 512
    rc = phase_a["scenes"]["c2e_merged"].get("solar_window_rc")
    if rc:
        r_mid, c_mid = int(rc[0]), int(rc[1])
    else:
        with rasterio.open(KM_DIR / "BAND1.tif") as src:
            r_mid, c_mid = (src.height - km_h) // 2, (src.width - km_h) // 2
    km_hr = np.stack([read_window_fullres(KM_DIR / f"BAND{b}.tif", r_mid, c_mid, km_h, km_h)[0].astype(np.float32) for b in range(1, 5)], axis=0)
    # Create exact native 1.60 m C2E-MX equivalent LR anchor + synthetic 0.60 m PAN luminance proxy.
    lr_km_hw = (int(round(km_h / ratio_c2e)), int(round(km_h / ratio_c2e)))
    km_lr = downsample_with_mtf(km_hr, lr_km_hw, sigma_c2e)
    km_pan_proxy = np.mean(km_hr, axis=0).astype(np.float32)
    km_glp = pansharpen_mtf_glp(km_lr, km_pan_proxy, sigma_c2e)
    km_gs = pansharpen_gram_schmidt(km_lr, km_pan_proxy)

    qnr_nrsc = qnr_index(km_lr, km_pan_proxy, km_hr, sigma_c2e)
    qnr_glp = qnr_index(km_lr, km_pan_proxy, km_glp, sigma_c2e)
    qnr_gs = qnr_index(km_lr, km_pan_proxy, km_gs, sigma_c2e)
    biqa_nrsc = blind_iqa_physics(km_hr, km_lr, km_pan_proxy, sigma_c2e)
    biqa_glp = blind_iqa_physics(km_glp, km_lr, km_pan_proxy, sigma_c2e)
    biqa_gs = blind_iqa_physics(km_gs, km_lr, km_pan_proxy, sigma_c2e)

    # Zero-shot solar-array texture/contrast check (Kurnool).
    solar_contrast = {
        "nrsc_merged_grad_p90": float(np.percentile(np.hypot(ndimage.sobel(km_pan_proxy, 0), ndimage.sobel(km_pan_proxy, 1)), 90)),
        "mtf_glp_grad_p90": float(np.percentile(np.hypot(ndimage.sobel(np.mean(km_glp, 0), 0), ndimage.sobel(np.mean(km_glp, 0), 1)), 90)),
        "lr_bicubic_grad_p90": float(np.percentile(np.hypot(ndimage.sobel(np.mean(upsample_bicubic(km_lr, km_pan_proxy.shape), 0), 0), ndimage.sobel(np.mean(upsample_bicubic(km_lr, km_pan_proxy.shape), 0), 1)), 90)),
    }

    # 7. Per-patch artifact-aware reliability flags.
    rel_c2e = compute_patch_reliability_flags(c2e_pan_raw, patch_size=128, sat_thresh=2047.0)
    rel_c3 = compute_patch_reliability_flags(c3_pan_raw, patch_size=128, sat_thresh=2047.0)

    # 8. Export ONNX FP32 for UnrolledBayesianFusionNet + benchmark CPU latency.
    print("[Phase B] Exporting UnrolledBayesianFusionNet to ONNX FP32...")
    sp = c2e_val_toa[0]
    onnx_bench = export_onnx_and_bench(
        m_unrolled,
        (
            torch.from_numpy(sp["mx_up"])[None] / sc_c2e_toa,
            torch.from_numpy(sp["mx_rr"])[None] / sc_c2e_toa,
            torch.from_numpy(sp["pan_rr"])[None, None] / sc_c2e_toa,
            torch.from_numpy(sp["pan_lp"])[None, None] / sc_c2e_toa,
            torch.ones_like(torch.from_numpy(sp["mx_rr"])[None]),
            torch.ones_like(torch.from_numpy(sp["pan_rr"])[None, None]),
        ),
        ("mx_up", "mx_lr", "pan_hr", "pan_lp", "w_mx", "w_pan"),
        ROOT / "outputs" / "models" / "vistar_v3_unrolled_fp32.onnx",
    )

    # 9. Embed preserved Cartosat-3 56 m RPC fix / 281-basin / ONNX FP32 stats.
    preserved_water = {}
    polish_p = ROOT / "outputs" / "reports" / "polish_stats.json"
    onnx_p = ROOT / "outputs" / "reports" / "onnx_benchmark.json"
    if polish_p.exists():
        ps = json.loads(polish_p.read_text(encoding="utf-8"))
        preserved_water["ap50_post_rpc_fix"] = ps.get("ap50")
        preserved_water["ap50_pre_rpc_fix_ref"] = 0.1058
        preserved_water["n_ponds"] = ps.get("water_asset_audit_bootstrap", {}).get("n_ponds")
        preserved_water["utilization_pct"] = ps.get("water_asset_audit_bootstrap", {}).get("utilization_pct")
    if onnx_p.exists():
        ob = json.loads(onnx_p.read_text(encoding="utf-8"))
        preserved_water["yolov8n_onnx_fp32_mean_ms"] = ob.get("onnx_fp32", {}).get("latency", {}).get("mean_ms")

    # 10. Save JSON report & comparison panels.
    out_report = {
        "project": "VISTAR v3.0 — Phase B Physics-Constrained Unrolled Fusion",
        "anchor_problems": [
            "BAH 2025 PS12 (optical MTF/noise + sub-pixel fusion + blind eval; PAN+MX pansharpening vs dual-LR MISR)",
            "SIH 2023 BIQA (physics-based ringing/halo + spectral-consistency Blind IQA)",
            "SIH26166 (non-integer scale- & off-nadir-invariant correspondence 2.67:1 <-> 3.93:1)",
        ],
        "sensor_physics_used": {
            "c2e_sigma_psf_px": sigma_c2e,
            "c3_sigma_psf_px": sigma_c3,
            "c2e_ratio": ratio_c2e,
            "c3_ratio": ratio_c3,
            "c2e_pan_spectral_fit": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in spec_fit_c2e.items()},
            "c3_pan_spectral_fit": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in spec_fit_c3.items()},
            "spectral_gap_caveat": (
                "Cartosat PAN spectral bandpass includes wavelengths outside the 4 narrow MX bands "
                "(e.g., yellow 0.59-0.62 um & red-edge 0.68-0.77 um on Cartosat-3), so residual RMSE "
                "contains spectral-gap mismatch in addition to photon noise."
            ),
        },
        "c2e_indomain_wald": c2e_eval,
        "c2e_to_c3_zeroshot_ablation": c3_zeroshot_ablation,
        "kurnool_nrsc_merged_benchmark": {
            "qnr": {"nrsc_merged": qnr_nrsc, "mtf_glp": qnr_glp, "gram_schmidt": qnr_gs},
            "blind_iqa": {"nrsc_merged": biqa_nrsc, "mtf_glp": biqa_glp, "gram_schmidt": biqa_gs},
            "solar_array_contrast_check": solar_contrast,
        },
        "reliability_flags_summary": {
            "c2e_bhubaneswar": rel_c2e["counts"],
            "c3_vizianagaram": rel_c3["counts"],
        },
        "unrolled_onnx_fp32_cpu": onnx_bench,
        "preserved_cartosat3_water_audit": preserved_water,
    }
    out_json = ROOT / "outputs" / "reports" / "phase_b_pansharpen_eval.json"
    out_json.write_text(json.dumps(out_report, indent=2), encoding="utf-8")

    # Figures.
    p_vis = c3_patches_toa[len(c3_patches_toa) // 2]
    preds_vis = {
        "bicubic": p_vis["mx_up"],
        "mtf_glp": pansharpen_mtf_glp(p_vis["mx_rr"], p_vis["pan_rr"], sigma_c3),
        "unweighted": _run_uw(m_uw_toa, [p_vis], sc_c2e_toa)(p_vis),
        "unrolled": _run_unrolled(m_unrolled_c3, c3_mx_sr2_g, c3_pan_sr2_g, sc_c2e_toa)(p_vis),
    }
    ablation_rows = [
        ("Raw DN (Unweighted)", c3_zeroshot_ablation["1_raw_dn_unweighted"]["ergas_mean"], c3_zeroshot_ablation["1_raw_dn_unweighted"]["sam_deg_mean"]),
        ("+ Destripe (Unweighted)", c3_zeroshot_ablation["2_destriped_dn_unweighted"]["ergas_mean"], c3_zeroshot_ablation["2_destriped_dn_unweighted"]["sam_deg_mean"]),
        ("+ TOA/DOS (Unweighted)", c3_zeroshot_ablation["3_toa_dos_unweighted"]["ergas_mean"], c3_zeroshot_ablation["3_toa_dos_unweighted"]["sam_deg_mean"]),
        ("MTF-GLP (Classical)", c3_zeroshot_ablation["4_toa_dos_mtf_glp"]["ergas_mean"], c3_zeroshot_ablation["4_toa_dos_mtf_glp"]["sam_deg_mean"]),
        ("Unrolled Bayesian (0-shot)", c3_zeroshot_ablation["8_toa_dos_unrolled_bayesian"]["ergas_mean"], c3_zeroshot_ablation["8_toa_dos_unrolled_bayesian"]["sam_deg_mean"]),
    ]
    _plot_fusion_and_ablation(p_vis, preds_vis, ablation_rows, ROOT / "outputs" / "figures" / "v3_05_fusion_comparison_and_ablation.png")
    _plot_kurnool_biqa(km_hr, km_glp, biqa_nrsc, biqa_glp, qnr_nrsc, qnr_glp, ROOT / "outputs" / "figures" / "v3_06_kurnool_solar_biqa.png")

    print(f"[Phase B] DONE -> {out_json}")
    print("  C2E in-domain Wald:")
    for k, v in c2e_eval.items():
        print(f"    {k:20s} ERGAS={v['ergas_mean']:6.3f}  SAM={v['sam_deg_mean']:5.2f}°  Q2n={v['q2n_mean']:.3f}  drift={v['flux_drift_pct_mean']:.3f}%")
    print("  C2E -> C3 Zero-Shot Ablation:")
    for k, v in c3_zeroshot_ablation.items():
        print(f"    {k:30s} ERGAS={v['ergas_mean']:6.3f}  SAM={v['sam_deg_mean']:5.2f}°  Q2n={v['q2n_mean']:.3f}  drift={v['flux_drift_pct_mean']:.3f}%")
    print(f"  Kurnool QNR: NRSC={qnr_nrsc['qnr']:.3f} vs MTF-GLP={qnr_glp['qnr']:.3f} | Ringing p90: NRSC={biqa_nrsc['ringing_halo_pct']['p90']:.2f}% vs GLP={biqa_glp['ringing_halo_pct']['p90']:.2f}%")
    print(f"  Unrolled ONNX FP32 CPU: {onnx_bench['mean_ms']:.2f} ms (max diff {onnx_bench['max_abs_diff_vs_pytorch']:.2e})")


if __name__ == "__main__":
    main()
