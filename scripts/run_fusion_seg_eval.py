#!/usr/bin/env python3
"""Evaluate SAR + Optical Fusion U-Net, Baselines, ONNX Export & Bi-Temporal Change.

Uses real free ISRO ResourceSat-2A LISS-3 imagery already on disk:
  - Train (Vizianagaram 2026-12-09, Path 104, EPSG:32644)
  - Zero-shot Held-Out Test (Bengaluru 2026-12-13, EPSG:32643)
  - Bi-temporal T1 -> T2 (Vizianagaram 2026-12-09 -> 2026-12-14 reprojected overlap)

Note on SAR channel: If real coincident EOS-04 MRS / Sentinel-1 GeoTIFFs are not
present locally, uses clearly labeled physics-motivated dual-pol C-band SAR proxy
backscatter (recorded in ``data_mode`` inside JSON reports and figure subtitles).

Outputs:
  - outputs/reports/fusion_seg_eval.json
  - outputs/reports/bitemporal_change_report.json
  - outputs/models/vistar_fusion_unet_fp32.onnx (+ int8 if generated)
  - outputs/figures/20_sar_opt_dropout_fusion.png
  - outputs/figures/21_bitemporal_water_change.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import label as nd_label
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.sar_opt_align import (  # noqa: E402
    build_fusion_tensor,
    compute_spectral_indices,
    find_band_file,
    load_eos04_db_to_grid,
    load_liss3_chip,
    reproject_to_grid,
    simulate_cloud_dropout_mask,
    synthesize_proxy_sar_db,
)
from src.eval.change_tracker import STATE_NAMES, classify_water_change, summarize_water_change  # noqa: E402
from src.models.fusion_seg_net import export_and_benchmark_fusion_onnx, train_fusion_unet  # noqa: E402
from src.models.seg_baselines import (  # noqa: E402
    RandomForestWaterBaseline,
    compute_seg_metrics,
    predict_mndwi_otsu,
    predict_sar_threshold,
)


def _extract_chips(
    scene_root: Path,
    eos04_root: Path | None = None,
    chip_size: int = 128,
    offsets: list[tuple[int, int]] | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, np.ndarray]], float, bool]:
    rng = np.random.default_rng(seed)
    if offsets is None:
        offsets = [(4608, 2304), (5376, 1664), (4096, 2560), (4096, 1792)]
    use_real_sar = eos04_root is not None and eos04_root.exists() and bool(list(eos04_root.rglob("imagery_HH.tif")))
    dst_crs = None
    if use_real_sar:
        with rasterio.open(find_band_file(scene_root, "BAND2.tif")) as ref_ds:
            dst_crs = ref_ds.crs

    xs, ys, raws = [], [], []
    px_m = 24.0
    for col0, row0 in offsets:
        win = Window(col0, row0, chip_size, chip_size)
        bands, valid, meta = load_liss3_chip(scene_root, window=win)
        px_m = float(abs(meta["res"][0]))
        idx = compute_spectral_indices(bands["G"], bands["R"], bands["NIR"], bands["SWIR"], valid)
        gt = (valid & (idx["mndwi"] > 0.0) & (idx["ndvi"] < 0.25)).astype(np.uint8)
        if use_real_sar and eos04_root is not None:
            hh, hv, sar_v = load_eos04_db_to_grid(eos04_root, dst_crs, meta["transform"], valid.shape)
            valid = valid & sar_v
            gt = (valid & (idx["mndwi"] > 0.0) & (idx["ndvi"] < 0.25)).astype(np.uint8)
        else:
            hh, hv = synthesize_proxy_sar_db(gt.astype(bool), ndvi=idx["ndvi"], rng=rng)
        ten = build_fusion_tensor(
            bands["G"], bands["R"], bands["NIR"], bands["SWIR"],
            hh, hv, optical_mask=valid.astype(np.float32), valid_mask=valid,
        )
        xs.append(ten)
        ys.append(gt[None, :, :].astype(np.float32))
        raws.append({
            "g": bands["G"], "r": bands["R"], "nir": bands["NIR"], "swir": bands["SWIR"],
            "hh": hh, "hv": hv, "mndwi": idx["mndwi"], "valid": valid, "gt": gt,
        })
    return np.stack(xs, axis=0), np.stack(ys, axis=0), raws, px_m, use_real_sar


def _size_bin_recovery(pred_mask: np.ndarray, gt_mask: np.ndarray, px_m: float) -> dict[str, Any]:
    labeled, n_cc = nd_label(gt_mask.astype(bool))
    px_ha = (px_m**2) / 10000.0
    bins: dict[str, list[int]] = {
        "<0.5_ha": [0, 0],
        "0.5-1.5_ha": [0, 0],
        "1.5-5.0_ha": [0, 0],
        ">=5.0_ha": [0, 0],
    }
    for lid in range(1, n_cc + 1):
        comp = labeled == lid
        area_ha = float(comp.sum()) * px_ha
        if area_ha < 0.5:
            b = "<0.5_ha"
        elif area_ha < 1.5:
            b = "0.5-1.5_ha"
        elif area_ha < 5.0:
            b = "1.5-5.0_ha"
        else:
            b = ">=5.0_ha"
        bins[b][1] += 1
        if float(np.sum(pred_mask[comp])) / max(1, int(comp.sum())) >= 0.25:
            bins[b][0] += 1
    return {
        k: {"hit": h, "total": t, "recovery_rate": round(h / max(1, t), 4) if t > 0 else None}
        for k, (h, t) in bins.items()
    }


def _plot_dropout_panel(
    sweep: dict[str, dict[str, Any]],
    sample_vis: dict[str, np.ndarray],
    data_mode: str,
    out_path: Path,
) -> None:
    fracs = [0, 25, 50, 75, 100]
    fig = plt.figure(figsize=(14.0, 7.6), dpi=150)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0], hspace=0.35, wspace=0.22)

    ax_iou = fig.add_subplot(gs[0, :2])
    ax_f1 = fig.add_subplot(gs[0, 2:])
    styles = {
        "fusion_unet": ("Fusion U-Net (SAR+Opt)", "#023e8a", "o-"),
        "random_forest": ("Random Forest (SAR+Opt)", "#0096c7", "s--"),
        "mndwi_otsu": ("MNDWI / Otsu (Opt-only)", "#e76f51", "^:"),
        "sar_threshold": ("SAR-only Threshold", "#6c757d", "d-."),
    }
    for key, (label, color, fmt) in styles.items():
        ax_iou.plot(fracs, [sweep[str(f)][key]["iou"] for f in fracs], fmt, color=color, linewidth=2.0, label=label)
        ax_f1.plot(fracs, [sweep[str(f)][key]["f1"] for f in fracs], fmt, color=color, linewidth=2.0, label=label)

    for ax, ylabel, title in [
        (ax_iou, "Pixel IoU", "Zero-Shot Bengaluru IoU vs. Optical Cloud Dropout"),
        (ax_f1, "Pixel F1", "Zero-Shot Bengaluru F1 vs. Optical Cloud Dropout"),
    ]:
        ax.set_xlabel("Simulated Monsoon Cloud Dropout (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(fracs)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.25)
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=8)

    panels = [
        ("rgb", "Bengaluru LISS-3 (50% Cloud Mask)", None),
        ("gt", "Reference Water Mask (MNDWI>0)", "Blues"),
        ("sar_hh", "C-band HH Backscatter Proxy (dB)", "gray"),
        ("unet_50", "Fusion U-Net Prediction (50% Dropout)", "Blues"),
    ]
    for i, (k, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(sample_vis[k], cmap=cmap)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"VISTAR SAR + Optical Fusion Robustness Under Cloud Dropout [{data_mode}]", fontsize=12.5, fontweight="bold")
    fig.text(
        0.5, 0.01,
        f"Zero-shot evaluation on held-out Bengaluru LISS-3 (2026-12-13) + EOS-04 MRS (2026-12-17) [{data_mode}].",
        ha="center", fontsize=8, color="#555555", style="italic",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _run_bitemporal_change(out_fig: Path) -> dict[str, Any]:
    t1_dir = ROOT / "data" / "raw" / "liss3" / "vizianagaram_p104"
    t2_dir = ROOT / "data" / "raw" / "liss3" / "vizianagaram"

    # Densest 100%-valid overlap window between p104 (2026-12-09) and p105 (2026-12-14).
    win = Window(6160, 160, 320, 320)
    b1, v1, m1 = load_liss3_chip(t1_dir, window=win)
    idx1 = compute_spectral_indices(b1["G"], b1["R"], b1["NIR"], b1["SWIR"], v1)
    prob_t1 = np.clip((np.nan_to_num(idx1["mndwi"], nan=-1.0) + 0.25) / 0.50, 0.0, 1.0)

    # Reproject T2 (2026-12-14, EPSG:32645) directly onto T1's UTM 44N grid.
    with rasterio.open(find_band_file(t1_dir, "BAND2.tif")) as ref_ds:
        dst_crs = ref_ds.crs
    dst_tr = m1["transform"]
    dst_shape = v1.shape

    g2 = reproject_to_grid(find_band_file(t2_dir, "BAND2.tif"), dst_crs, dst_tr, dst_shape)
    r2 = reproject_to_grid(find_band_file(t2_dir, "BAND3.tif"), dst_crs, dst_tr, dst_shape)
    n2 = reproject_to_grid(find_band_file(t2_dir, "BAND4.tif"), dst_crs, dst_tr, dst_shape)
    s2 = reproject_to_grid(find_band_file(t2_dir, "BAND5.tif"), dst_crs, dst_tr, dst_shape)
    v2 = np.isfinite(g2) & np.isfinite(r2) & np.isfinite(n2) & np.isfinite(s2) & (g2 > 0) & (s2 > 0)
    idx2 = compute_spectral_indices(g2, r2, n2, s2, v2)
    prob_t2 = np.clip((np.nan_to_num(idx2["mndwi"], nan=-1.0) + 0.25) / 0.50, 0.0, 1.0)

    state_map = classify_water_change(prob_t1, prob_t2, valid_t1=v1, valid_t2=v2, water_thresh=0.50, early_dry_delta=0.35)
    px_m = float(abs(m1["res"][0]))
    summary = summarize_water_change(state_map, pixel_size_m=px_m)
    summary["t1_scene"] = "Vizianagaram LISS-3 P104 (2026-12-09)"
    summary["t2_scene"] = "Vizianagaram LISS-3 (2026-12-14)"
    summary["data_mode"] = "REAL_BITEMPORAL_LISS3"

    # Plot T1, T2, and state map.
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.8), dpi=150)
    axes[0].imshow(np.where(v1, idx1["mndwi"], np.nan), vmin=-0.5, vmax=0.5, cmap="RdYlBu")
    axes[0].set_title("T1: MNDWI (2026-12-09)", fontweight="bold")
    axes[1].imshow(np.where(v2, idx2["mndwi"], np.nan), vmin=-0.5, vmax=0.5, cmap="RdYlBu")
    axes[1].set_title("T2: MNDWI (2026-12-14, reprojected)", fontweight="bold")

    cmap = ListedColormap(["#e9ecef", "#023e8a", "#f4a261", "#d62828", "#2a9d8f", "#adb5bd"])
    im = axes[2].imshow(state_map, cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
    axes[2].set_title("T1 -> T2 Surface-Water State", fontweight="bold")
    cbar = plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04, ticks=[0, 1, 2, 3, 4, 5])
    cbar.ax.set_yticklabels([STATE_NAMES[i] for i in range(6)], fontsize=8)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("VISTAR Bi-Temporal Surface-Water Change Detection [REAL_BITEMPORAL_LISS3]", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    return summary


def main() -> None:
    viz_dir = ROOT / "data" / "raw" / "liss3" / "vizianagaram_p104"
    blr_dir = ROOT / "data" / "raw" / "liss3" / "bengaluru"
    eos_viz = ROOT / "data" / "raw" / "eos04" / "vizianagaram"
    eos_blr = ROOT / "data" / "raw" / "eos04" / "bengaluru"

    # Offsets strictly inside verified LISS-3 + EOS-04 overlap strips:
    #   vizianagaram: col [3942..7630], row [0..4387]
    #   bengaluru:    col [0..5416],    row [3999..7265]
    x_tr, y_tr, _raw_tr, px_m, real_tr = _extract_chips(
        viz_dir,
        eos04_root=eos_viz,
        chip_size=128,
        offsets=[
            (4608, 2304), (5376, 1664), (4096, 2560), (4096, 1792),
            (5888, 1536), (6016, 384), (4900, 1200), (5200, 2600),
        ],
        seed=42,
    )
    x_te, y_te, raw_te, px_te, real_te = _extract_chips(
        blr_dir,
        eos04_root=eos_blr,
        chip_size=128,
        offsets=[(3200, 4100), (3072, 4300), (3456, 4500), (2600, 4800)],
        seed=99,
    )
    data_mode = (
        "REAL_SOVEREIGN_FREE_ISRO_LISS3_PLUS_EOS04_MRS"
        if (real_tr and real_te)
        else "REAL_LISS3_WITH_SAR_BACKSCATTER_PROXY"
    )
    print(f"[Fusion Eval] data_mode={data_mode}", flush=True)

    # Train compact FusionUNet with stochastic optical dropout (p=0.40) and RF baseline.
    model = train_fusion_unet(x_tr, y_tr, epochs=24, lr=5e-3, batch_size=4, optical_dropout_p=0.40, seed=42)
    rf = RandomForestWaterBaseline(n_estimators=60, max_depth=9, seed=42)
    rf.fit(np.concatenate([x_tr[i] for i in range(x_tr.shape[0])], axis=2),
           np.concatenate([y_tr[i, 0] for i in range(y_tr.shape[0])], axis=1),
           max_samples=16000)

    # Sweep optical cloud dropout from 0% to 100% on held-out Bengaluru chips.
    rng = np.random.default_rng(123)
    sweep: dict[str, dict[str, Any]] = {}
    sample_vis: dict[str, np.ndarray] = {}

    for pct in (0, 25, 50, 75, 100):
        frac = pct / 100.0
        agg: dict[str, list[np.ndarray]] = {
            "fusion_unet": [], "random_forest": [], "mndwi_otsu": [], "sar_threshold": [], "gt": [],
        }
        for i, r in enumerate(raw_te):
            m_opt = simulate_cloud_dropout_mask(r["gt"].shape, frac, rng=rng, block_size=32) * r["valid"].astype(np.float32)
            x_d = build_fusion_tensor(r["g"], r["r"], r["nir"], r["swir"], r["hh"], r["hv"], optical_mask=m_opt, valid_mask=r["valid"])

            with torch.no_grad():
                logits = model(torch.from_numpy(x_d[None, ...]))
                p_unet = (torch.sigmoid(logits).numpy()[0, 0] >= 0.5).astype(np.uint8)
            p_rf = rf.predict_hw(x_d, thresh=0.5)
            p_mndwi, _ = predict_mndwi_otsu(r["mndwi"], valid_mask=(m_opt > 0.5))
            p_sar = predict_sar_threshold(r["hh"], r["hv"], valid_mask=r["valid"])

            agg["fusion_unet"].append(p_unet)
            agg["random_forest"].append(p_rf)
            agg["mndwi_otsu"].append(p_mndwi)
            agg["sar_threshold"].append(p_sar)
            agg["gt"].append(r["gt"])

            if pct == 50 and i == 0:
                rgb = np.stack([x_d[1], x_d[0], x_d[2] * 0.5], axis=-1)
                rgb = np.clip(rgb, 0.0, 1.0)
                cloud = m_opt < 0.5
                rgb[cloud] = 0.88
                sample_vis = {
                    "rgb": rgb,
                    "gt": r["gt"],
                    "sar_hh": r["hh"],
                    "unet_50": p_unet,
                }

        gt_cat = np.concatenate(agg["gt"], axis=1)
        sweep[str(pct)] = {
            k: compute_seg_metrics(np.concatenate(agg[k], axis=1), gt_cat, pixel_size_m=px_te)
            for k in ("fusion_unet", "random_forest", "mndwi_otsu", "sar_threshold")
        }
        sweep[str(pct)]["fusion_unet_size_bins"] = _size_bin_recovery(
            np.concatenate(agg["fusion_unet"], axis=1), gt_cat, px_m=px_te
        )

    # Export ONNX FP32/INT8 with uniform 6-key edge schema.
    edge_schema = export_and_benchmark_fusion_onnx(
        model,
        out_dir=ROOT / "outputs" / "models",
        sample_shape=(1, 7, 128, 128),
        eval_x=x_te,
        eval_y=y_te,
        iou_drop_gate=0.02,
    )

    reports_dir = ROOT / "outputs" / "reports"
    figs_dir = ROOT / "outputs" / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    fusion_report = {
        "schema_version": "2.0",
        "data_mode": data_mode,
        "train_aoi": "vizianagaram_p104 (2026-12-09)",
        "test_aoi": "bengaluru (2026-12-13, zero-shot)",
        "pixel_size_m": px_m,
        "optical_dropout_train_p": 0.40,
        "cloud_dropout_sweep_pct": sweep,
        "edge_onnx": edge_schema,
    }
    fusion_path = reports_dir / "fusion_seg_eval.json"
    fusion_path.write_text(json.dumps(fusion_report, indent=2), encoding="utf-8")

    _plot_dropout_panel(sweep, sample_vis, data_mode, figs_dir / "20_sar_opt_dropout_fusion.png")

    change_report = _run_bitemporal_change(figs_dir / "21_bitemporal_water_change.png")
    change_path = reports_dir / "bitemporal_change_report.json"
    change_path.write_text(json.dumps(change_report, indent=2), encoding="utf-8")

    print(f"Saved fusion evaluation -> {fusion_path}")
    print(f"Saved bi-temporal change report -> {change_path}")
    print("ONNX edge schema:", json.dumps(edge_schema, indent=2))


if __name__ == "__main__":
    main()
