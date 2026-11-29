"""Generate publication-ready diagnostic figures for VISTAR (AUTO-GASP style)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from src.config import resolve_path
from src.eval.metrics import BoxRecord, compute_class_pr_curve, compute_iou_matrix

CLASS_COLORS = {
    0: "#00B4D8",  # pond - cyan
}

SPLIT_COLORS = {
    "train": "#2A9D8F",
    "val": "#E9C46A",
    "test": "#E76F51",
}


def plot_spatial_split_map(
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    out_path: Path,
) -> Path:
    """Plot the Cartosat-3 scene overview overlaid with strictly disjoint spatial split tiles."""
    scene_dir = resolve_path(cfg, cfg["paths"]["raw_scene_dir"])
    preview_path = scene_dir / "BAND.jpg"
    H, W = manifest["scene_shape"]

    fig, ax = plt.subplots(figsize=(8.5, 8.0), dpi=160)
    if preview_path.exists():
        img = cv2.cvtColor(cv2.imread(str(preview_path)), cv2.COLOR_BGR2RGB)
        ax.imshow(img, extent=[0, W, H, 0], alpha=0.88)
    else:
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_facecolor("#111418")

    # Draw spatial macro-block grid lines
    b_rows = int(cfg["splits"]["block_rows"])
    b_cols = int(cfg["splits"]["block_cols"])
    for r in range(1, b_rows):
        ax.axhline(r * (H / b_rows), color="white", linestyle="--", linewidth=0.9, alpha=0.55)
    for c in range(1, b_cols):
        ax.axvline(c * (W / b_cols), color="white", linestyle="--", linewidth=0.9, alpha=0.55)

    for t in manifest["tiles"]:
        sp = t["split"]
        color = SPLIT_COLORS[sp]
        rect = patches.Rectangle(
            (t["x0"], t["y0"]),
            t["width"],
            t["height"],
            linewidth=0.8,
            edgecolor=color,
            facecolor=color,
            alpha=0.28 if t["boxes"] else 0.12,
        )
        ax.add_patch(rect)

    legend_handles = [
        patches.Patch(facecolor=SPLIT_COLORS["train"], edgecolor=SPLIT_COLORS["train"], alpha=0.5, label="Train spatial blocks"),
        patches.Patch(facecolor=SPLIT_COLORS["val"], edgecolor=SPLIT_COLORS["val"], alpha=0.5, label="Val spatial blocks"),
        patches.Patch(facecolor=SPLIT_COLORS["test"], edgecolor=SPLIT_COLORS["test"], alpha=0.5, label="Test spatial blocks (held-out)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", framealpha=0.9, fontsize=9)
    ax.set_title(
        "VISTAR Leak-Free Spatial Block Split on Cartosat-3 MX (Vizianagaram, 1.1 m GSD)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Scene X (pixels, UTM 44N Easting)")
    ax.set_ylabel("Scene Y (pixels, UTM 44N Northing)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _draw_tile_panel(
    ax: plt.Axes,
    rgb: np.ndarray,
    gt_boxes: list[BoxRecord],
    pred_boxes: list[BoxRecord],
    class_names: dict[int, str],
    title: str,
) -> None:
    ax.imshow(rgb)
    for g in gt_boxes:
        x1, y1, x2, y2 = g.bbox
        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=1.6,
            edgecolor="#2ECC71",
            facecolor="none",
            linestyle="--",
        )
        ax.add_patch(rect)
        ax.text(
            x1,
            max(y1 - 4, 8),
            f"GT:{class_names[g.class_id][:8]}",
            color="#2ECC71",
            fontsize=6.5,
            fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.55, pad=1, edgecolor="none"),
        )
    for p in pred_boxes:
        x1, y1, x2, y2 = p.bbox
        col = CLASS_COLORS.get(p.class_id, "#FFBE0B")
        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=1.5,
            edgecolor=col,
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            x1,
            min(y2 + 10, rgb.shape[0] - 4),
            f"{class_names[p.class_id][:8]} {p.score:.2f}",
            color=col,
            fontsize=6.5,
            fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.65, pad=1, edgecolor="none"),
        )
    ax.set_title(title, fontsize=8.5, fontweight="bold")
    ax.axis("off")


def plot_prediction_and_failure_galleries(
    cfg: dict[str, Any],
    test_tiles: list[dict[str, Any]],
    gt_records: list[BoxRecord],
    pred_records: list[BoxRecord],
    out_overlays_path: Path,
    out_failures_path: Path,
    conf_threshold: float | None = None,
) -> tuple[Path, Path]:
    """Generate 2x3 prediction overlay panel and 1x3 honest failure-mode gallery."""
    class_names = {int(k): v for k, v in cfg["classes"].items()}
    conf_thr = (
        float(conf_threshold)
        if conf_threshold is not None
        else float(cfg["evaluation"]["conf_threshold_f1"])
    )

    gt_by_tile: dict[str, list[BoxRecord]] = {}
    for g in gt_records:
        gt_by_tile.setdefault(g.image_id, []).append(g)

    pred_by_tile: dict[str, list[BoxRecord]] = {}
    for p in pred_records:
        if p.score >= conf_thr:
            pred_by_tile.setdefault(p.image_id, []).append(p)

    # Score each test tile by TP count and Error (FP + FN) count
    tile_diagnostics: list[dict[str, Any]] = []
    for rec in test_tiles:
        tid = rec["tile_id"]
        gts = gt_by_tile.get(tid, [])
        preds = pred_by_tile.get(tid, [])
        tp = 0
        matched_gt = set()
        for p in sorted(preds, key=lambda r: r.score, reverse=True):
            best_i, best_iou = -1, 0.0
            for gi, g in enumerate(gts):
                if gi in matched_gt or g.class_id != p.class_id:
                    continue
                iou = float(
                    compute_iou_matrix(np.asarray([p.bbox]), np.asarray([g.bbox]))[0, 0]
                )
                if iou > best_iou:
                    best_iou, best_i = iou, gi
            if best_iou >= 0.50 and best_i >= 0:
                tp += 1
                matched_gt.add(best_i)
        fn = len(gts) - tp
        fp = len(preds) - tp
        tile_diagnostics.append(
            {"rec": rec, "tp": tp, "fp": fp, "fn": fn, "n_gt": len(gts), "err": fp + fn}
        )

    # Top 6 tiles with detections/GT for prediction overlay gallery
    best_tiles = sorted(
        [d for d in tile_diagnostics if d["n_gt"] > 0],
        key=lambda d: (d["tp"], -d["err"], d["n_gt"]),
        reverse=True,
    )[:6]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.0), dpi=160)
    for ax, item in zip(axes.flat, best_tiles):
        rec = item["rec"]
        tid = rec["tile_id"]
        rgb = cv2.cvtColor(cv2.imread(str(resolve_path(cfg, rec["image_path"]))), cv2.COLOR_BGR2RGB)
        _draw_tile_panel(
            ax,
            rgb,
            gt_by_tile.get(tid, []),
            pred_by_tile.get(tid, []),
            class_names,
            f"{tid} | TP={item['tp']} FP={item['fp']} FN={item['fn']}",
        )
    for ax in axes.flat[len(best_tiles):]:
        ax.axis("off")
    fig.suptitle(
        "VISTAR Prediction Overlays on Held-Out Spatial Test Tiles (Green dashed = GT, Solid = YOLOv8n)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_overlays_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_overlays_path, bbox_inches="tight")
    plt.close(fig)

    # Top 3 failure tiles (highest FP + FN) for honest failure-mode gallery
    worst_tiles = sorted(
        [d for d in tile_diagnostics if d["err"] > 0],
        key=lambda d: (d["err"], d["fn"], d["fp"]),
        reverse=True,
    )[:3]

    fig_f, axes_f = plt.subplots(1, 3, figsize=(13.5, 5.0), dpi=160)
    for ax, item in zip(axes_f.flat, worst_tiles):
        rec = item["rec"]
        tid = rec["tile_id"]
        rgb = cv2.cvtColor(cv2.imread(str(resolve_path(cfg, rec["image_path"]))), cv2.COLOR_BGR2RGB)
        mode = "Missed targets (FN)" if item["fn"] >= item["fp"] else "False alarms (FP)"
        _draw_tile_panel(
            ax,
            rgb,
            gt_by_tile.get(tid, []),
            pred_by_tile.get(tid, []),
            class_names,
            f"{tid} — {mode}\n(TP={item['tp']}, FP={item['fp']}, FN={item['fn']})",
        )
    for ax in axes_f.flat[len(worst_tiles):]:
        ax.axis("off")
    fig_f.suptitle(
        "VISTAR Failure-Mode Diagnostic Gallery (Held-Out Spatial Test Split)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig_f.savefig(out_failures_path, bbox_inches="tight")
    plt.close(fig_f)
    return out_overlays_path, out_failures_path


def plot_spectral_signature_audit(
    water_report: dict[str, Any],
    out_path: Path,
) -> Path:
    """Plot 2D NDWI vs NDVI scatter of all 284 water assets showing calibrated open-water quadrant."""
    assets = water_report.get("assets", [])
    cal = water_report.get("calibration", {})
    ndwi_thr = float(cal.get("ndwi_water_threshold", 0.26))
    ndvi_max = float(cal.get("ndvi_water_max", 0.18))

    status_styles = {
        "ACTIVE_FILLED": ("#0077B6", "o", "Active Filled (>=40%)"),
        "PARTIAL_STRESSED": ("#F4A261", "s", "Partial / Stressed (15-40%)"),
        "DRY_OR_SILTED": ("#E63946", "^", "Dry / Silted (<15%)"),
    }

    fig, ax = plt.subplots(figsize=(8.6, 5.8), dpi=160)
    # Shaded open-water physics quadrant
    ax.axvspan(ndwi_thr, 0.65, ymin=0.0, ymax=(ndvi_max - (-0.10)) / (0.45 - (-0.10)),
               color="#00B4D8", alpha=0.10, label="Calibrated Open-Water Regime")

    for st, (col, mk, lbl) in status_styles.items():
        sub = [a for a in assets if a["status"] == st]
        if not sub:
            continue
        xs = [a["mean_ndwi"] for a in sub]
        ys = [a["mean_ndvi"] for a in sub]
        sizes = [max(20.0, min(260.0, a["registered_area_ha"] * 10.0)) for a in sub]
        ax.scatter(xs, ys, s=sizes, c=col, marker=mk, alpha=0.78, edgecolors="white", linewidth=0.5, label=f"{lbl} (n={len(sub)})")

    ax.axvline(ndwi_thr, color="#0077B6", linestyle="--", linewidth=1.4, label=f"NDWI threshold = {ndwi_thr:.2f}")
    ax.axhline(ndvi_max, color="#2A9D8F", linestyle="--", linewidth=1.4, label=f"NDVI ceiling = {ndvi_max:.2f}")
    ax.axvline(0.126, color="#6C757D", linestyle=":", linewidth=1.2, label="Scene land median NDWI (0.126)")

    ax.set_xlim(0.05, 0.55)
    ax.set_ylim(-0.08, 0.38)
    ax.set_xlabel("Basin Mean NDWI  [(Green - NIR) / (Green + NIR)]", fontsize=10, fontweight="bold")
    ax.set_ylabel("Basin Mean NDVI  [(NIR - Red) / (NIR + Red)]", fontsize=10, fontweight="bold")
    ax.set_title(
        "Cartosat-3 Spectral Signature Audit of 284 Registered Water Basins\n"
        "(Bubble size proportional to polygon area; separates open water from wet paddy/weeds)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.92)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pr_and_threshold_curves(
    test_gts: list[BoxRecord],
    base_preds: list[BoxRecord],
    yolo_preds: list[BoxRecord],
    val_sweep: list[dict[str, float]],
    opt_conf: float,
    out_path: Path,
) -> Path:
    """Plot pond Precision-Recall curves (Baseline vs YOLOv8n) and Val F1 threshold sweep."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=160)

    # Panel 1: pond (class_id=0) Precision-Recall curve on held-out test split
    ax0 = axes[0]
    n_pond_gt = sum(1 for g in test_gts if g.class_id == 0)
    r_b, p_b, ap_b = compute_class_pr_curve(test_gts, base_preds, class_id=0, iou_threshold=0.50)
    r_y, p_y, ap_y = compute_class_pr_curve(test_gts, yolo_preds, class_id=0, iou_threshold=0.50)
    if len(r_b) > 0:
        ax0.plot(r_b, p_b, color="#6C757D", linewidth=2.0, linestyle="--", label=f"Spectral-Morph Baseline (AP@50 = {ap_b:.3f})")
    if len(r_y) > 0:
        ax0.plot(r_y, p_y, color="#1D3557", linewidth=2.4, label=f"YOLOv8n Trained (AP@50 = {ap_y:.3f})")
    ax0.set_xlim(0.0, 1.0)
    ax0.set_ylim(0.0, 1.05)
    ax0.set_xlabel("Recall (IoU >= 0.50)", fontsize=9.5, fontweight="bold")
    ax0.set_ylabel("Precision", fontsize=9.5, fontweight="bold")
    ax0.set_title(f"Held-Out Test Precision-Recall Curve (pond, n={n_pond_gt})", fontsize=10.5, fontweight="bold")
    ax0.grid(linestyle=":", alpha=0.5)
    ax0.legend(fontsize=8.5, loc="upper right")

    # Panel 2: Leak-free Validation F1 vs Confidence Threshold Sweep
    ax1 = axes[1]
    if val_sweep:
        confs = [row["conf"] for row in val_sweep]
        mf1 = [row["micro_f1"] for row in val_sweep]
        mp = [row["micro_precision"] for row in val_sweep]
        mr = [row["micro_recall"] for row in val_sweep]
        ax1.plot(confs, mf1, color="#1D3557", linewidth=2.4, marker="o", markersize=4, label="Val Micro-F1")
        ax1.plot(confs, mp, color="#2A9D8F", linewidth=1.6, linestyle="--", label="Val Micro-Precision")
        ax1.plot(confs, mr, color="#E76F51", linewidth=1.6, linestyle=":", label="Val Micro-Recall")
        ax1.axvline(0.25, color="#6C757D", linestyle="--", linewidth=1.2, label="Default conf = 0.25")
        ax1.axvline(opt_conf, color="#E63946", linestyle="-", linewidth=1.6, label=f"Val-optimal conf = {opt_conf:.3f}")
    ax1.set_xlim(0.04, 0.46)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xlabel("Confidence Threshold", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Score (Held-Out Val Split)", fontsize=9.5, fontweight="bold")
    ax1.set_title("Leak-Free Confidence Threshold Calibration (Val Split)", fontsize=10.5, fontweight="bold")
    ax1.grid(linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.0, loc="upper right")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_onnx_latency_benchmark(
    onnx_report: dict[str, Any],
    out_path: Path,
) -> Path:
    """Plot apples-to-apples End-to-End CPU Latency and Model Size vs mAP@50."""
    pt = onnx_report["pytorch_fp32"]
    fp32 = onnx_report["onnx_fp32"]
    int8 = onnx_report.get("onnx_int8", {})

    labels = ["PyTorch FP32\n(.pt)", "ONNX Runtime\nFP32"]
    mean_ms = [pt["latency"]["mean_ms"], fp32["latency"]["mean_ms"]]
    p95_ms = [pt["latency"]["p95_ms"], fp32["latency"]["p95_ms"]]
    sizes_mb = [pt["size_mb"], fp32["size_mb"]]
    maps = [pt["mAP50"], fp32["mAP50"]]
    colors = ["#457B9D", "#1D3557"]

    if int8.get("kept"):
        labels.append("ONNX Runtime\nINT8 (dyn)")
        mean_ms.append(int8["latency"]["mean_ms"])
        p95_ms.append(int8["latency"]["p95_ms"])
        sizes_mb.append(int8["size_mb"])
        maps.append(int8["mAP50"])
        colors.append("#2A9D8F")

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=160)

    # Panel 1: End-to-end latency (mean + p95)
    ax0 = axes[0]
    w = 0.34
    b1 = ax0.bar(x - w / 2, mean_ms, width=w, color=colors, label="Mean Latency (ms)")
    b2 = ax0.bar(x + w / 2, p95_ms, width=w, color=colors, alpha=0.45, edgecolor="black", linewidth=0.8, label="p95 Tail Latency (ms)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=9)
    ax0.set_ylabel("End-to-End CPU Latency (ms / tile)", fontsize=9.5, fontweight="bold")
    ax0.set_title("Apples-to-Apples End-to-End CPU Inference Latency", fontsize=10.5, fontweight="bold")
    ax0.set_ylim(0, max(p95_ms) * 1.22)
    ax0.grid(axis="y", linestyle=":", alpha=0.5)
    ax0.legend(fontsize=8.5)

    # Panel 2: Model footprint (MB) annotated with Test mAP@50
    ax1 = axes[1]
    bars = ax1.bar(x, sizes_mb, width=0.46, color=colors)
    for bar, sz, mp in zip(bars, sizes_mb, maps):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            sz + 0.35,
            f"{sz:.2f} MB\n(mAP@50={mp:.4f})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Model Disk Size (MB)", fontsize=9.5, fontweight="bold")
    ax1.set_title("Edge Model Footprint & Accuracy Fidelity", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, max(sizes_mb) * 1.28)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pond_spatial_health_map(
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    water_report: dict[str, Any],
    out_path: Path,
) -> Path:
    """Plot all 284 audited water assets spatially over the Cartosat-3 Vizianagaram swath."""
    scene_dir = resolve_path(cfg, cfg["paths"]["raw_scene_dir"])
    preview_path = scene_dir / "BAND.jpg"
    H, W = manifest["scene_shape"]
    tile_map = {t["tile_id"]: t for t in manifest["tiles"]}

    fig, ax = plt.subplots(figsize=(9.0, 8.2), dpi=160)
    if preview_path.exists():
        img = cv2.cvtColor(cv2.imread(str(preview_path)), cv2.COLOR_BGR2RGB)
        ax.imshow(img, extent=[0, W, H, 0], alpha=0.80)
    else:
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_facecolor("#111418")

    status_styles = {
        "ACTIVE_FILLED": ("#00B4D8", "Active Filled (>=40% water)"),
        "PARTIAL_STRESSED": ("#F4A261", "Partial / Stressed (15-40%)"),
        "DRY_OR_SILTED": ("#E63946", "Critical: Dry / Silted (<15%)"),
    }
    for st, (col, lbl) in status_styles.items():
        sub = [a for a in water_report.get("assets", []) if a["status"] == st]
        xs, ys, sz = [], [], []
        for a in sub:
            rec = tile_map.get(a["tile_id"])
            if rec is None:
                continue
            bx1, by1, bx2, by2 = a["bbox"]
            xs.append(rec["x0"] + 0.5 * (bx1 + bx2))
            ys.append(rec["y0"] + 0.5 * (by1 + by2))
            sz.append(max(24.0, min(320.0, a["registered_area_ha"] * 18.0)))
        if xs:
            ax.scatter(xs, ys, s=sz, c=col, alpha=0.85, edgecolors="black", linewidth=0.6, label=f"{lbl} (n={len(xs)})")

    ax.legend(loc="upper right", framealpha=0.92, fontsize=9)
    ax.set_title(
        "Spatial Health Map of 284 Registered Irrigation Tanks — Vizianagaram\n"
        "(Cartosat-3 MX 30-Oct-2020; polygon-exact NDWI/NDVI audit, bubble size = area in ha)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Scene X (pixels, UTM 44N Easting)")
    ax.set_ylabel("Scene Y (pixels, UTM 44N Northing)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
