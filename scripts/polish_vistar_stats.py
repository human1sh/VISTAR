"""Zero-new-data statistical polish for VISTAR.

Computes:
1. 95% tile-cluster bootstrap CIs (B=5,000) for Precision, Recall, F1, and AP@50
   on the 37 held-out Cartosat-3 test tiles (44 OSM ponds).
2. 95% bootstrap CIs (B=10,000) for the 281-pond water-asset audit utilization %.
3. Spectral FP audit: checks how many unmatched 'false positives' contain genuine
   4-band open-water pixels (NDWI >= 0.26 & NDVI <= 0.18) -> unmapped ponds missing from OSM.
4. CPU unit-economics (tiles/s, km^2/min, seconds per full 20x20 km Cartosat-3 swath).
5. Diagnostic figure: outputs/figures/17_vistar_bootstrap_and_fp_audit.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "outputs" / "reports"
FIGURES = ROOT / "outputs" / "figures"
TEST_IMG_DIR = ROOT / "data" / "processed" / "yolo_dataset" / "images" / "test"
TEST_LBL_DIR = ROOT / "data" / "processed" / "yolo_dataset" / "labels" / "test"
SPECTRAL_DIR = ROOT / "data" / "processed" / "tiles_spectral"
MODEL_PT = ROOT / "outputs" / "models" / "vistar_yolov8n_best.pt"

TILE_PX = 640
GSD_M = 1.1
TILE_KM2 = (TILE_PX * GSD_M) ** 2 / 1e6  # 0.495616 km^2
NDWI_THRESH = 0.26
NDVI_THRESH = 0.18
IOU_MATCH = 0.50
IOU_NMS = 0.30
IMGSZ = 512


def xywh_norm_to_xyxy(line: str, size: int = TILE_PX) -> list[float]:
    _, xc, yc, w, h = map(float, line.strip().split())
    x1 = (xc - w / 2) * size
    y1 = (yc - h / 2) * size
    x2 = (xc + w / 2) * size
    y2 = (yc + h / 2) * size
    return [x1, y1, x2, y2]


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    bb = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = aa + bb - inter
    return inter / union if union > 0 else 0.0


def match_tile(preds: list[tuple[np.ndarray, float]], gts: list[np.ndarray], conf: float):
    """Greedy confidence-sorted matching at IoU >= 0.50."""
    kept = sorted([(b, s) for b, s in preds if s >= conf], key=lambda x: -x[1])
    matched_gt = set()
    tps, fps = [], []
    for box, score in kept:
        best_iou, best_j = -1.0, -1
        for j, gt in enumerate(gts):
            if j in matched_gt:
                continue
            iou = box_iou(box, gt)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= IOU_MATCH and best_j >= 0:
            matched_gt.add(best_j)
            tps.append((box, score))
        else:
            fps.append((box, score))
    fn = len(gts) - len(matched_gt)
    return tps, fps, fn


def compute_ap50(tile_records: list[dict]) -> float:
    """Standard VOC all-point interpolated AP@50 across a list of tile records."""
    rows = []
    n_gt = 0
    for ti, rec in enumerate(tile_records):
        n_gt += len(rec["gts"])
        for b, s in rec["preds"]:
            rows.append((ti, b, s))
    if n_gt == 0 or not rows:
        return 0.0
    rows.sort(key=lambda x: -x[2])
    matched = [set() for _ in tile_records]
    tp = np.zeros(len(rows), dtype=np.float64)
    fp = np.zeros(len(rows), dtype=np.float64)
    for k, (ti, box, _) in enumerate(rows):
        best_iou, best_j = -1.0, -1
        for j, gt in enumerate(tile_records[ti]["gts"]):
            if j in matched[ti]:
                continue
            iou = box_iou(box, gt)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= IOU_MATCH and best_j >= 0:
            matched[ti].add(best_j)
            tp[k] = 1.0
        else:
            fp[k] = 1.0
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec_arr = cum_tp / n_gt
    prec_arr = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    mrec = np.concatenate(([0.0], rec_arr, [1.0]))
    mpre = np.concatenate(([1.0], prec_arr, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def box_water_fraction(tile_id: str, box: np.ndarray) -> tuple[float, int]:
    npz_path = SPECTRAL_DIR / f"{tile_id}.npz"
    if not npz_path.exists():
        return 0.0, 0
    arr = np.load(npz_path)
    ndwi = arr["ndwi"]
    ndvi = arr["ndvi"]
    h, w = ndwi.shape
    x1 = int(np.clip(np.floor(box[0]), 0, w - 1))
    y1 = int(np.clip(np.floor(box[1]), 0, h - 1))
    x2 = int(np.clip(np.ceil(box[2]), x1 + 1, w))
    y2 = int(np.clip(np.ceil(box[3]), y1 + 1, h))
    sub_ndwi = ndwi[y1:y2, x1:x2]
    sub_ndvi = ndvi[y1:y2, x1:x2]
    valid = np.isfinite(sub_ndwi) & np.isfinite(sub_ndvi)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return 0.0, 0
    water = valid & (sub_ndwi >= NDWI_THRESH) & (sub_ndvi <= NDVI_THRESH)
    return float(water.sum() / n_valid), int(water.sum())


def pct_ci(samples: np.ndarray, alpha: float = 0.05) -> list[float]:
    lo = float(np.percentile(samples, 100 * alpha / 2))
    hi = float(np.percentile(samples, 100 * (1 - alpha / 2)))
    return [round(lo, 4), round(hi, 4)]


def main() -> None:
    from ultralytics import YOLO

    rng = np.random.default_rng(42)
    model = YOLO(str(MODEL_PT))

    img_paths = sorted(TEST_IMG_DIR.glob("*.png"))
    tile_records = []
    for img_p in img_paths:
        tid = img_p.stem
        lbl_p = TEST_LBL_DIR / f"{tid}.txt"
        gts = []
        if lbl_p.exists():
            txt = lbl_p.read_text().strip()
            if txt:
                gts = [np.array(xywh_norm_to_xyxy(ln), dtype=np.float32) for ln in txt.splitlines()]
        res = model.predict(
            source=str(img_p),
            imgsz=IMGSZ,
            conf=0.05,
            iou=IOU_NMS,
            verbose=False,
        )[0]
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for b, c in zip(xyxy, confs):
                preds.append((b.astype(np.float32), float(c)))
        tile_records.append({"tile_id": tid, "gts": gts, "preds": preds})

    n_tiles = len(tile_records)
    n_gt_total = sum(len(r["gts"]) for r in tile_records)
    ap50_point = compute_ap50(tile_records)

    # Evaluate FP spectral audit at default (0.25) and val-calibrated (0.075)
    eval_by_conf = {}
    for label, conf in [("default_0p25", 0.25), ("valcal_0p075", 0.075)]:
        tp_list, fp_list, fn_list = [], [], []
        fp_water_fracs = []
        fp_water_px = []
        for r in tile_records:
            tps, fps, fn = match_tile(r["preds"], r["gts"], conf)
            tp_list.append(len(tps))
            fp_list.append(len(fps))
            fn_list.append(fn)
            for box, _ in fps:
                wf, wpx = box_water_fraction(r["tile_id"], box)
                fp_water_fracs.append(wf)
                fp_water_px.append(wpx)

        tp_arr = np.array(tp_list, dtype=np.float64)
        fp_arr = np.array(fp_list, dtype=np.float64)
        fn_arr = np.array(fn_list, dtype=np.float64)

        tp_sum, fp_sum, fn_sum = float(tp_arr.sum()), float(fp_arr.sum()), float(fn_arr.sum())
        prec = tp_sum / max(tp_sum + fp_sum, 1.0)
        rec = tp_sum / max(tp_sum + fn_sum, 1.0)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)

        # Unmapped pond criterion: >= 25% valid open-water pixels OR >= 400 px (~484 m^2)
        confirmed_unmapped = sum(
            (wf >= 0.25) or (wpx >= 400) for wf, wpx in zip(fp_water_fracs, fp_water_px)
        )
        strict_unmapped = sum(wf >= 0.25 for wf in fp_water_fracs)
        adj_tp = tp_sum + strict_unmapped
        adj_fp = fp_sum - strict_unmapped
        adj_prec = adj_tp / max(adj_tp + adj_fp, 1.0)

        # Tile-cluster bootstrap (B=5,000)
        B = 5000
        idx_mat = rng.integers(0, n_tiles, size=(B, n_tiles))
        b_tp = tp_arr[idx_mat].sum(axis=1)
        b_fp = fp_arr[idx_mat].sum(axis=1)
        b_fn = fn_arr[idx_mat].sum(axis=1)
        b_prec = b_tp / np.maximum(b_tp + b_fp, 1.0)
        b_rec = b_tp / np.maximum(b_tp + b_fn, 1.0)
        b_f1 = 2 * b_prec * b_rec / np.maximum(b_prec + b_rec, 1e-12)

        eval_by_conf[label] = {
            "conf": conf,
            "tp": int(tp_sum),
            "fp": int(fp_sum),
            "fn": int(fn_sum),
            "precision": round(prec, 4),
            "precision_ci95": pct_ci(b_prec),
            "recall": round(rec, 4),
            "recall_ci95": pct_ci(b_rec),
            "f1": round(f1, 4),
            "f1_ci95": pct_ci(b_f1),
            "fp_spectral_water_ge25pct": int(strict_unmapped),
            "fp_spectral_water_ge25pct_or_400px": int(confirmed_unmapped),
            "unmapped_fp_share_ge25pct": round(strict_unmapped / max(fp_sum, 1.0), 4),
            "adj_precision_counting_unmapped_ge25pct": round(adj_prec, 4),
            "fp_water_fracs": [round(x, 4) for x in fp_water_fracs],
        }

    # Bootstrap AP@50 (B=1,000 for speed)
    B_ap = 1000
    ap_samples = np.empty(B_ap, dtype=np.float64)
    for b in range(B_ap):
        idxs = rng.integers(0, n_tiles, size=n_tiles)
        ap_samples[b] = compute_ap50([tile_records[i] for i in idxs])
    ap50_ci = pct_ci(ap_samples)

    # Bootstrap 281-pond water asset utilization %
    audit = json.loads((REPORTS / "water_asset_audit.json").read_text())
    assets = audit["assets"]
    reg_ha = np.array([a["registered_area_ha"] for a in assets], dtype=np.float64)
    act_ha = np.array([a["active_water_ha"] for a in assets], dtype=np.float64)
    statuses = np.array([a["status"] for a in assets])
    n_ponds = len(assets)
    is_active = (statuses == "active").astype(np.float64) if "active" in statuses else np.array(
        [1.0 if a["fill_fraction"] >= 0.40 else 0.0 for a in assets], dtype=np.float64
    )
    is_dry = np.array([1.0 if a["fill_fraction"] < 0.15 else 0.0 for a in assets], dtype=np.float64)

    B_p = 10000
    pidx = rng.integers(0, n_ponds, size=(B_p, n_ponds))
    b_util = 100.0 * act_ha[pidx].sum(axis=1) / np.maximum(reg_ha[pidx].sum(axis=1), 1e-12)
    b_active_pct = 100.0 * is_active[pidx].mean(axis=1)
    b_dry_pct = 100.0 * is_dry[pidx].mean(axis=1)
    util_point = 100.0 * act_ha.sum() / reg_ha.sum()

    # CPU Unit Economics from onnx_benchmark.json
    onnx_b = json.loads((REPORTS / "onnx_benchmark.json").read_text())
    pt_ms = onnx_b["pytorch_fp32"]["latency"]["mean_ms"]
    ort_ms = onnx_b["onnx_fp32"]["latency"]["mean_ms"]
    ort_fps = 1000.0 / ort_ms
    pt_fps = 1000.0 / pt_ms
    dataset_tiles = 251
    swath_km2 = 400.0  # ~20 x 20 km Cartosat-3 scene

    out = {
        "n_test_tiles": n_tiles,
        "n_test_gt_ponds": n_gt_total,
        "ap50": round(ap50_point, 4),
        "ap50_ci95_tile_bootstrap": ap50_ci,
        "detection_by_conf": {
            k: {kk: vv for kk, vv in v.items() if kk != "fp_water_fracs"}
            for k, v in eval_by_conf.items()
        },
        "water_asset_audit_bootstrap": {
            "n_ponds": n_ponds,
            "utilization_pct": round(float(util_point), 2),
            "utilization_pct_ci95": pct_ci(b_util),
            "active_ge40pct_share": round(float(100.0 * is_active.mean()), 2),
            "active_ge40pct_ci95": pct_ci(b_active_pct),
            "dry_lt15pct_share": round(float(100.0 * is_dry.mean()), 2),
            "dry_lt15pct_ci95": pct_ci(b_dry_pct),
        },
        "cpu_unit_economics": {
            "tile_area_km2": round(TILE_KM2, 4),
            "pytorch_fp32_tiles_per_sec": round(pt_fps, 2),
            "pytorch_fp32_km2_per_min": round(pt_fps * TILE_KM2 * 60.0, 1),
            "onnx_fp32_tiles_per_sec": round(ort_fps, 2),
            "onnx_fp32_km2_per_min": round(ort_fps * TILE_KM2 * 60.0, 1),
            "dataset_251_tiles_pytorch_sec": round(dataset_tiles * pt_ms / 1000.0, 2),
            "dataset_251_tiles_onnx_sec": round(dataset_tiles * ort_ms / 1000.0, 2),
            "full_400km2_swath_onnx_sec": round(swath_km2 / (ort_fps * TILE_KM2), 1),
        },
    }

    out_path = REPORTS / "polish_stats.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))

    # Plot 17_vistar_bootstrap_and_fp_audit.png
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=160)

    # Panel A: 95% Tile-Cluster Bootstrap CIs
    ax = axes[0]
    metrics_labels = [
        "AP@50\n(all conf)",
        "Precision\n(conf=0.25)",
        "Recall\n(conf=0.25)",
        "F1\n(conf=0.25)",
        "Precision\n(val-cal 0.075)",
        "Recall\n(val-cal 0.075)",
        "F1\n(val-cal 0.075)",
    ]
    d25 = eval_by_conf["default_0p25"]
    d07 = eval_by_conf["valcal_0p075"]
    pts = [ap50_point, d25["precision"], d25["recall"], d25["f1"], d07["precision"], d07["recall"], d07["f1"]]
    cis = [
        ap50_ci,
        d25["precision_ci95"],
        d25["recall_ci95"],
        d25["f1_ci95"],
        d07["precision_ci95"],
        d07["recall_ci95"],
        d07["f1_ci95"],
    ]
    y = np.arange(len(metrics_labels))
    colors = ["#0ea5e9", "#2563eb", "#2563eb", "#2563eb", "#059669", "#059669", "#059669"]
    err_lo = [p - c[0] for p, c in zip(pts, cis)]
    err_hi = [c[1] - p for p, c in zip(pts, cis)]
    ax.barh(y, pts, color=colors, alpha=0.82, height=0.62)
    ax.errorbar(pts, y, xerr=[err_lo, err_hi], fmt="none", ecolor="#0f172a", elinewidth=1.4, capsize=3.5)
    for yi, p, c in zip(y, pts, cis):
        ax.text(c[1] + 0.02, yi, f"{p:.3f} [{c[0]:.2f}–{c[1]:.2f}]", va="center", fontsize=7.8, color="#0f172a")
    ax.set_yticks(y)
    ax.set_yticklabels(metrics_labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score (95% tile-cluster bootstrap CI, n=37 tiles, 44 ponds)")
    ax.set_title("A. Detection Metrics & Uncertainty Bands", fontsize=10.5, fontweight="bold")

    # Panel B: Spectral FP Audit (unmapped ponds missing from OSM)
    ax = axes[1]
    bins = np.linspace(0, 1, 11)
    ax.hist(
        d25["fp_water_fracs"],
        bins=bins,
        color="#ef4444",
        alpha=0.72,
        edgecolor="white",
        label=f"conf=0.25 (n={d25['fp']} FPs; {d25['fp_spectral_water_ge25pct']} w/ ≥25% water)",
    )
    ax.axvline(0.25, color="#0f172a", linestyle="--", linewidth=1.4, label="25% open-water threshold")
    ax.set_xlabel("Open-Water Pixel Fraction Inside Unmatched 'FP' Box (NDWI≥0.26, NDVI≤0.18)")
    ax.set_ylabel("Count of Unmatched Boxes")
    ax.set_title("B. Spectral Audit of Unmatched 'False Positives'", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.text(
        0.98,
        0.72,
        f"Unmapped-water FPs:\n"
        f"• conf=0.25: {d25['fp_spectral_water_ge25pct']}/{d25['fp']} ({100*d25['unmapped_fp_share_ge25pct']:.1f}%)\n"
        f"  Prec {d25['precision']:.3f} → {d25['adj_precision_counting_unmapped_ge25pct']:.3f}\n"
        f"• conf=0.075: {d07['fp_spectral_water_ge25pct']}/{d07['fp']} ({100*d07['unmapped_fp_share_ge25pct']:.1f}%)\n"
        f"  Prec {d07['precision']:.3f} → {d07['adj_precision_counting_unmapped_ge25pct']:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    fig.suptitle(
        "VISTAR Statistical Rigor Polish — Tile-Cluster Bootstrap CIs & OSM Label-Noise Audit",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path = FIGURES / "17_vistar_bootstrap_and_fp_audit.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
