#!/usr/bin/env python3
"""Area-binned pond recall & precision on held-out Cartosat-3 test tiles (VISTAR).

Runs outputs/models/vistar_yolov8n_best.pt on data/processed/yolo_dataset/images/test
and matches detections against labels/test at IoU >= 0.50, binned by GT pond area (m^2).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "processed" / "yolo_dataset" / "images" / "test"
LBL_DIR = ROOT / "data" / "processed" / "yolo_dataset" / "labels" / "test"
MODEL_PATH = ROOT / "outputs" / "models" / "vistar_yolov8n_best.pt"
OUT_JSON = ROOT / "outputs" / "reports" / "area_binned_recall.json"

GSD_M = 1.1  # Cartosat-3 MX pixel size (m)
IMG_SIZE = 512
CONF_THRES = 0.25
IOU_THRES = 0.50

BINS = [
    ("small (<2,500 m2)", 0.0, 2500.0),
    ("medium (2,500-10,000 m2)", 2500.0, 10000.0),
    ("large (>=10,000 m2)", 10000.0, float("inf")),
]


def xywh_to_xyxy(cx: float, cy: float, w: float, h: float, img_w: int, img_h: int) -> np.ndarray:
    return np.array(
        [
            (cx - w / 2) * img_w,
            (cy - h / 2) * img_h,
            (cx + w / 2) * img_w,
            (cy + h / 2) * img_h,
        ],
        dtype=np.float64,
    )


def iou_box(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = aa + ab - inter
    return float(inter / denom) if denom > 0 else 0.0


def box_area_m2(box: np.ndarray) -> float:
    w_m = max(0.0, box[2] - box[0]) * GSD_M
    h_m = max(0.0, box[3] - box[1]) * GSD_M
    return float(w_m * h_m)


def main() -> None:
    imgs = sorted(list(IMG_DIR.glob("*.png")) + list(IMG_DIR.glob("*.jpg")))
    if not imgs:
        raise FileNotFoundError(f"No test images found in {IMG_DIR}")

    model = YOLO(str(MODEL_PATH))

    gt_records: list[dict] = []
    pred_records: list[dict] = []

    for img_path in imgs:
        lbl_path = LBL_DIR / f"{img_path.stem}.txt"
        res = model.predict(str(img_path), imgsz=IMG_SIZE, conf=CONF_THRES, verbose=False)[0]
        img_h, img_w = res.orig_shape
        gts: list[np.ndarray] = []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    _, cx, cy, w, h = map(float, parts[:5])
                    gts.append(xywh_to_xyxy(cx, cy, w, h, img_w, img_h))
        preds: list[tuple[float, np.ndarray]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for box, cf in sorted(zip(xyxy, confs), key=lambda z: -float(z[1])):
                preds.append((float(cf), box.astype(np.float64)))

        matched_gt = set()
        for cf, pbox in preds:
            best_iou = 0.0
            best_gi = -1
            for gi, gbox in enumerate(gts):
                if gi in matched_gt:
                    continue
                val = iou_box(pbox, gbox)
                if val > best_iou:
                    best_iou = val
                    best_gi = gi
            is_tp = best_iou >= IOU_THRES and best_gi >= 0
            if is_tp:
                matched_gt.add(best_gi)
            pred_records.append(
                {
                    "tile": img_path.stem,
                    "conf": cf,
                    "area_m2": box_area_m2(pbox),
                    "is_tp": is_tp,
                }
            )

        for gi, gbox in enumerate(gts):
            gt_records.append(
                {
                    "tile": img_path.stem,
                    "area_m2": box_area_m2(gbox),
                    "detected": gi in matched_gt,
                }
            )

    bin_results = []
    for name, lo, hi in BINS:
        gt_b = [g for g in gt_records if lo <= g["area_m2"] < hi]
        pr_b = [p for p in pred_records if lo <= p["area_m2"] < hi]
        n_gt = len(gt_b)
        tp_gt = sum(1 for g in gt_b if g["detected"])
        n_pred = len(pr_b)
        tp_pred = sum(1 for p in pr_b if p["is_tp"])
        rec = tp_gt / n_gt if n_gt else None
        prec = tp_pred / n_pred if n_pred else None
        f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
        bin_results.append(
            {
                "bin": name,
                "n_gt": n_gt,
                "n_gt_detected": tp_gt,
                "recall": round(rec, 4) if rec is not None else None,
                "n_pred": n_pred,
                "n_pred_tp": tp_pred,
                "precision": round(prec, 4) if prec is not None else None,
                "f1": round(f1, 4) if f1 is not None else None,
            }
        )

    n_gt_all = len(gt_records)
    tp_all = sum(1 for g in gt_records if g["detected"])
    n_pred_all = len(pred_records)
    tp_pred_all = sum(1 for p in pred_records if p["is_tp"])
    rec_all = tp_all / n_gt_all if n_gt_all else 0.0
    prec_all = tp_pred_all / n_pred_all if n_pred_all else 0.0
    f1_all = (2 * prec_all * rec_all / (prec_all + rec_all)) if (prec_all + rec_all) > 0 else 0.0

    payload = {
        "schema_version": "1.0",
        "data_mode": "REAL_CARTOSAT3_HELD_OUT_TEST_TILES",
        "model": str(MODEL_PATH.relative_to(ROOT)),
        "n_test_tiles": len(imgs),
        "n_gt_ponds": n_gt_all,
        "conf_thres": CONF_THRES,
        "iou_thres": IOU_THRES,
        "gsd_m": GSD_M,
        "overall": {
            "n_gt": n_gt_all,
            "n_gt_detected": tp_all,
            "recall": round(rec_all, 4),
            "n_pred": n_pred_all,
            "n_pred_tp": tp_pred_all,
            "precision": round(prec_all, 4),
            "f1": round(f1_all, 4),
        },
        "area_bins": bin_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
