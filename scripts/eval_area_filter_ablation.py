#!/usr/bin/env python3
"""Post-hoc minimum-area filter ablation on VISTAR Cartosat-3 held-out test tiles.

Tests dropping tiny false-positive predictions (< min_area_m2) at IoU >= 0.50, conf >= 0.25.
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
OUT_JSON = ROOT / "outputs" / "reports" / "area_filter_ablation.json"

GSD_M = 1.1
IMG_SIZE = 512
CONF_THRES = 0.25
IOU_THRES = 0.50


def xywh_to_xyxy(cx: float, cy: float, w: float, h: float, img_w: int, img_h: int) -> np.ndarray:
    return np.array(
        [(cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h],
        dtype=np.float64,
    )


def iou_box(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = aa + ab - inter
    return float(inter / denom) if denom > 0 else 0.0


def box_area_m2(box: np.ndarray) -> float:
    return float(max(0.0, box[2] - box[0]) * GSD_M * max(0.0, box[3] - box[1]) * GSD_M)


def main() -> None:
    imgs = sorted(list(IMG_DIR.glob("*.png")) + list(IMG_DIR.glob("*.jpg")))
    model = YOLO(str(MODEL_PATH))

    tiles = []
    for img_path in imgs:
        lbl_path = LBL_DIR / f"{img_path.stem}.txt"
        res = model.predict(str(img_path), imgsz=IMG_SIZE, conf=CONF_THRES, verbose=False)[0]
        ih, iw = res.orig_shape
        gts = []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    _, cx, cy, w, h = map(float, parts[:5])
                    gts.append(xywh_to_xyxy(cx, cy, w, h, iw, ih))
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box, cf in sorted(zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()), key=lambda z: -float(z[1])):
                preds.append((float(cf), box.astype(np.float64), box_area_m2(box)))
        tiles.append((gts, preds))

    sweep = []
    for min_area in [0, 1500, 2000, 2500, 3000, 4000]:
        tp = fp = fn = 0
        for gts, preds in tiles:
            kept = [(cf, b) for cf, b, a in preds if a >= min_area]
            matched = set()
            for _, pbox in kept:
                best_iou, best_gi = 0.0, -1
                for gi, gbox in enumerate(gts):
                    if gi in matched:
                        continue
                    v = iou_box(pbox, gbox)
                    if v > best_iou:
                        best_iou, best_gi = v, gi
                if best_iou >= IOU_THRES and best_gi >= 0:
                    tp += 1
                    matched.add(best_gi)
                else:
                    fp += 1
            fn += len(gts) - len(matched)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        sweep.append(
            {
                "min_area_m2": min_area,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "n_pred": tp + fp,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )

    payload = {
        "schema_version": "1.0",
        "data_mode": "REAL_CARTOSAT3_HELD_OUT_TEST_TILES",
        "n_test_tiles": len(imgs),
        "n_gt_ponds": sum(len(g) for g, _ in tiles),
        "conf_thres": CONF_THRES,
        "iou_thres": IOU_THRES,
        "sweep": sweep,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
