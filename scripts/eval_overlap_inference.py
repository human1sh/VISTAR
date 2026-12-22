#!/usr/bin/env python3
"""Compare single-pass inference vs. multi-scale/cropped overlapping inference on VISTAR test tiles.

Evaluates on the exact 37 held-out Cartosat-3 640x640 test tiles (44 GT ponds)
with the <2,500 m^2 min-area filter enabled, reporting overall & large-pond recall.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "processed" / "yolo_dataset" / "images" / "test"
LBL_DIR = ROOT / "data" / "processed" / "yolo_dataset" / "labels" / "test"
MODEL_PATH = ROOT / "outputs" / "models" / "vistar_yolov8n_best.pt"
OUT_JSON = ROOT / "outputs" / "reports" / "overlap_inference_ablation.json"

GSD_M = 1.1
CONF_THRES = 0.25
IOU_THRES = 0.50
MIN_AREA_M2 = 2500.0


def xywh_to_xyxy(cx, cy, w, h, iw, ih):
    return np.array([(cx - w / 2) * iw, (cy - h / 2) * ih, (cx + w / 2) * iw, (cy + h / 2) * ih], dtype=np.float64)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / (aa + ab - inter)) if (aa + ab - inter) > 0 else 0.0


def nms(preds: list[tuple[float, np.ndarray]], iou_thr: float = 0.45):
    preds = sorted(preds, key=lambda z: -z[0])
    keep = []
    for cf, box in preds:
        if all(iou(box, kb) < iou_thr for _, kb in keep):
            keep.append((cf, box))
    return keep


def area_m2(box):
    return float(max(0.0, box[2] - box[0]) * GSD_M * max(0.0, box[3] - box[1]) * GSD_M)


def eval_preds(tiles_gt, tiles_pred, min_area):
    tp = fp = fn = lg_gt = lg_tp = 0
    for gts, preds in zip(tiles_gt, tiles_pred):
        kept = [(c, b) for c, b in preds if area_m2(b) >= min_area]
        matched = set()
        for _, pbox in kept:
            best_i, best_g = 0.0, -1
            for gi, gb in enumerate(gts):
                if gi in matched:
                    continue
                v = iou(pbox, gb)
                if v > best_i:
                    best_i, best_g = v, gi
            if best_i >= IOU_THRES and best_g >= 0:
                tp += 1
                matched.add(best_g)
            else:
                fp += 1
        fn += len(gts) - len(matched)
        for gi, gb in enumerate(gts):
            if area_m2(gb) >= 10000.0:
                lg_gt += 1
                if gi in matched:
                    lg_tp += 1
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
        "large_pond_recall": round(lg_tp / lg_gt, 4) if lg_gt else None,
        "large_tp_of_gt": f"{lg_tp}/{lg_gt}",
    }


def main() -> None:
    imgs = sorted(list(IMG_DIR.glob("*.png")) + list(IMG_DIR.glob("*.jpg")))
    model = YOLO(str(MODEL_PATH))

    gts_all, p_512, p_640, p_multiscale = [], [], [], []
    for img_path in imgs:
        img = cv2.imread(str(img_path))
        ih, iw = img.shape[:2]
        lbl_path = LBL_DIR / f"{img_path.stem}.txt"
        gts = []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    _, cx, cy, w, h = map(float, parts[:5])
                    gts.append(xywh_to_xyxy(cx, cy, w, h, iw, ih))
        gts_all.append(gts)

        # Single-pass 512 (baseline)
        r1 = model.predict(img, imgsz=512, conf=CONF_THRES, verbose=False)[0]
        b1 = [(float(c), b.astype(np.float64)) for b, c in zip(r1.boxes.xyxy.cpu().numpy(), r1.boxes.conf.cpu().numpy())] if r1.boxes is not None and len(r1.boxes) else []
        p_512.append(b1)

        # Native 640 single-pass
        r2 = model.predict(img, imgsz=640, conf=CONF_THRES, verbose=False)[0]
        b2 = [(float(c), b.astype(np.float64)) for b, c in zip(r2.boxes.xyxy.cpu().numpy(), r2.boxes.conf.cpu().numpy())] if r2.boxes is not None and len(r2.boxes) else []
        p_640.append(b2)

        # Multi-scale + 4 overlapping 512x512 sub-crops (20% shift) fused with NMS
        bag = list(b1) + list(b2)
        for ox, oy in [(0, 0), (iw - 512, 0), (0, ih - 512), (iw - 512, ih - 512)]:
            crop = img[oy : oy + 512, ox : ox + 512]
            rc = model.predict(crop, imgsz=512, conf=CONF_THRES, verbose=False)[0]
            if rc.boxes is not None and len(rc.boxes):
                for b, c in zip(rc.boxes.xyxy.cpu().numpy(), rc.boxes.conf.cpu().numpy()):
                    shifted = b.astype(np.float64) + np.array([ox, oy, ox, oy], dtype=np.float64)
                    bag.append((float(c), shifted))
        p_multiscale.append(nms(bag, iou_thr=0.45))

    payload = {
        "schema_version": "1.0",
        "data_mode": "REAL_CARTOSAT3_HELD_OUT_TEST_TILES",
        "n_test_tiles": len(imgs),
        "n_gt_ponds": sum(len(g) for g in gts_all),
        "min_area_filter_m2": MIN_AREA_M2,
        "results": {
            "single_512_raw": eval_preds(gts_all, p_512, 0.0),
            "single_512_min2500": eval_preds(gts_all, p_512, MIN_AREA_M2),
            "single_640_min2500": eval_preds(gts_all, p_640, MIN_AREA_M2),
            "multiscale_overlap_nms_min2500": eval_preds(gts_all, p_multiscale, MIN_AREA_M2),
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
