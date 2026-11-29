"""Multi-class object detection evaluation metrics for VISTAR.

Computes:
  - Mean matched IoU (overall and per-class)
  - mAP@50 and mAP@50:95 (COCO 101-point / all-point interpolated AP)
  - Micro-F1 and Macro-F1 at IoU >= 0.50 (both detection-level and scene-level multi-label)
  - Per-class AP@50, Precision, Recall, F1, mean IoU, and TP/FP/FN counts
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class BoxRecord:
    """Single bounding box in pixel coordinates [x1, y1, x2, y2]."""

    image_id: str
    class_id: int
    bbox: tuple[float, float, float, float]
    score: float = 1.0


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two arrays of shape (N, 4) and (M, 4) in xyxy format."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0:1].T, boxes_b[:, 1:2].T, boxes_b[:, 2:3].T, boxes_b[:, 3:4].T

    inter_x1 = np.maximum(ax1, bx1)
    inter_y1 = np.maximum(ay1, by1)
    inter_x2 = np.minimum(ax2, bx2)
    inter_y2 = np.minimum(ay2, by2)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter_area

    return np.where(union > 0.0, inter_area / union, 0.0)


def compute_ap_from_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute area under precision-recall curve using all-point monotonic interpolation (VOC2010+/COCO)."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _match_class_predictions(
    gt_by_image: dict[str, np.ndarray],
    preds: list[BoxRecord],
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray, list[float], int]:
    """Greedy confidence-sorted matching of predictions to ground truth for a single class."""
    n_gt = sum(len(v) for v in gt_by_image.values())
    if len(preds) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), [], n_gt

    preds_sorted = sorted(preds, key=lambda r: r.score, reverse=True)
    matched_flags = {img_id: np.zeros(len(arr), dtype=bool) for img_id, arr in gt_by_image.items()}

    tp = np.zeros(len(preds_sorted), dtype=np.float64)
    fp = np.zeros(len(preds_sorted), dtype=np.float64)
    matched_ious: list[float] = []

    for i, pred in enumerate(preds_sorted):
        gt_boxes = gt_by_image.get(pred.image_id)
        if gt_boxes is None or len(gt_boxes) == 0:
            fp[i] = 1.0
            continue

        ious = compute_iou_matrix(np.asarray([pred.bbox], dtype=np.float64), gt_boxes)[0]
        best_idx = int(np.argmax(ious))
        best_iou = float(ious[best_idx])

        if best_iou >= iou_threshold and not matched_flags[pred.image_id][best_idx]:
            tp[i] = 1.0
            matched_flags[pred.image_id][best_idx] = True
            matched_ious.append(best_iou)
        else:
            fp[i] = 1.0

    return tp, fp, matched_ious, n_gt


def evaluate_detections(
    ground_truths: list[BoxRecord],
    predictions: list[BoxRecord],
    class_names: dict[int, str],
    iou_thresholds: list[float] | None = None,
    conf_threshold_f1: float = 0.25,
    all_image_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate multi-class object detections and return comprehensive IoU, mAP, and F1 metrics."""
    if iou_thresholds is None:
        iou_thresholds = [round(0.50 + 0.05 * k, 2) for k in range(10)]

    class_ids = sorted(class_names.keys())
    per_class: dict[str, dict[str, Any]] = {}

    ap50_active: list[float] = []
    ap50_95_active: list[float] = []
    f1_active: list[float] = []
    all_matched_ious: list[float] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for cid in class_ids:
        cname = class_names[cid]
        gt_c = [g for g in ground_truths if g.class_id == cid]
        pred_c = [p for p in predictions if p.class_id == cid]
        pred_c_f1 = [p for p in pred_c if p.score >= conf_threshold_f1]

        gt_by_image: dict[str, list[tuple[float, float, float, float]]] = {}
        for g in gt_c:
            gt_by_image.setdefault(g.image_id, []).append(g.bbox)
        gt_arr_by_image = {k: np.asarray(v, dtype=np.float64) for k, v in gt_by_image.items()}

        n_gt = len(gt_c)
        aps_by_thr: dict[float, float] = {}
        for thr in iou_thresholds:
            tp, fp, _, _ = _match_class_predictions(gt_arr_by_image, pred_c, thr)
            if n_gt == 0:
                aps_by_thr[thr] = float("nan")
            elif len(tp) == 0:
                aps_by_thr[thr] = 0.0
            else:
                tp_cum = np.cumsum(tp)
                fp_cum = np.cumsum(fp)
                recalls = tp_cum / max(n_gt, 1)
                precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
                aps_by_thr[thr] = compute_ap_from_pr(recalls, precisions)

        # Detection-level F1 & matched IoU at IoU=0.50, conf >= conf_threshold_f1
        tp50, fp50, matched_ious, _ = _match_class_predictions(gt_arr_by_image, pred_c_f1, 0.50)
        c_tp = int(tp50.sum())
        c_fp = int(fp50.sum())
        c_fn = int(n_gt - c_tp)

        precision = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        recall = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

        ap50 = aps_by_thr[0.50]
        valid_aps = [v for v in aps_by_thr.values() if not np.isnan(v)]
        ap50_95 = float(np.mean(valid_aps)) if valid_aps else float("nan")

        per_class[cname] = {
            "class_id": cid,
            "n_gt": n_gt,
            "n_pred_at_conf": len(pred_c_f1),
            "tp": c_tp,
            "fp": c_fp,
            "fn": c_fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "ap50": None if np.isnan(ap50) else round(ap50, 4),
            "ap50_95": None if np.isnan(ap50_95) else round(ap50_95, 4),
            "mean_matched_iou": round(mean_iou, 4),
        }

        if n_gt > 0:
            ap50_active.append(ap50)
            ap50_95_active.append(ap50_95)
            f1_active.append(f1)
            all_matched_ious.extend(matched_ious)
            total_tp += c_tp
            total_fp += c_fp
            total_fn += c_fn
        else:
            # Count false positives on absent classes toward micro precision/F1
            total_fp += c_fp

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    macro_f1 = float(np.mean(f1_active)) if f1_active else 0.0
    map50 = float(np.mean(ap50_active)) if ap50_active else 0.0
    map50_95 = float(np.mean(ap50_95_active)) if ap50_95_active else 0.0
    overall_iou = float(np.mean(all_matched_ious)) if all_matched_ious else 0.0

    # Scene-level (tile-level) multi-label F1
    img_ids = sorted(
        set(all_image_ids or [])
        | {g.image_id for g in ground_truths}
        | {p.image_id for p in predictions}
    )
    scene_tp = scene_fp = scene_fn = 0
    scene_f1_per_class: list[float] = []
    for cid in class_ids:
        gt_imgs = {g.image_id for g in ground_truths if g.class_id == cid}
        pred_imgs = {
            p.image_id
            for p in predictions
            if p.class_id == cid and p.score >= conf_threshold_f1
        }
        tp_s = len(gt_imgs & pred_imgs)
        fp_s = len(pred_imgs - gt_imgs)
        fn_s = len(gt_imgs - pred_imgs)
        scene_tp += tp_s
        scene_fp += fp_s
        scene_fn += fn_s
        if len(gt_imgs) > 0:
            sp = tp_s / (tp_s + fp_s) if (tp_s + fp_s) > 0 else 0.0
            sr = tp_s / (tp_s + fn_s) if (tp_s + fn_s) > 0 else 0.0
            scene_f1_per_class.append(2 * sp * sr / (sp + sr) if (sp + sr) > 0 else 0.0)

    s_micro_p = scene_tp / (scene_tp + scene_fp) if (scene_tp + scene_fp) > 0 else 0.0
    s_micro_r = scene_tp / (scene_tp + scene_fn) if (scene_tp + scene_fn) > 0 else 0.0
    scene_micro_f1 = (
        2 * s_micro_p * s_micro_r / (s_micro_p + s_micro_r) if (s_micro_p + s_micro_r) > 0 else 0.0
    )
    scene_macro_f1 = float(np.mean(scene_f1_per_class)) if scene_f1_per_class else 0.0

    return {
        "summary": {
            "num_images": len(img_ids),
            "num_active_classes": len(ap50_active),
            "num_total_classes": len(class_ids),
            "conf_threshold_f1": conf_threshold_f1,
            "mean_matched_iou": round(overall_iou, 4),
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
            "micro_precision": round(micro_p, 4),
            "micro_recall": round(micro_r, 4),
            "micro_f1": round(micro_f1, 4),
            "macro_f1": round(macro_f1, 4),
            "scene_micro_f1": round(scene_micro_f1, 4),
            "scene_macro_f1": round(scene_macro_f1, 4),
            "total_tp": total_tp,
            "total_fp": total_fp,
            "total_fn": total_fn,
        },
        "per_class": per_class,
    }


def compute_class_pr_curve(
    ground_truths: list[BoxRecord],
    predictions: list[BoxRecord],
    class_id: int,
    iou_threshold: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (recalls, precisions, ap) for a single class at a given IoU threshold."""
    gt_c = [g for g in ground_truths if g.class_id == class_id]
    pred_c = [p for p in predictions if p.class_id == class_id]
    gt_by_image: dict[str, list[tuple[float, float, float, float]]] = {}
    for g in gt_c:
        gt_by_image.setdefault(g.image_id, []).append(g.bbox)
    gt_arr_by_image = {k: np.asarray(v, dtype=np.float64) for k, v in gt_by_image.items()}

    n_gt = len(gt_c)
    if n_gt == 0 or not pred_c:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), 0.0

    tp, fp, _, _ = _match_class_predictions(gt_arr_by_image, pred_c, iou_threshold)
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / max(n_gt, 1)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    ap = compute_ap_from_pr(recalls, precisions)
    return recalls, precisions, ap


def select_optimal_confidence_threshold(
    val_gts: list[BoxRecord],
    val_preds: list[BoxRecord],
    class_names: dict[int, str],
    thresholds: list[float] | None = None,
    all_image_ids: list[str] | None = None,
) -> tuple[float, list[dict[str, float]]]:
    """Select leak-free F1-optimal confidence threshold on the held-out validation split."""
    if thresholds is None:
        thresholds = [round(0.05 + 0.025 * k, 3) for k in range(17)]  # 0.05 .. 0.45

    best_thr = 0.25
    best_f1 = -1.0
    sweep: list[dict[str, float]] = []
    for thr in thresholds:
        res = evaluate_detections(
            val_gts, val_preds, class_names, conf_threshold_f1=thr, all_image_ids=all_image_ids
        )
        s = res["summary"]
        sweep.append(
            {
                "conf": thr,
                "micro_precision": s["micro_precision"],
                "micro_recall": s["micro_recall"],
                "micro_f1": s["micro_f1"],
                "macro_f1": s["macro_f1"],
            }
        )
        if s["micro_f1"] > best_f1:
            best_f1 = s["micro_f1"]
            best_thr = thr
    return best_thr, sweep
