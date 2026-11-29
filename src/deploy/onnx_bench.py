"""Export trained YOLOv8n model to ONNX Runtime (FP32 + optional INT8) and benchmark CPU."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from src.config import resolve_path
from src.eval.metrics import BoxRecord, evaluate_detections


def letterbox_image(
    img_rgb: np.ndarray,
    new_shape: int = 512,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image with aspect-ratio-preserving letterbox matching YOLOv8."""
    h, w = img_rgb.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape - new_unpad[0]) / 2.0
    dh = (new_shape - new_unpad[1]) / 2.0

    if (w, h) != new_unpad:
        img_rgb = cv2.resize(img_rgb, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img_padded = cv2.copyMakeBorder(
        img_rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return img_padded, r, (dw, dh)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Pure NumPy class-wise Non-Maximum Suppression."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-12)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


def decode_yolov8_onnx_output(
    output: np.ndarray,
    ratio: float,
    pad: tuple[float, float],
    orig_shape: tuple[int, int],
    conf_threshold: float = 0.05,
    iou_threshold: float = 0.50,
) -> list[tuple[int, float, tuple[float, float, float, float]]]:
    """Decode raw YOLOv8 ONNX output tensor of shape (1, 4+C, N) into (cls, conf, xyxy)."""
    pred = output[0].T  # YOLOv8 ONNX outputs (1, 4+C, N) -> transpose to (N, 4+C)

    boxes_xywh = pred[:, :4]
    class_scores = pred[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confs = np.max(class_scores, axis=1)

    mask = confs >= conf_threshold
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    confs = confs[mask]
    class_ids = class_ids[mask]

    # Convert cx, cy, w, h -> x1, y1, x2, y2 in original image coordinates
    dw, dh = pad
    oh, ow = orig_shape
    x1 = np.clip((boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0 - dw) / ratio, 0.0, ow)
    y1 = np.clip((boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0 - dh) / ratio, 0.0, oh)
    x2 = np.clip((boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0 - dw) / ratio, 0.0, ow)
    y2 = np.clip((boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0 - dh) / ratio, 0.0, oh)
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    results: list[tuple[int, float, tuple[float, float, float, float]]] = []
    for cid in np.unique(class_ids):
        idxs = np.where(class_ids == cid)[0]
        keep = nms_boxes(boxes_xyxy[idxs], confs[idxs], iou_threshold)
        for k in keep:
            j = idxs[k]
            b = boxes_xyxy[j]
            results.append((int(cid), float(confs[j]), (float(b[0]), float(b[1]), float(b[2]), float(b[3]))))
    return results


class OnnxYoloRunner:
    """Lightweight ONNX Runtime CPU inference wrapper for exported YOLOv8n."""

    def __init__(self, onnx_path: str | Path, imgsz: int = 512) -> None:
        self.onnx_path = Path(onnx_path)
        self.imgsz = imgsz
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, img_rgb: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
        img_lb, ratio, pad = letterbox_image(img_rgb, self.imgsz)
        tensor = img_lb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(tensor), ratio, pad

    def predict_image(
        self,
        tile_id: str,
        img_rgb: np.ndarray,
        conf_threshold: float = 0.05,
        iou_threshold: float = 0.50,
    ) -> list[BoxRecord]:
        h, w = img_rgb.shape[:2]
        tensor, ratio, pad = self.preprocess(img_rgb)
        out = self.session.run(None, {self.input_name: tensor})[0]
        decoded = decode_yolov8_onnx_output(
            out, ratio, pad, (h, w), conf_threshold=conf_threshold, iou_threshold=iou_threshold
        )
        return [
            BoxRecord(image_id=tile_id, class_id=cid, bbox=bbox, score=score)
            for cid, score, bbox in decoded
        ]

    def benchmark_latency(
        self,
        sample_rgb: np.ndarray,
        warmup: int = 5,
        runs: int = 30,
        conf_threshold: float = 0.05,
        iou_threshold: float = 0.50,
    ) -> dict[str, float]:
        """Measure both raw ONNX session.run() and full end-to-end (preprocess+forward+NMS) latency."""
        tensor, _, _ = self.preprocess(sample_rgb)
        for _ in range(warmup):
            self.session.run(None, {self.input_name: tensor})
            self.predict_image("bench", sample_rgb, conf_threshold=conf_threshold, iou_threshold=iou_threshold)

        raw_times_ms: list[float] = []
        e2e_times_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            self.session.run(None, {self.input_name: tensor})
            raw_times_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            self.predict_image("bench", sample_rgb, conf_threshold=conf_threshold, iou_threshold=iou_threshold)
            e2e_times_ms.append((time.perf_counter() - t1) * 1000.0)

        raw_arr = np.asarray(raw_times_ms, dtype=np.float64)
        e2e_arr = np.asarray(e2e_times_ms, dtype=np.float64)
        return {
            "mean_ms": round(float(np.mean(e2e_arr)), 2),
            "p50_ms": round(float(np.percentile(e2e_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(e2e_arr, 95)), 2),
            "fps": round(float(1000.0 / np.mean(e2e_arr)), 2),
            "raw_forward_mean_ms": round(float(np.mean(raw_arr)), 2),
            "raw_forward_p95_ms": round(float(np.percentile(raw_arr, 95)), 2),
            "raw_forward_fps": round(float(1000.0 / np.mean(raw_arr)), 2),
        }


def export_and_benchmark_onnx(
    cfg: dict[str, Any],
    pt_weights: Path,
    test_tiles: list[dict[str, Any]],
    gt_records: list[BoxRecord],
    pt_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Export trained YOLOv8n to ONNX FP32 (+ optional INT8 if drift <= threshold) and benchmark."""
    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    imgsz = int(cfg["training"]["imgsz"])
    opset = int(cfg["onnx"]["opset"])
    conf_pred = float(cfg["evaluation"]["conf_threshold_pred"])
    conf_f1 = float(cfg["evaluation"]["conf_threshold_f1"])
    iou_nms = float(cfg["evaluation"]["iou_nms"])
    class_names = {int(k): v for k, v in cfg["classes"].items()}
    test_ids = [t["tile_id"] for t in test_tiles]

    # 1) Export FP32 ONNX (and remove duplicate sidecar .onnx created by Ultralytics next to .pt)
    from ultralytics import YOLO

    model = YOLO(str(pt_weights))
    exported = Path(model.export(format="onnx", imgsz=imgsz, opset=opset, simplify=False))
    fp32_path = models_dir / "vistar_yolov8n_fp32.onnx"
    if exported.resolve() != fp32_path.resolve():
        shutil.move(str(exported), str(fp32_path))

    input_mode = str(cfg.get("training", {}).get("input_mode", "rgb")).lower()
    def _tile_img_path(rec: dict[str, Any]) -> Path:
        key = "fcc_image_path" if (input_mode == "fcc" and "fcc_image_path" in rec) else "image_path"
        return resolve_path(cfg, rec[key])

    # Load one sample image for latency benchmarking
    sample_bgr = cv2.imread(str(_tile_img_path(test_tiles[0])))
    sample_rgb = cv2.cvtColor(sample_bgr, cv2.COLOR_BGR2RGB)

    # Benchmark PyTorch CPU latency for direct comparison
    for _ in range(int(cfg["onnx"]["warmup_runs"])):
        model.predict(source=sample_rgb, imgsz=imgsz, device="cpu", verbose=False)
    pt_times: list[float] = []
    for _ in range(int(cfg["onnx"]["benchmark_runs"])):
        t0 = time.perf_counter()
        model.predict(source=sample_rgb, imgsz=imgsz, device="cpu", verbose=False)
        pt_times.append((time.perf_counter() - t0) * 1000.0)
    pt_lat = {
        "mean_ms": round(float(np.mean(pt_times)), 2),
        "p50_ms": round(float(np.percentile(pt_times, 50)), 2),
        "p95_ms": round(float(np.percentile(pt_times, 95)), 2),
        "fps": round(float(1000.0 / np.mean(pt_times)), 2),
    }

    # Evaluate FP32 ONNX on full spatial test split
    fp32_runner = OnnxYoloRunner(fp32_path, imgsz=imgsz)
    fp32_lat = fp32_runner.benchmark_latency(
        sample_rgb,
        warmup=int(cfg["onnx"]["warmup_runs"]),
        runs=int(cfg["onnx"]["benchmark_runs"]),
    )
    fp32_preds: list[BoxRecord] = []
    for rec in test_tiles:
        bgr = cv2.imread(str(_tile_img_path(rec)))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fp32_preds.extend(
            fp32_runner.predict_image(
                rec["tile_id"], rgb, conf_threshold=conf_pred, iou_threshold=iou_nms
            )
        )
    fp32_eval = evaluate_detections(
        gt_records, fp32_preds, class_names, conf_threshold_f1=conf_f1, all_image_ids=test_ids
    )

    pt_map50 = pt_metrics["summary"]["mAP50"]
    fp32_map50 = fp32_eval["summary"]["mAP50"]

    report: dict[str, Any] = {
        "imgsz": imgsz,
        "opset": opset,
        "pytorch_fp32": {
            "path": str(pt_weights.name),
            "size_mb": round(pt_weights.stat().st_size / (1024 * 1024), 2),
            "latency": pt_lat,
            "mAP50": pt_map50,
            "mAP50_95": pt_metrics["summary"]["mAP50_95"],
            "micro_f1": pt_metrics["summary"]["micro_f1"],
            "macro_f1": pt_metrics["summary"]["macro_f1"],
        },
        "onnx_fp32": {
            "path": str(fp32_path.name),
            "size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
            "latency": fp32_lat,
            "speedup_vs_pytorch": round(pt_lat["mean_ms"] / max(fp32_lat["mean_ms"], 1e-6), 2),
            "mAP50": fp32_map50,
            "mAP50_95": fp32_eval["summary"]["mAP50_95"],
            "micro_f1": fp32_eval["summary"]["micro_f1"],
            "macro_f1": fp32_eval["summary"]["macro_f1"],
            "map50_drift_vs_pytorch": round(fp32_map50 - pt_map50, 4),
        },
        "onnx_int8": {"attempted": False, "kept": False},
    }

    # 2) Optional Dynamic INT8 quantization — keep only if accuracy drift is negligible
    if cfg["onnx"].get("enable_int8", True):
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            int8_path = models_dir / "vistar_yolov8n_int8.onnx"
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QUInt8,
            )
            int8_runner = OnnxYoloRunner(int8_path, imgsz=imgsz)
            int8_lat = int8_runner.benchmark_latency(
                sample_rgb,
                warmup=int(cfg["onnx"]["warmup_runs"]),
                runs=int(cfg["onnx"]["benchmark_runs"]),
            )
            int8_preds: list[BoxRecord] = []
            for rec in test_tiles:
                bgr = cv2.imread(str(_tile_img_path(rec)))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                int8_preds.extend(
                    int8_runner.predict_image(
                        rec["tile_id"], rgb, conf_threshold=conf_pred, iou_threshold=iou_nms
                    )
                )
            int8_eval = evaluate_detections(
                gt_records, int8_preds, class_names, conf_threshold_f1=conf_f1, all_image_ids=test_ids
            )
            int8_map50 = int8_eval["summary"]["mAP50"]
            map_drop = pt_map50 - int8_map50
            kept = map_drop <= float(cfg["onnx"].get("max_int8_map_drop", 0.02))
            if not kept and int8_path.exists():
                int8_path.unlink()
            report["onnx_int8"] = {
                "attempted": True,
                "kept": kept,
                "reason": (
                    "Accuracy drift within tolerance"
                    if kept
                    else f"Discarded: mAP@50 dropped by {map_drop:.4f} > {cfg['onnx']['max_int8_map_drop']}"
                ),
                "size_mb": round(int8_path.stat().st_size / (1024 * 1024), 2) if kept else None,
                "latency": int8_lat,
                "mAP50": int8_map50,
                "micro_f1": int8_eval["summary"]["micro_f1"],
                "macro_f1": int8_eval["summary"]["macro_f1"],
                "map50_drift_vs_pytorch": round(int8_map50 - pt_map50, 4),
            }
        except Exception as exc:
            report["onnx_int8"] = {
                "attempted": True,
                "kept": False,
                "reason": f"Dynamic INT8 unavailable/failed cleanly: {exc}",
            }

    with open(reports_dir / "onnx_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
