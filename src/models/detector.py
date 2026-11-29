"""Compact YOLOv8n PyTorch detector wrapper for VISTAR."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from src.config import resolve_path
from src.eval.metrics import BoxRecord


def train_yolov8_detector(cfg: dict[str, Any]) -> Path:
    """Train compact YOLOv8n detector on the spatially split Cartosat-3 dataset."""
    yolo_data_yaml = resolve_path(cfg, cfg["paths"]["yolo_dataset_dir"]) / "data.yaml"
    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    runs_dir = resolve_path(cfg, cfg["paths"]["outputs_dir"]) / "runs"
    models_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    tcfg = cfg["training"]
    model = YOLO(tcfg["model_name"])
    results = model.train(
        data=str(yolo_data_yaml),
        epochs=int(tcfg["epochs"]),
        imgsz=int(tcfg["imgsz"]),
        batch=int(tcfg["batch_size"]),
        lr0=float(tcfg["lr0"]),
        cos_lr=True,
        mosaic=float(tcfg.get("mosaic", 0.4)),
        close_mosaic=int(tcfg.get("close_mosaic", 12)),
        flipud=float(tcfg.get("flipud", 0.5)),
        fliplr=0.5,
        hsv_h=float(tcfg.get("hsv_h", 0.0)),
        hsv_s=float(tcfg.get("hsv_s", 0.0)),
        hsv_v=float(tcfg.get("hsv_v", 0.15)),
        patience=int(tcfg["patience"]),
        workers=int(tcfg["workers"]),
        device=str(tcfg["device"]),
        seed=int(cfg["project"]["seed"]),
        deterministic=True,
        project=str(runs_dir),
        name="vistar_yolov8n",
        exist_ok=True,
        verbose=True,
        plots=False,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"

    dst_pt = models_dir / "vistar_yolov8n_best.pt"
    shutil.copy2(best_pt, dst_pt)
    return dst_pt


def predict_yolov8_split(
    cfg: dict[str, Any],
    weights_path: str | Path,
    tiles: list[dict[str, Any]],
) -> list[BoxRecord]:
    """Run trained YOLOv8n inference on a list of tile records and return BoxRecords."""
    model = YOLO(str(weights_path))
    imgsz = int(cfg["training"]["imgsz"])
    conf_thr = float(cfg["evaluation"]["conf_threshold_pred"])
    iou_nms = float(cfg["evaluation"]["iou_nms"])
    device = str(cfg["training"]["device"])

    input_mode = str(cfg.get("training", {}).get("input_mode", "rgb")).lower()
    preds: list[BoxRecord] = []
    for rec in tiles:
        img_key = "fcc_image_path" if (input_mode == "fcc" and "fcc_image_path" in rec) else "image_path"
        img_path = resolve_path(cfg, rec[img_key])
        res_list = model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=conf_thr,
            iou=iou_nms,
            device=device,
            verbose=False,
        )
        if not res_list:
            continue
        boxes = res_list[0].boxes
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for b, sc, cid in zip(xyxy, confs, clss):
            preds.append(
                BoxRecord(
                    image_id=rec["tile_id"],
                    class_id=int(cid),
                    bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    score=float(sc),
                )
            )
    return preds
