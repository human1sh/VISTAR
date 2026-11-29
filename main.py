"""VISTAR CLI — Reproducible end-to-end Earth Observation target extraction pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.config import load_config, resolve_path
from src.data.audit import run_dataset_audit
from src.data.splits import build_spatial_splits_and_yolo_dataset
from src.data.tiling import build_tiles_and_annotations
from src.deploy.onnx_bench import export_and_benchmark_onnx
from src.eval.metrics import (
    BoxRecord,
    evaluate_detections,
    select_optimal_confidence_threshold,
)
from src.eval.water_audit import run_water_asset_audit
from src.models.detector import predict_yolov8_split, train_yolov8_detector
from src.models.spectral_baseline import SpectralMorphBaseline
from src.viz.diagnostics import (
    plot_onnx_latency_benchmark,
    plot_pond_spatial_health_map,
    plot_pr_and_threshold_curves,
    plot_prediction_and_failure_galleries,
    plot_spatial_split_map,
    plot_spectral_signature_audit,
)


def _load_manifest(cfg: dict[str, Any]) -> dict[str, Any]:
    path = resolve_path(cfg, cfg["paths"]["processed_dir"]) / "tiles_manifest.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_gt_records(tiles: list[dict[str, Any]]) -> list[BoxRecord]:
    gts: list[BoxRecord] = []
    for rec in tiles:
        for b in rec["boxes"]:
            x1, y1, x2, y2 = b["bbox"]
            gts.append(
                BoxRecord(
                    image_id=rec["tile_id"],
                    class_id=int(b["class_id"]),
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    score=1.0,
                )
            )
    return gts


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def cmd_audit(cfg: dict[str, Any]) -> None:
    report = run_dataset_audit(cfg)
    print(json.dumps(report["canonical_class_counts"], indent=2))
    print(f"Saved audit report to {resolve_path(cfg, cfg['paths']['reports_dir']) / 'dataset_audit.json'}")


def cmd_prepare(cfg: dict[str, Any]) -> None:
    manifest = build_tiles_and_annotations(cfg)
    split_report = build_spatial_splits_and_yolo_dataset(cfg)
    print(
        f"Prepared {manifest['num_total_tiles']} tiles "
        f"(pos={manifest['num_positive_tiles']}, bg={manifest['num_background_tiles']})."
    )
    print("Spatial split tiles:", split_report["tiles_per_split"])


def cmd_train_baseline(cfg: dict[str, Any]) -> dict[str, Any]:
    manifest = _load_manifest(cfg)
    test_tiles = [t for t in manifest["tiles"] if t["split"] == "test"]
    gt_records = _extract_gt_records(test_tiles)
    class_names = {int(k): v for k, v in cfg["classes"].items()}

    baseline = SpectralMorphBaseline(cfg)
    preds = baseline.predict_split(test_tiles)
    metrics = evaluate_detections(
        gt_records,
        preds,
        class_names,
        conf_threshold_f1=float(cfg["evaluation"]["conf_threshold_f1"]),
        all_image_ids=[t["tile_id"] for t in test_tiles],
    )
    out_path = resolve_path(cfg, cfg["paths"]["reports_dir"]) / "baseline_test_metrics.json"
    _save_json(out_path, metrics)
    print("=== Spectral-Morphological Baseline (Test Split) ===")
    print(json.dumps(metrics["summary"], indent=2))
    return metrics


def cmd_train(cfg: dict[str, Any]) -> Path:
    best_pt = train_yolov8_detector(cfg)
    print(f"Saved trained YOLOv8n weights to {best_pt}")
    return best_pt


def cmd_evaluate(cfg: dict[str, Any]) -> tuple[dict[str, Any], list[BoxRecord]]:
    manifest = _load_manifest(cfg)
    val_tiles = [t for t in manifest["tiles"] if t["split"] == "val"]
    test_tiles = [t for t in manifest["tiles"] if t["split"] == "test"]
    val_gts = _extract_gt_records(val_tiles)
    gt_records = _extract_gt_records(test_tiles)
    class_names = {int(k): v for k, v in cfg["classes"].items()}
    best_pt = resolve_path(cfg, cfg["paths"]["models_dir"]) / "vistar_yolov8n_best.pt"

    # Leak-free confidence threshold calibration on held-out val split
    val_preds = predict_yolov8_split(cfg, best_pt, val_tiles)
    opt_conf, val_sweep = select_optimal_confidence_threshold(
        val_gts,
        val_preds,
        class_names,
        all_image_ids=[t["tile_id"] for t in val_tiles],
    )

    preds = predict_yolov8_split(cfg, best_pt, test_tiles)
    metrics = evaluate_detections(
        gt_records,
        preds,
        class_names,
        conf_threshold_f1=float(cfg["evaluation"]["conf_threshold_f1"]),
        all_image_ids=[t["tile_id"] for t in test_tiles],
    )
    metrics_cal = evaluate_detections(
        gt_records,
        preds,
        class_names,
        conf_threshold_f1=opt_conf,
        all_image_ids=[t["tile_id"] for t in test_tiles],
    )
    metrics["val_calibrated"] = {
        "optimal_conf_threshold": opt_conf,
        "val_sweep": val_sweep,
        "test_summary_at_opt_conf": metrics_cal["summary"],
        "test_per_class_at_opt_conf": metrics_cal["per_class"],
    }

    out_path = resolve_path(cfg, cfg["paths"]["reports_dir"]) / "yolov8n_test_metrics.json"
    _save_json(out_path, metrics)
    print("=== YOLOv8n Trained Detector (Test Split @ conf=0.25) ===")
    print(json.dumps(metrics["summary"], indent=2))
    print(f"=== YOLOv8n Trained Detector (Test Split @ val-calibrated conf={opt_conf:.3f}) ===")
    print(json.dumps(metrics_cal["summary"], indent=2))
    return metrics, preds


def cmd_export_onnx(cfg: dict[str, Any]) -> dict[str, Any]:
    manifest = _load_manifest(cfg)
    test_tiles = [t for t in manifest["tiles"] if t["split"] == "test"]
    gt_records = _extract_gt_records(test_tiles)
    best_pt = resolve_path(cfg, cfg["paths"]["models_dir"]) / "vistar_yolov8n_best.pt"
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    with open(reports_dir / "yolov8n_test_metrics.json", "r", encoding="utf-8") as f:
        pt_metrics = json.load(f)

    bench = export_and_benchmark_onnx(cfg, best_pt, test_tiles, gt_records, pt_metrics)
    print("=== ONNX Runtime Benchmark ===")
    print(json.dumps(bench, indent=2))
    return bench


def cmd_visualize(cfg: dict[str, Any], preds: list[BoxRecord] | None = None) -> None:
    manifest = _load_manifest(cfg)
    test_tiles = [t for t in manifest["tiles"] if t["split"] == "test"]
    gt_records = _extract_gt_records(test_tiles)
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])

    with open(reports_dir / "yolov8n_test_metrics.json", "r", encoding="utf-8") as f:
        yolo_metrics = json.load(f)

    if preds is None:
        best_pt = resolve_path(cfg, cfg["paths"]["models_dir"]) / "vistar_yolov8n_best.pt"
        preds = predict_yolov8_split(cfg, best_pt, test_tiles)

    val_cal = yolo_metrics.get("val_calibrated", {})
    opt_conf = float(val_cal.get("optimal_conf_threshold", cfg["evaluation"]["conf_threshold_f1"]))

    plot_spatial_split_map(cfg, manifest, figures_dir / "07_spatial_split_map.png")
    plot_prediction_and_failure_galleries(
        cfg,
        test_tiles,
        gt_records,
        preds,
        figures_dir / "09_prediction_overlays.png",
        figures_dir / "10_failure_gallery.png",
        conf_threshold=opt_conf,
    )

    baseline = SpectralMorphBaseline(cfg)
    base_preds = baseline.predict_split(test_tiles)
    plot_pr_and_threshold_curves(
        gt_records,
        base_preds,
        preds,
        val_cal.get("val_sweep", []),
        opt_conf,
        figures_dir / "08_pr_and_threshold_curves.png",
    )
    onnx_path = reports_dir / "onnx_benchmark.json"
    if onnx_path.exists():
        with open(onnx_path, "r", encoding="utf-8") as f:
            plot_onnx_latency_benchmark(json.load(f), figures_dir / "11_onnx_latency_benchmark.png")
    water_path = reports_dir / "water_asset_audit.json"
    if water_path.exists():
        with open(water_path, "r", encoding="utf-8") as f:
            water_rep = json.load(f)
        plot_spectral_signature_audit(water_rep, figures_dir / "12_spectral_signature_audit.png")
        plot_pond_spatial_health_map(cfg, manifest, water_rep, figures_dir / "14_pond_spatial_health_map.png")

    print(f"Saved diagnostic figures to {figures_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VISTAR: Multi-Label Earth Observation Target Extraction & Water-Asset Audit"
    )
    parser.add_argument(
        "command",
        choices=[
            "audit",
            "prepare",
            "train-baseline",
            "train",
            "evaluate",
            "export-onnx",
            "visualize",
            "water-audit",
            "run-all",
        ],
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "audit":
        cmd_audit(cfg)
    elif args.command == "prepare":
        cmd_prepare(cfg)
    elif args.command == "train-baseline":
        cmd_train_baseline(cfg)
    elif args.command == "train":
        cmd_train(cfg)
    elif args.command == "evaluate":
        cmd_evaluate(cfg)
    elif args.command == "export-onnx":
        cmd_export_onnx(cfg)
    elif args.command == "visualize":
        cmd_visualize(cfg)
    elif args.command == "water-audit":
        report = run_water_asset_audit(cfg)
        print("=== Geo-Economic Water-Asset Utilization Audit ===")
        print(json.dumps(report["summary"], indent=2))
        print("By size tier:", json.dumps(report["by_size_tier"], indent=2))
    elif args.command == "run-all":
        cmd_audit(cfg)
        cmd_prepare(cfg)
        cmd_train_baseline(cfg)
        cmd_train(cfg)
        _, preds = cmd_evaluate(cfg)
        cmd_export_onnx(cfg)
        cmd_visualize(cfg, preds=preds)
        run_water_asset_audit(cfg)


if __name__ == "__main__":
    main()
