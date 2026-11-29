"""Tests for SpectralMorphBaseline and ONNX decoding contracts."""

from __future__ import annotations

import numpy as np

from src.config import load_config
from src.deploy.onnx_bench import decode_yolov8_onnx_output, letterbox_image
from src.models.spectral_baseline import SpectralMorphBaseline


def test_spectral_baseline_detects_synthetic_pond() -> None:
    cfg = load_config()
    baseline = SpectralMorphBaseline(cfg)
    rgb = np.full((256, 256, 3), 80, dtype=np.uint8)
    ndwi = np.full((256, 256), -0.2, dtype=np.float32)
    ndvi = np.full((256, 256), 0.3, dtype=np.float32)
    valid = np.ones((256, 256), dtype=bool)

    # Plant a synthetic open-water compact farm pond (high NDWI, low NDVI)
    ndwi[100:140, 100:140] = 0.35
    ndvi[100:140, 100:140] = 0.05
    # Plant a wet green paddy patch (high NDWI, high NDVI) — must be rejected!
    ndwi[20:60, 20:60] = 0.32
    ndvi[20:60, 20:60] = 0.35
    preds = baseline.predict_tile("syn_01", rgb, ndwi, ndvi, valid)
    pond_preds = [p for p in preds if p.class_id == 0]
    assert len(pond_preds) == 1
    x1, y1, x2, y2 = pond_preds[0].bbox
    assert 95 <= x1 <= 105 and 135 <= x2 <= 145


def test_onnx_letterbox_and_decode() -> None:
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    lb, ratio, pad = letterbox_image(img, new_shape=512)
    assert lb.shape == (512, 512, 3)
    assert abs(ratio - 0.8) < 1e-6
    assert pad == (0.0, 0.0)

    # Synthetic 1-class YOLOv8 ONNX output: (1, 4 + 1, 2)
    raw = np.zeros((1, 5, 2), dtype=np.float32)
    # Detection 0: cx=256, cy=256, w=80, h=80, class 0 (pond) score=0.9
    raw[0, 0:4, 0] = [256.0, 256.0, 80.0, 80.0]
    raw[0, 4, 0] = 0.9
    # Detection 1: low confidence (filtered out)
    raw[0, 0:4, 1] = [100.0, 100.0, 20.0, 20.0]
    raw[0, 4, 1] = 0.01

    decoded = decode_yolov8_onnx_output(raw, ratio, pad, (640, 640), conf_threshold=0.05)
    assert len(decoded) == 1
    cid, conf, bbox = decoded[0]
    assert cid == 0
    assert conf > 0.89
    assert abs(bbox[0] - 270.0) < 1.0 and abs(bbox[2] - 370.0) < 1.0
