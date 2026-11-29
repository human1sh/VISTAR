"""Tests for detection evaluation metrics (IoU, mAP, Micro/Macro F1)."""

from __future__ import annotations

import numpy as np
import pytest

from src.eval.metrics import BoxRecord, compute_iou_matrix, evaluate_detections


def test_iou_matrix_exact() -> None:
    a = np.array([[0.0, 0.0, 10.0, 10.0]])
    b = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    ious = compute_iou_matrix(a, b)
    assert ious.shape == (1, 3)
    assert ious[0, 0] == pytest.approx(1.0)
    assert ious[0, 1] == pytest.approx(50.0 / 150.0)
    assert ious[0, 2] == pytest.approx(0.0)


def test_evaluate_detections_perfect_and_partial() -> None:
    class_names = {0: "pond"}
    gts = [
        BoxRecord("img1", 0, (10.0, 10.0, 50.0, 50.0)),
        BoxRecord("img1", 0, (100.0, 100.0, 130.0, 130.0)),
        BoxRecord("img2", 0, (20.0, 20.0, 60.0, 60.0)),
    ]
    preds_perfect = [
        BoxRecord("img1", 0, (10.0, 10.0, 50.0, 50.0), score=0.95),
        BoxRecord("img1", 0, (100.0, 100.0, 130.0, 130.0), score=0.90),
        BoxRecord("img2", 0, (20.0, 20.0, 60.0, 60.0), score=0.88),
    ]
    res = evaluate_detections(gts, preds_perfect, class_names, conf_threshold_f1=0.25)
    assert res["summary"]["mAP50"] == pytest.approx(1.0)
    assert res["summary"]["mAP50_95"] == pytest.approx(1.0)
    assert res["summary"]["micro_f1"] == pytest.approx(1.0)
    assert res["summary"]["macro_f1"] == pytest.approx(1.0)
    assert res["summary"]["mean_matched_iou"] == pytest.approx(1.0)

    # One matched detection + one false positive + two missed
    preds_partial = [
        BoxRecord("img1", 0, (10.0, 10.0, 50.0, 50.0), score=0.95),
        BoxRecord("img2", 0, (200.0, 200.0, 230.0, 230.0), score=0.80),  # FP
    ]
    res_p = evaluate_detections(gts, preds_partial, class_names, conf_threshold_f1=0.25)
    assert res_p["summary"]["total_tp"] == 1
    assert res_p["summary"]["total_fp"] == 1
    assert res_p["summary"]["total_fn"] == 2
    assert 0.0 < res_p["summary"]["micro_f1"] < 1.0
