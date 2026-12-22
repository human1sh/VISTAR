"""Unit tests for SAR-optical alignment, baselines, and FusionUNet."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.sar_opt_align import (
    build_fusion_tensor,
    simulate_cloud_dropout_mask,
    synthesize_proxy_sar_db,
)


def test_fusion_tensor_zeros_optical_under_cloud_mask() -> None:
    shape = (16, 16)
    g = np.full(shape, 100.0, dtype=np.float32)
    r = np.full(shape, 80.0, dtype=np.float32)
    nir = np.full(shape, 50.0, dtype=np.float32)
    swir = np.full(shape, 40.0, dtype=np.float32)
    hh = np.full(shape, -18.0, dtype=np.float32)
    hv = np.full(shape, -24.0, dtype=np.float32)
    m_opt = np.ones(shape, dtype=np.float32)
    m_opt[:8, :] = 0.0

    ten = build_fusion_tensor(g, r, nir, swir, hh, hv, optical_mask=m_opt)
    assert ten.shape == (7, 16, 16)
    assert np.all(ten[0:4, :8, :] == 0.0)
    assert np.all(ten[6, :8, :] == 0.0)
    assert np.all(ten[4:6, :8, :] > 0.0)  # SAR stays alive under cloud


def test_cloud_dropout_mask_extremes() -> None:
    rng = np.random.default_rng(7)
    assert np.all(simulate_cloud_dropout_mask((32, 32), 0.0, rng) == 1.0)
    assert np.all(simulate_cloud_dropout_mask((32, 32), 1.0, rng) == 0.0)


def test_baselines_and_metrics() -> None:
    pytest.importorskip("sklearn")
    from src.models.seg_baselines import (
        RandomForestWaterBaseline,
        compute_seg_metrics,
        predict_mndwi_otsu,
        predict_sar_threshold,
    )

    rng = np.random.default_rng(0)
    gt = np.zeros((32, 32), dtype=bool)
    gt[8:24, 8:24] = True
    mndwi = np.where(gt, 0.35, -0.25).astype(np.float32)
    pred_o, _t = predict_mndwi_otsu(mndwi)
    assert compute_seg_metrics(pred_o, gt)["iou"] == 1.0

    hh, hv = synthesize_proxy_sar_db(gt, rng=rng)
    pred_sar = predict_sar_threshold(hh, hv)
    assert compute_seg_metrics(pred_sar, gt)["f1"] > 0.85

    x = np.stack([mndwi, mndwi, -mndwi, -mndwi, hh, hv, np.ones_like(mndwi)], axis=0)
    rf = RandomForestWaterBaseline(n_estimators=20, max_depth=5, seed=0).fit(x, gt, max_samples=500)
    assert compute_seg_metrics(rf.predict_hw(x), gt)["iou"] > 0.9


def test_fusion_unet_forward_and_dropout() -> None:
    torch = pytest.importorskip("torch")
    from src.models.fusion_seg_net import FusionUNet, apply_stochastic_optical_dropout

    torch.manual_seed(0)
    model = FusionUNet(in_channels=7, base_channels=8, num_classes=1)
    x = torch.randn(2, 7, 32, 32)
    y = model(x)
    assert y.shape == (2, 1, 32, 32)

    xd = apply_stochastic_optical_dropout(x, drop_prob=1.0)
    assert torch.all(xd[:, 0:4] == 0.0)
    assert torch.all(xd[:, 6:7] == 0.0)
    assert torch.allclose(xd[:, 4:6], x[:, 4:6])
