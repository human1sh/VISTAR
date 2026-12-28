"""Offline synthetic CPU unit tests for src/fusion/ (zero raw .tif required)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import ndimage

from src.fusion.classical import (
    blind_iqa_physics,
    compute_patch_reliability_flags,
    downsample_with_mtf,
    ergas,
    evaluate_wald_metrics,
    fit_pan_spectral_weights,
    pansharpen_bdsd,
    pansharpen_brovey,
    pansharpen_gram_schmidt,
    pansharpen_mtf_glp,
    q2n_index,
    qnr_index,
    upsample_bicubic,
    wald_downsample,
)
from src.fusion.neural import (
    SeparableMTFDownsampler,
    UnrolledBayesianFusionNet,
    UnweightedResidualNet,
    build_inv_var_weights,
    decompose_forward_vs_nullspace,
    export_onnx_and_bench,
)


def _make_synthetic_pair(hr_hw=(64, 64), lr_hw=(24, 24), seed=0):
    rng = np.random.default_rng(seed)
    h, w = hr_hw
    yy, xx = np.mgrid[0:h, 0:w]
    base = (
        400.0
        + 180.0 * np.sin(2.0 * math.pi * xx / 17.0)
        + 140.0 * np.cos(2.0 * math.pi * yy / 13.0)
        + 120.0 * ((xx > w // 3) & (yy > h // 3)).astype(np.float32)
    )
    # 4 correlated spectral bands with distinct gain ratios.
    scales = [0.7, 0.9, 1.1, 1.3]
    mx_hr = np.stack([base * s + rng.normal(0.0, 2.0, (h, w)) for s in scales], axis=0).astype(np.float32)
    mx_hr = np.maximum(mx_hr, 5.0)
    mx_lr = downsample_with_mtf(mx_hr, lr_hw, sigma_psf_px=0.8)
    pan_hr = (0.2 * mx_hr[0] + 0.3 * mx_hr[1] + 0.3 * mx_hr[2] + 0.2 * mx_hr[3]).astype(np.float32)
    return mx_hr, mx_lr, pan_hr


@pytest.mark.parametrize("hr_hw,lr_hw", [((64, 64), (24, 24)), ((59, 63), (15, 16))])
def test_separable_mtf_downsampler_exact_adjoint(hr_hw, lr_hw):
    """Verify <Ax, y> == <x, A^T y> for non-integer C2E (2.67:1) and C3 (3.93:1) ratios."""
    torch.manual_seed(123)
    op = SeparableMTFDownsampler(hr_hw, lr_hw, sigma_psf_px=0.85, channels=4)
    x = torch.randn(2, 4, hr_hw[0], hr_hw[1], dtype=torch.float32)
    y = torch.randn(2, 4, lr_hw[0], lr_hw[1], dtype=torch.float32)
    lhs = float(torch.sum(op(x) * y).item())
    rhs = float(torch.sum(x * op.adjoint(y)).item())
    assert math.isclose(lhs, rhs, rel_tol=1e-4, abs_tol=1e-3)


def test_classical_baselines_and_wald_metrics():
    mx_hr, mx_lr, pan_hr = _make_synthetic_pair((64, 64), (24, 24), seed=3)
    fit = fit_pan_spectral_weights(mx_hr, pan_hr)
    assert fit["r2"] > 0.99

    w = wald_downsample(mx_lr, pan_hr, sigma_psf_px=0.8)
    assert w["gt"].shape == mx_lr.shape

    m_bic = upsample_bicubic(mx_lr, pan_hr.shape)
    m_brovey = pansharpen_brovey(mx_lr, pan_hr)
    m_gs = pansharpen_gram_schmidt(mx_lr, pan_hr)
    m_glp = pansharpen_mtf_glp(mx_lr, pan_hr, sigma_psf_px=0.8)
    m_bdsd = pansharpen_bdsd(mx_lr, pan_hr, sigma_psf_px=0.8)
    for out in (m_bic, m_brovey, m_gs, m_glp, m_bdsd):
        assert out.shape == mx_hr.shape
        assert np.all(np.isfinite(out))

    # MTF-GLP should beat plain bicubic on ERGAS and Q2n on this well-conditioned synthetic pair.
    assert ergas(m_glp, mx_hr, ratio=64 / 24.0) < ergas(m_bic, mx_hr, ratio=64 / 24.0)
    assert q2n_index(m_glp, mx_hr) > q2n_index(m_bic, mx_hr) - 0.02

    ev = evaluate_wald_metrics(m_glp, mx_hr, ratio=64 / 24.0)
    assert "p90" in ev["sam_deg"] and "p99" in ev["abs_err"]

    qnr = qnr_index(mx_lr, pan_hr, m_glp, sigma_psf_px=0.8)
    assert 0.0 <= qnr["qnr"] <= 1.0


def test_blind_iqa_detects_ringing_halo():
    mx_hr, mx_lr, pan_hr = _make_synthetic_pair((64, 64), (24, 24), seed=5)
    m_clean = pansharpen_mtf_glp(mx_lr, pan_hr, sigma_psf_px=0.8)
    # Inject strong unsharp-mask ringing halos.
    m_halo = np.stack(
        [m_clean[b] + 2.5 * (m_clean[b] - ndimage.gaussian_filter(m_clean[b], 1.2)) for b in range(4)],
        axis=0,
    )
    b_clean = blind_iqa_physics(m_clean, mx_lr, pan_hr, sigma_psf_px=0.8)
    b_halo = blind_iqa_physics(m_halo, mx_lr, pan_hr, sigma_psf_px=0.8)
    assert (
        b_halo["ringing_halo_pct"]["p99"] > b_clean["ringing_halo_pct"]["p99"]
        or b_halo["laplacian_hf_ratio_vs_pan"] > b_clean["laplacian_hf_ratio_vs_pan"] * 1.3
    )


def test_patch_reliability_flags_saturation():
    pan = np.full((128, 128), 300.0, dtype=np.float32)
    pan[:20, :20] = 2047.0
    rel = compute_patch_reliability_flags(pan, patch_size=64, sat_thresh=2047.0)
    assert rel["n_patches"] == 4
    assert rel["counts"]["saturated"] >= 1


def test_unrolled_bayesian_solver_and_onnx(tmp_path: Path):
    mx_hr, mx_lr, pan_hr = _make_synthetic_pair((64, 64), (24, 24), seed=8)
    mx_up = upsample_bicubic(mx_lr, pan_hr.shape)
    pan_lp = ndimage.gaussian_filter(pan_hr, sigma=1.2).astype(np.float32)

    mx_up_t = torch.from_numpy(mx_up)[None, ...]
    mx_lr_t = torch.from_numpy(mx_lr)[None, ...]
    pan_hr_t = torch.from_numpy(pan_hr)[None, None, ...]
    pan_lp_t = torch.from_numpy(pan_lp)[None, None, ...]

    sat_mask = torch.zeros_like(pan_hr_t, dtype=torch.bool)
    sat_mask[0, 0, 5, 5] = True
    w_pan = build_inv_var_weights(pan_hr_t, sigma_r2=4.0, gain=0.2, sat_mask=sat_mask)
    assert float(w_pan[0, 0, 5, 5].item()) == 0.0
    w_mx = build_inv_var_weights(mx_lr_t, sigma_r2=4.0, gain=0.2)

    model = UnrolledBayesianFusionNet(
        hr_hw=(64, 64), lr_hw=(24, 24), sigma_psf_px=0.8, channels=4, n_steps=2, hidden=16
    )
    out = model(mx_up_t, mx_lr_t, pan_hr_t, pan_lp_t, w_mx, w_pan)
    assert out.shape == mx_up_t.shape
    loss = torch.mean((out - torch.from_numpy(mx_hr)[None, ...]) ** 2)
    loss.backward()
    assert model.raw_step_mx.grad is not None

    # Verify null-space decomposition returns finite non-negative splits.
    dec = decompose_forward_vs_nullspace(out.detach().numpy()[0], mx_hr, model.op)
    assert 0.0 <= dec["nullspace_error_fraction"] <= 1.05

    # Compare unweighted ablation net shape.
    uw = UnweightedResidualNet(channels=4, hidden=16)
    assert uw(mx_up_t, pan_hr_t, pan_lp_t).shape == mx_up_t.shape

    # Export ONNX and verify numerical parity.
    pytest.importorskip("onnxruntime")
    bench = export_onnx_and_bench(
        model,
        (mx_up_t, mx_lr_t, pan_hr_t, pan_lp_t, w_mx, w_pan),
        ("mx_up", "mx_lr", "pan_hr", "pan_lp", "w_mx", "w_pan"),
        tmp_path / "unrolled_test.onnx",
        n_warmup=2,
        n_runs=5,
    )
    assert bench["max_abs_diff_vs_pytorch"] < 1e-3
    assert bench["mean_ms"] > 0.0
