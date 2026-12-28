"""Sensor-conditioned unrolled inverse-variance Bayesian fusion solver (PyTorch + ONNX).

Key mathematical properties:
1. Exact center-aligned non-integer separable downsampling matrix D_y @ X @ D_x^T so the
   adjoint A^T matches A to machine precision (<Ax, y> == <x, A^T y>).
2. Heteroscedastic inverse-variance weights 1 / (sigma_r^2 + g * I) with explicit
   zero-weighting on saturated pixels (PAN >= sat_thresh).
3. 2-3 unrolled PGD data-consistency iterations (no fragile FFT inversion under
   spatially varying variance & non-integer scale ratios) + compact proximal denoiser.
4. Forward-model inconsistency vs. null-space hallucination error decomposition.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_center_aligned_resample_matrix(in_len: int, out_len: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Build exact 1D bilinear center-aligned resampling matrix D of shape (out_len, in_len)."""
    mat = torch.zeros((out_len, in_len), dtype=dtype)
    scale = in_len / float(out_len)
    for o in range(out_len):
        pos = (o + 0.5) * scale - 0.5
        pos = max(0.0, min(pos, float(in_len - 1)))
        i0 = int(math.floor(pos))
        i1 = min(i0 + 1, in_len - 1)
        w1 = pos - i0
        w0 = 1.0 - w1
        mat[o, i0] += w0
        mat[o, i1] += w1
    return mat


def build_gaussian_kernel_1d(sigma: float, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Build normalized symmetric 1D Gaussian PSF kernel."""
    if sigma <= 1e-4:
        return torch.tensor([1.0], dtype=dtype)
    rad = max(1, int(math.ceil(3.0 * float(sigma))))
    x = torch.arange(-rad, rad + 1, dtype=dtype)
    k = torch.exp(-0.5 * (x / float(sigma)) ** 2)
    return k / k.sum()


class SeparableMTFDownsampler(nn.Module):
    """Exact differentiable forward operator A(M) = (M * h_MTF) downsampled by (H_lr, W_lr).

    Implements both `forward(x)` and exact linear adjoint `adjoint(y)` passing
    <A x, y> == <x, A^T y> to float32 precision for arbitrary non-integer ratios.
    """

    def __init__(self, hr_hw: Tuple[int, int], lr_hw: Tuple[int, int], sigma_psf_px: float, channels: int = 4):
        super().__init__()
        self.hr_hw = hr_hw
        self.lr_hw = lr_hw
        self.channels = channels
        k1d = build_gaussian_kernel_1d(sigma_psf_px)
        self.pad = k1d.numel() // 2
        # 2D separable kernel (C, 1, k, k) stored as buffer.
        k2d = torch.outer(k1d, k1d)
        k2d = k2d / k2d.sum()
        self.register_buffer("psf", k2d.view(1, 1, k2d.shape[0], k2d.shape[1]).repeat(channels, 1, 1, 1))
        self.register_buffer("dy", build_center_aligned_resample_matrix(hr_hw[0], lr_hw[0]))
        self.register_buffer("dx", build_center_aligned_resample_matrix(hr_hw[1], lr_hw[1]))

    def _blur(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad == 0:
            return x
        # Zero padding guarantees exact transpose adjoint with conv_transpose2d.
        # (Reflection padding is handled in high-level evaluation; zero-pad keeps exact adjoint.)
        return F.conv2d(x, self.psf, padding=self.pad, groups=self.channels)

    def _blur_t(self, y: torch.Tensor) -> torch.Tensor:
        if self.pad == 0:
            return y
        return F.conv_transpose2d(y, self.psf, padding=self.pad, groups=self.channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H_hr, W_hr) -> (B, C, H_lr, W_lr)
        xb = self._blur(x)
        # Apply separable D_y @ xb @ D_x^T
        tmp = torch.einsum("oh,bchw->bcow", self.dy, xb)
        out = torch.einsum("bcow,pw->bcop", tmp, self.dx)
        return out

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        # y: (B, C, H_lr, W_lr) -> (B, C, H_hr, W_hr)
        tmp = torch.einsum("oh,bcow->bchw", self.dy, y)
        up = torch.einsum("bcow,pw->bcop", tmp, self.dx.t())
        return self._blur_t(up)


class CompactProximalNet(nn.Module):
    """Lightweight residual proximal denoiser conditioned on PAN high-pass & variance hint."""

    def __init__(self, in_ch: int = 5, out_ch: int = 4, hidden: int = 24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, out_ch, kernel_size=3, padding=1),
        )
        # Near-identity initialization so step 0 starts cleanly at physics solution.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, mx: torch.Tensor, pan_hp: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([mx, pan_hp], dim=1)
        return mx + self.net(inp)


class UnweightedResidualNet(nn.Module):
    """Ablation baseline: standard residual detail-injection CNN (M_up + f_theta(M_up, P_HP))."""

    def __init__(self, channels: int = 4, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels + 1, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, mx_up: torch.Tensor, pan_hr: torch.Tensor, pan_lp: torch.Tensor) -> torch.Tensor:
        pan_hp = pan_hr - pan_lp
        return mx_up + self.net(torch.cat([mx_up, pan_hp], dim=1))


class UnrolledBayesianFusionNet(nn.Module):
    """2-3-step unrolled inverse-variance PGD solver + compact learned proximal denoiser.

    Data-fidelity objective per sensor k:
        0.5 * || A_k(M) - M_LR ||^2_{W_MX} + 0.5 * || w_k^T M + c_k - P_HR ||^2_{W_PAN}
    where inverse-variance weights W = 1 / (sigma_r^2 + g * I) come from Phase-A PTC
    (scaled into working radiometric units) and W_PAN = 0 at saturated pixels.
    """

    def __init__(
        self,
        hr_hw: Tuple[int, int],
        lr_hw: Tuple[int, int],
        sigma_psf_px: float = 0.85,
        channels: int = 4,
        n_steps: int = 3,
        hidden: int = 24,
        pan_weights: Optional[Tuple[float, ...]] = None,
        pan_offset: float = 0.0,
        mx_var_floor: float = 1e-4,
        pan_var_floor: float = 1e-4,
    ):
        super().__init__()
        self.channels = channels
        self.n_steps = n_steps
        self.op = SeparableMTFDownsampler(hr_hw, lr_hw, sigma_psf_px, channels=channels)
        if pan_weights is None:
            pw = torch.full((channels,), 1.0 / channels, dtype=torch.float32)
        else:
            pw = torch.tensor(pan_weights, dtype=torch.float32)
        self.register_buffer("pan_w", pw.view(1, channels, 1, 1))
        self.register_buffer("pan_c", torch.tensor(float(pan_offset), dtype=torch.float32))
        self.mx_var_floor = float(mx_var_floor)
        self.pan_var_floor = float(pan_var_floor)
        # Learnable positive step sizes and data-term balance (initialized gently for stable PGD).
        self.raw_step_mx = nn.Parameter(torch.full((n_steps,), -1.2))
        self.raw_step_pan = nn.Parameter(torch.full((n_steps,), -1.8))
        self.prox = nn.ModuleList([CompactProximalNet(channels + 1, channels, hidden=hidden) for _ in range(n_steps)])

    def set_sensor_params(
        self,
        pan_weights: np.ndarray,
        pan_offset: float,
    ) -> None:
        self.pan_w.copy_(torch.tensor(pan_weights, dtype=torch.float32, device=self.pan_w.device).view(1, self.channels, 1, 1))
        self.pan_c.fill_(float(pan_offset))

    def forward(
        self,
        mx_up: torch.Tensor,
        mx_lr: torch.Tensor,
        pan_hr: torch.Tensor,
        pan_lp: torch.Tensor,
        w_mx: Optional[torch.Tensor] = None,
        w_pan: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run unrolled inverse-variance PGD iterations.

        Args:
            mx_up: Bicubic-upsampled MX initialization (B, C, H_hr, W_hr)
            mx_lr: Measured LR multispectral cube (B, C, H_lr, W_lr)
            pan_hr: Measured HR panchromatic band (B, 1, H_hr, W_hr)
            pan_lp: Low-pass PAN for denoiser edge conditioning (B, 1, H_hr, W_hr)
            w_mx: Normalized inverse-variance weights on MX_LR (B, C, H_lr, W_lr), default 1
            w_pan: Normalized inverse-variance weights on PAN_HR (B, 1, H_hr, W_hr) with 0 at sat px
        """
        m = mx_up
        pan_hp = pan_hr - pan_lp
        if w_mx is None:
            w_mx = torch.ones_like(mx_lr)
        if w_pan is None:
            w_pan = torch.ones_like(pan_hr)
        for t in range(self.n_steps):
            # 1. MX MTF data-consistency gradient: A^T [ W_MX * (A(m) - M_LR) ]
            res_mx = self.op(m) - mx_lr
            grad_mx = self.op.adjoint(w_mx * res_mx)
            # 2. PAN spectral-response data-consistency gradient: w_k * [ W_PAN * (w_k^T m + c_k - P_HR) ]
            pan_hat = torch.sum(self.pan_w * m, dim=1, keepdim=True) + self.pan_c
            res_pan = pan_hat - pan_hr
            grad_pan = self.pan_w * (w_pan * res_pan)

            eta_mx = torch.sigmoid(self.raw_step_mx[t]) * 0.8
            eta_pan = torch.sigmoid(self.raw_step_pan[t]) * 0.6
            m_dc = m - eta_mx * grad_mx - eta_pan * grad_pan
            m = self.prox[t](m_dc, pan_hp)
        # Exact analytical per-band global mean-flux conservation projection (0 extra params, ONNX-safe).
        lr_mean = torch.mean(mx_lr, dim=(2, 3), keepdim=True)
        m_mean = torch.mean(m, dim=(2, 3), keepdim=True)
        m = m + (lr_mean - m_mean)
        return m


def build_inv_var_weights(
    img: torch.Tensor,
    sigma_r2: float,
    gain: float,
    sat_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    max_ratio: float = 10.0,
) -> torch.Tensor:
    """Compute bounded normalized inverse-variance weights 1/(sigma_r^2 + g*I), 0 at saturated."""
    var = torch.clamp(float(sigma_r2) + float(gain) * torch.clamp(img, min=0.0), min=eps)
    inv_v = 1.0 / var
    med = torch.median(inv_v)
    w = torch.clamp(inv_v / torch.clamp(med, min=eps), min=1.0 / max_ratio, max=max_ratio)
    if sat_mask is not None:
        w = torch.where(sat_mask, torch.zeros_like(w), w)
    return w


def decompose_forward_vs_nullspace(
    fused: np.ndarray,
    gt: np.ndarray,
    op: SeparableMTFDownsampler,
) -> Dict[str, float]:
    """Decompose total reconstruction error into forward-model inconsistency vs null-space residual.

    Forward-model error is measured directly in LR sensor space: ||A(fused) - A(gt)||_F^2.
    Null-space residual is the orthogonal HR high-frequency error energy that A(.) annihilates.
    """
    device = op.psf.device
    ft = torch.from_numpy(np.asarray(fused, dtype=np.float32))[None, ...].to(device)
    gt_t = torch.from_numpy(np.asarray(gt, dtype=np.float32))[None, ...].to(device)
    with torch.no_grad():
        err_hr = ft - gt_t
        total_mse = float(torch.mean(err_hr * err_hr).item())
        err_lr = op(err_hr)
        fwd_mse = float(torch.mean(err_lr * err_lr).item())
        # Re-project LR residual back to HR via upsampled projection for orthogonal energy split.
        proj_hr = op.adjoint(err_lr)
        # Scale projection to least-squares amplitude along err_hr (avoids over/under-counting norm).
        denom = float(torch.sum(proj_hr * proj_hr).item())
        alpha = float(torch.sum(err_hr * proj_hr).item()) / denom if denom > 1e-12 else 0.0
        comp_fwd = alpha * proj_hr
        comp_null = err_hr - comp_fwd
        fwd_hr_mse = float(torch.mean(comp_fwd * comp_fwd).item())
        null_hr_mse = float(torch.mean(comp_null * comp_null).item())
    frac_null = null_hr_mse / max(total_mse, 1e-12)
    return {
        "total_hr_mse": total_mse,
        "forward_lr_mse": fwd_mse,
        "forward_hr_proj_mse": fwd_hr_mse,
        "nullspace_hr_mse": null_hr_mse,
        "nullspace_error_fraction": float(frac_null),
    }


def export_onnx_and_bench(
    model: nn.Module,
    sample_inputs: Tuple[torch.Tensor, ...],
    input_names: Tuple[str, ...],
    out_path: str | Path,
    n_warmup: int = 5,
    n_runs: int = 20,
) -> Dict[str, object]:
    """Export PyTorch fusion model to FP32 ONNX (opset 18) and benchmark CPU latency."""
    import onnxruntime as ort

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().cpu()
    inputs_cpu = tuple(t.detach().cpu() for t in sample_inputs)
    with torch.no_grad():
        pt_out = model_cpu(*inputs_cpu).numpy()
    torch.onnx.export(
        model_cpu,
        inputs_cpu,
        str(out_path),
        input_names=list(input_names),
        output_names=["fused_hr"],
        opset_version=18,
        do_constant_folding=True,
    )
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    feed = {k: v.numpy() for k, v in zip(input_names, inputs_cpu)}
    for _ in range(n_warmup):
        ort_out = sess.run(None, feed)[0]
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        ort_out = sess.run(None, feed)[0]
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    return {
        "onnx_path": str(out_path),
        "size_mb": float(out_path.stat().st_size / (1024 * 1024)),
        "mean_ms": float(np.mean(times_ms)),
        "p50_ms": float(np.percentile(times_ms, 50.0)),
        "p95_ms": float(np.percentile(times_ms, 95.0)),
        "max_abs_diff_vs_pytorch": max_abs_diff,
    }
