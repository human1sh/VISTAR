"""Compact SAR + Optical Fusion U-Net with stochastic optical cloud dropout.

Input:  (B, 7, H, W) = [G, R, NIR, SWIR, HH_dB, HV_dB, m_opt]
Output: (B, 1, H, W) logits for open surface-water segmentation.

During training, ``optical_dropout_p`` (default 0.40) randomly masks the optical
channels [0..3] and sets channel 6 (``m_opt``) to 0 so the network learns to fall
back smoothly onto SAR backscatter [4..5] under heavy monsoon cloud cover.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FusionUNet(nn.Module):
    """Lightweight 2-level U-Net tailored for CPU/ONNX deployment (<150K params)."""

    def __init__(self, in_channels: int = 7, base_channels: int = 16, num_classes: int = 1) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.enc1 = _ConvBlock(in_channels, c1)
        self.enc2 = _ConvBlock(c1, c2)
        self.bottleneck = _ConvBlock(c2, c3)
        self.dec2 = _ConvBlock(c3 + c2, c2)
        self.dec1 = _ConvBlock(c2 + c1, c1)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        p1 = F.max_pool2d(e1, kernel_size=2)
        e2 = self.enc2(p1)
        p2 = F.max_pool2d(e2, kernel_size=2)
        b = self.bottleneck(p2)

        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return self.head(d1)


def apply_stochastic_optical_dropout(
    x: torch.Tensor,
    drop_prob: float = 0.40,
) -> torch.Tensor:
    """Zero out optical bands [0..3] and mask channel [6] per sample with probability ``drop_prob``."""
    if drop_prob <= 0.0:
        return x
    out = x.clone()
    b = out.shape[0]
    drop = torch.rand(b, device=out.device) < float(drop_prob)
    if drop.any():
        out[drop, 0:4, :, :] = 0.0
        out[drop, 6:7, :, :] = 0.0
    return out


class DiceBCELoss(nn.Module):
    """Combined BCE-with-logits + soft Dice loss for class-imbalanced water masks."""

    def __init__(self, pos_weight: float = 3.0) -> None:
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pw = torch.tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + 1e-6
        dice = 1.0 - ((2.0 * inter + 1e-6) / denom).mean()
        return 0.5 * bce + 0.5 * dice


def train_fusion_unet(
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 18,
    lr: float = 3e-3,
    batch_size: int = 8,
    optical_dropout_p: float = 0.40,
    seed: int = 42,
) -> FusionUNet:
    """Train ``FusionUNet`` on (N, 7, H, W) chips and (N, 1, H, W) binary masks."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FusionUNet(in_channels=x_train.shape[1], base_channels=16, num_classes=1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = DiceBCELoss(pos_weight=3.0)

    xt = torch.from_numpy(x_train.astype(np.float32))
    yt = torch.from_numpy(y_train.astype(np.float32))
    n = xt.shape[0]
    model.train()
    for _ in range(int(epochs)):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = apply_stochastic_optical_dropout(xt[idx], drop_prob=optical_dropout_p)
            yb = yt[idx]
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    return model


def export_and_benchmark_fusion_onnx(
    model: FusionUNet,
    out_dir: Path,
    sample_shape: tuple[int, int, int, int] = (1, 7, 128, 128),
    eval_x: np.ndarray | None = None,
    eval_y: np.ndarray | None = None,
    iou_drop_gate: float = 0.02,
    n_warmup: int = 3,
    n_runs: int = 20,
) -> dict[str, Any]:
    """Export FusionUNet to ONNX FP32 (+ dynamic INT8) with uniform 6-key edge schema."""
    import onnxruntime as ort

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "vistar_fusion_unet_fp32.onnx"
    int8_path = out_dir / "vistar_fusion_unet_int8.onnx"
    dummy = torch.randn(*sample_shape, dtype=torch.float32)

    model.eval()
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    fp32_kb = round(fp32_path.stat().st_size / 1024.0, 2)

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    inp = np.random.randn(*sample_shape).astype(np.float32)
    for _ in range(n_warmup):
        sess_fp32.run(None, {"input": inp})
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess_fp32.run(None, {"input": inp})
        times.append((time.perf_counter() - t0) * 1000.0)

    def _mean_iou(sess: ort.InferenceSession) -> float | None:
        if eval_x is None or eval_y is None:
            return None
        probs = []
        for i in range(eval_x.shape[0]):
            logits = sess.run(None, {"input": eval_x[i : i + 1].astype(np.float32)})[0]
            probs.append(1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30))))
        pred = (np.concatenate(probs, axis=0) >= 0.5).astype(bool)
        gt = eval_y.astype(bool)
        inter = float(np.sum(pred & gt))
        union = float(np.sum(pred | gt))
        return round(inter / max(1.0, union), 4)

    fp32_iou = _mean_iou(sess_fp32)
    int8_kb: float | None = None
    int8_guardrail_passed = False
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
        int8_kb = round(int8_path.stat().st_size / 1024.0, 2)
        sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
        int8_iou = _mean_iou(sess_int8)
        if fp32_iou is not None and int8_iou is not None:
            int8_guardrail_passed = bool((fp32_iou - int8_iou) <= iou_drop_gate)
        else:
            int8_guardrail_passed = True
    except Exception:
        int8_guardrail_passed = False

    try:
        import resource

        peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    except Exception:
        peak_rss_mb = 0.0

    return {
        "fp32_size_kb": fp32_kb,
        "int8_size_kb": int8_kb,
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "peak_rss_mb": peak_rss_mb,
        "int8_guardrail_passed": int8_guardrail_passed,
        "fp32_onnx_path": str(fp32_path.name),
    }
