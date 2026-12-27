"""DOFA Dynamic-Wavelength GeoFM with LoRA, Gated CartoDEM Fusion, and Baselines.

100% pure PyTorch implementation (zero ``timm`` / ``peft`` dependencies) supporting:
  - Dynamic wavelength-conditioned patch embedding for arbitrary sensor channel counts
  - Pre-LN ViT backbone compatible with official ``earthflow/DOFA`` weights
  - Low-Rank Adaptation (LoRA) on attention ``qkv`` / ``proj`` with exact linear merge
  - Gated CartoDEM + optical cloud-mask encoder modulating multi-scale decoder skips
  - 9-channel ``MulticlassFusionUNet`` and ``RandomForestLULCBaseline``
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.fusion_seg_net import FusionUNet

LISS3_EOS04_WAVELENGTHS: tuple[float, ...] = (0.555, 0.650, 0.815, 1.625, 3.75, 3.75)
LISS4_EOS04_WAVELENGTHS: tuple[float, ...] = (0.555, 0.650, 0.815, 3.75, 3.75)
LISS3_ONLY_WAVELENGTHS: tuple[float, ...] = (0.555, 0.650, 0.815, 1.625)
EOS04_ONLY_WAVELENGTHS: tuple[float, ...] = (3.75, 3.75)

_DOFA_PRESETS: dict[str, dict[str, int]] = {
    "vit_base": {"embed_dim": 768, "depth": 12, "num_heads": 12, "patch_size": 16, "wv_planes": 128},
    "tiny": {"embed_dim": 64, "depth": 2, "num_heads": 4, "patch_size": 16, "wv_planes": 64},
}


def compute_class_weights(
    targets: np.ndarray,
    num_classes: int = 5,
    ignore_index: int = -1,
    power: float = 0.5,
    min_w: float = 0.5,
    max_w: float = 4.0,
) -> torch.Tensor:
    """Compute smooth inverse-frequency class weights from training targets only."""
    t = np.asarray(targets, dtype=np.int64)
    valid = (t != int(ignore_index)) & (t >= 0) & (t < int(num_classes))
    if not np.any(valid):
        return torch.ones(int(num_classes), dtype=torch.float32)

    counts = np.bincount(t[valid], minlength=int(num_classes))[: int(num_classes)].astype(np.float64)
    pos_counts = counts[counts > 0]
    median_count = float(np.median(pos_counts)) if pos_counts.size > 0 else 1.0
    raw = (median_count / np.maximum(counts, 1.0)) ** float(power)
    clipped = np.clip(raw, float(min_w), float(max_w))
    normed = clipped / max(float(np.mean(clipped)), 1e-8)
    return torch.tensor(normed, dtype=torch.float32)


class BalancedCEDiceLoss(nn.Module):
    """Class-balanced Cross-Entropy + Soft Multi-Class Dice loss safe against missing classes."""

    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        ignore_index: int = -1,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.detach().to(dtype=torch.float32).clone())
        else:
            self.class_weights: torch.Tensor | None = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        targets_l = targets.long()
        valid = (targets_l != self.ignore_index) & (targets_l >= 0) & (targets_l < logits_f.shape[1])
        if not valid.any():
            return logits_f.sum() * 0.0

        w = (
            self.class_weights.to(device=logits_f.device, dtype=logits_f.dtype)
            if self.class_weights is not None
            else None
        )
        ce_targets = torch.where(valid, targets_l, torch.full_like(targets_l, self.ignore_index))
        ce_loss = F.cross_entropy(logits_f, ce_targets, weight=w, ignore_index=self.ignore_index)

        probs = F.softmax(logits_f, dim=1)
        safe_targets = torch.where(valid, targets_l, torch.zeros_like(targets_l))
        one_hot = F.one_hot(safe_targets, num_classes=logits_f.shape[1]).permute(0, 3, 1, 2).to(dtype=logits_f.dtype)
        valid_f = valid.unsqueeze(1).to(dtype=logits_f.dtype)
        probs_v = probs * valid_f
        one_hot_v = one_hot * valid_f

        intersection = (probs_v * one_hot_v).sum(dim=(0, 2, 3))
        union = probs_v.sum(dim=(0, 2, 3)) + one_hot_v.sum(dim=(0, 2, 3))
        present = one_hot_v.sum(dim=(0, 2, 3)) > 0
        dice_per_class = (2.0 * intersection + 1e-5) / (union + 1e-5)
        dice_loss = 1.0 - dice_per_class[present].mean() if present.any() else logits_f.sum() * 0.0

        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around a frozen ``nn.Linear`` layer."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        self.base = base
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)

        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.lora_a = nn.Parameter(
            torch.empty(self.r, self.in_features, dtype=base.weight.dtype, device=base.weight.device)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(self.out_features, self.r, dtype=base.weight.dtype, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return base_out + lora_out

    def merge_lora(self) -> nn.Linear:
        """Fold LoRA delta ``(lora_b @ lora_a) * scaling`` into a standard ``nn.Linear``."""
        has_bias = self.base.bias is not None
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=has_bias,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta = (self.lora_b @ self.lora_a) * self.scaling
            merged.weight.copy_(self.base.weight + delta)
            if has_bias and self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def get_1d_sincos_wavelength_embed(embed_dim: int, wavelengths_um: torch.Tensor) -> torch.Tensor:
    """Compute DOFA-style 1D sinusoidal encoding over ``wavelengths_um * 1000.0`` (nm)."""
    if embed_dim <= 0:
        raise ValueError(f"embed_dim must be positive, got {embed_dim}")
    pos = wavelengths_um.reshape(-1).to(dtype=torch.float32) * 1000.0
    half = embed_dim // 2
    if half > 0:
        omega = torch.arange(half, dtype=torch.float32, device=pos.device) / float(max(half, 1))
        omega = 1.0 / (10000.0**omega)
        out = pos.unsqueeze(1) * omega.unsqueeze(0)
        emb = torch.cat([torch.sin(out), torch.cos(out)], dim=1)
    else:
        emb = torch.empty((pos.shape[0], 0), dtype=torch.float32, device=pos.device)
    if embed_dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class FCResLayer(nn.Module):
    """Residual wavelength-embedding MLP matching official ``zhu-xlab/DOFA``."""

    def __init__(self, linear_size: int = 128) -> None:
        super().__init__()
        self.w1 = nn.Linear(linear_size, linear_size)
        self.w2 = nn.Linear(linear_size, linear_size)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.w2(self.act(self.w1(x))))


class TransformerWeightGenerator(nn.Module):
    """Transformer hypernetwork generating dynamic Conv2d kernels & biases from wavelengths."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        embed_dim: int,
        num_heads: int = 4,
        num_layers: int = 1,
        dim_feedforward: int = 2048,
        wt_num: int = 128,
    ) -> None:
        super().__init__()
        self.wt_num = int(wt_num)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=int(input_dim),
            nhead=int(num_heads),
            dim_feedforward=int(dim_feedforward),
            activation="gelu",
            norm_first=False,
            batch_first=False,
            dropout=0.0,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=int(num_layers),
            enable_nested_tensor=False,
        )
        self.fc_weight = nn.Linear(int(input_dim), int(output_dim))
        self.fc_bias = nn.Linear(int(input_dim), int(embed_dim))
        self.weight_tokens = nn.Parameter(torch.empty(self.wt_num, int(input_dim)))
        self.bias_token = nn.Parameter(torch.empty(1, int(input_dim)))
        nn.init.normal_(self.weight_tokens, std=0.02)
        nn.init.normal_(self.bias_token, std=0.02)

    def forward(self, pos_wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat(
            [
                self.weight_tokens.to(dtype=pos_wave.dtype),
                pos_wave,
                self.bias_token.to(dtype=pos_wave.dtype),
            ],
            dim=0,
        )
        out = self.transformer_encoder(x)
        weights = self.fc_weight(out[self.wt_num : -1] + pos_wave)
        bias = self.fc_bias(out[-1])
        return weights, bias


class DynamicWavelengthPatchEmbed(nn.Module):
    """Wavelength-conditioned dynamic patch embedding matching official DOFA ``Dynamic_MLP_OFA``."""

    def __init__(
        self,
        wv_planes: int = 128,
        embed_dim: int = 768,
        patch_size: int = 16,
    ) -> None:
        super().__init__()
        self.wv_planes = int(wv_planes)
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)

        self.fclayer = FCResLayer(self.wv_planes)
        self.weight_generator = TransformerWeightGenerator(
            input_dim=self.wv_planes,
            output_dim=self.patch_size * self.patch_size * self.embed_dim,
            embed_dim=self.embed_dim,
            num_heads=4,
            num_layers=1,
            dim_feedforward=2048 if self.wv_planes >= 128 else self.wv_planes * 2,
            wt_num=128 if self.wv_planes >= 128 else 16,
        )

    def forward(
        self,
        x: torch.Tensor,
        wavelengths: Sequence[float] | torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        _, c, _, _ = x.shape
        if isinstance(wavelengths, torch.Tensor):
            wv = wavelengths.to(device=x.device, dtype=torch.float32).reshape(-1)
        else:
            wv = torch.tensor(list(wavelengths), device=x.device, dtype=torch.float32).reshape(-1)
        if wv.numel() != c:
            raise ValueError(f"Expected {c} wavelengths matching input channels, got {wv.numel()}")

        waves = self.fclayer(get_1d_sincos_wavelength_embed(self.wv_planes, wv).to(dtype=x.dtype))
        weight, bias = self.weight_generator(waves)
        dynamic_weight = (
            weight.view(c, self.patch_size, self.patch_size, self.embed_dim)
            .permute(3, 0, 1, 2)
            .contiguous()
            * 0.01
        )
        bias = bias.view(self.embed_dim) * 0.01

        feats = F.conv2d(x, dynamic_weight, bias=bias, stride=self.patch_size, padding=1, dilation=1)
        h_p, w_p = feats.shape[-2], feats.shape[-1]
        out_tokens = feats.flatten(2).transpose(1, 2).contiguous()
        return out_tokens, (h_p, w_p)


class _Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        lora_r: int = 0,
        lora_alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = dim // self.num_heads
        self.scale = self.head_dim**-0.5

        qkv_lin = nn.Linear(dim, dim * 3, bias=True)
        proj_lin = nn.Linear(dim, dim, bias=True)
        if lora_r > 0:
            self.qkv: nn.Module = LoRALinear(qkv_lin, r=lora_r, alpha=lora_alpha)
            self.proj: nn.Module = LoRALinear(proj_lin, r=lora_r, alpha=lora_alpha)
        else:
            self.qkv = qkv_lin
            self.proj = proj_lin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class _MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _TransformerBlock(nn.Module):
    """Standard Pre-LN ViT block matching official ViT naming (``norm1``, ``attn``, ``norm2``, ``mlp``)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        lora_r: int = 0,
        lora_alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim, num_heads, lora_r=lora_r, lora_alpha=lora_alpha)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _MLP(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class GatedTerrainEncoder(nn.Module):
    """Lightweight conv stem encoding ``[dem_elev, dem_slope, m_opt]`` into gated multi-scale cues."""

    def __init__(self, in_channels: int = 3, embed_dim: int = 768, base_channels: int = 32) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.stem1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
        )
        self.stem2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU(),
        )
        self.stem4 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.GELU(),
        )
        self.stem8 = nn.Sequential(
            nn.Conv2d(c3, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.GELU(),
        )
        self.to_patch = nn.Sequential(
            nn.Conv2d(c3, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        self.patch_gate = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)
        self.skip1_gate = nn.Conv2d(c1, c1, kernel_size=1)
        self.skip2_gate = nn.Conv2d(c2, c2, kernel_size=1)
        self.skip4_gate = nn.Conv2d(c3, c3, kernel_size=1)
        self.skip8_gate = nn.Conv2d(c3, c3, kernel_size=1)

    def forward(
        self, aux_dem_mask: torch.Tensor, patch_hw: tuple[int, int]
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        s1 = self.stem1(aux_dem_mask)
        s2 = self.stem2(s1)
        s4 = self.stem4(s2)
        s8 = self.stem8(s4)
        sp = self.to_patch(s8)
        if sp.shape[-2:] != patch_hw:
            sp = F.interpolate(sp, size=patch_hw, mode="bilinear", align_corners=False)

        return {
            "patch": (sp, torch.sigmoid(self.patch_gate(sp))),
            "s8": (s8, torch.sigmoid(self.skip8_gate(s8))),
            "s4": (s4, torch.sigmoid(self.skip4_gate(s4))),
            "s2": (s2, torch.sigmoid(self.skip2_gate(s2))),
            "s1": (s1, torch.sigmoid(self.skip1_gate(s1))),
        }


class _DecoderStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(
        self,
        x: torch.Tensor,
        target_hw: tuple[int, int],
        skip: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        up = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        if skip is not None:
            feat, gate = skip
            if feat.shape[-2:] != target_hw:
                feat = F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False)
                gate = F.interpolate(gate, size=target_hw, mode="bilinear", align_corners=False)
            gated_skip = feat * gate
        else:
            gated_skip = torch.zeros(
                (up.shape[0], self.conv[0].in_channels - up.shape[1], target_hw[0], target_hw[1]),
                device=up.device,
                dtype=up.dtype,
            )
        return self.conv(torch.cat([up, gated_skip], dim=1))


def _interpolate_pos_embed(
    pos_embed: torch.Tensor,
    src_hw: tuple[int, int],
    dst_hw: tuple[int, int],
) -> torch.Tensor:
    if src_hw == dst_hw:
        return pos_embed
    b, _, dim = pos_embed.shape
    pe = pos_embed.transpose(1, 2).reshape(b, dim, src_hw[0], src_hw[1])
    pe_resized = F.interpolate(pe, size=dst_hw, mode="bicubic", align_corners=False)
    return pe_resized.flatten(2).transpose(1, 2).contiguous()


class DOFASegmenter(nn.Module):
    """DOFA Dynamic-Wavelength ViT Segmenter with LoRA & Gated CartoDEM fusion."""

    def __init__(
        self,
        preset: str = "vit_base",
        adaptation: str = "lora",
        use_dem_gate: bool = True,
        num_classes: int = 5,
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        img_size: int = 224,
    ) -> None:
        super().__init__()
        if preset not in _DOFA_PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Expected one of {sorted(_DOFA_PRESETS)}")
        if adaptation not in {"frozen_probe", "lora", "full"}:
            raise ValueError(f"Unknown adaptation '{adaptation}'. Expected 'frozen_probe', 'lora', or 'full'")

        cfg = _DOFA_PRESETS[preset]
        self.preset = preset
        self.adaptation = adaptation
        self.use_dem_gate = bool(use_dem_gate)
        self.num_classes = int(num_classes)
        self.embed_dim = int(cfg["embed_dim"])
        self.depth = int(cfg["depth"])
        self.num_heads = int(cfg["num_heads"])
        self.patch_size = int(cfg["patch_size"])
        self.default_grid_hw = (img_size // self.patch_size, img_size // self.patch_size)

        eff_lora_r = int(lora_r) if adaptation == "lora" else 0
        self.patch_embed = DynamicWavelengthPatchEmbed(
            wv_planes=int(cfg["wv_planes"]),
            embed_dim=self.embed_dim,
            patch_size=self.patch_size,
        )
        n_patches = self.default_grid_hw[0] * self.default_grid_hw[1]
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, self.embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList(
            [
                _TransformerBlock(
                    dim=self.embed_dim,
                    num_heads=self.num_heads,
                    mlp_ratio=4.0,
                    lora_r=eff_lora_r,
                    lora_alpha=lora_alpha,
                )
                for _ in range(self.depth)
            ]
        )
        self.norm = nn.LayerNorm(self.embed_dim, eps=1e-6)

        dem_base = 32 if self.embed_dim >= 256 else 16
        self.terrain_encoder = (
            GatedTerrainEncoder(in_channels=3, embed_dim=self.embed_dim, base_channels=dem_base)
            if self.use_dem_gate
            else None
        )

        dec_c = [dem_base * 4, dem_base * 4, dem_base * 2, dem_base]
        self.tap_indices: tuple[int, ...] = (
            (2, 5, 8, 11)
            if self.depth >= 12
            else tuple(sorted({max(0, int(round((i + 1) * self.depth / 4)) - 1) for i in range(4)}))
        )
        tap_dim = dem_base * 4
        self.tap_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(self.embed_dim, tap_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(tap_dim),
                    nn.GELU(),
                )
                for _ in self.tap_indices
            ]
        )
        self.tap_fuse = nn.Sequential(
            nn.Conv2d(tap_dim * len(self.tap_indices), self.embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.embed_dim),
            nn.GELU(),
        )
        self.early_skip4 = nn.Sequential(
            nn.Conv2d(tap_dim, dec_c[1], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dec_c[1]),
            nn.GELU(),
        )

        skip_c = [dem_base * 4, dem_base * 4, dem_base * 2, dem_base] if self.use_dem_gate else [0, 0, 0, 0]
        self.dec8 = _DecoderStage(self.embed_dim, skip_c[0], dec_c[0])
        self.dec4 = _DecoderStage(dec_c[0], skip_c[1], dec_c[1])
        self.dec2 = _DecoderStage(dec_c[1], skip_c[2], dec_c[2])
        self.dec1 = _DecoderStage(dec_c[2], skip_c[3], dec_c[3])
        self.head = nn.Conv2d(dec_c[3], self.num_classes, kernel_size=1)

        self._apply_adaptation_freeze()

    def _apply_adaptation_freeze(self) -> None:
        if self.adaptation == "full":
            for p in self.parameters():
                p.requires_grad_(True)
            return

        # Freeze backbone (patch_embed, cls_token, pos_embed, blocks, norm) first.
        for mod in (self.patch_embed, self.blocks, self.norm):
            for p in mod.parameters():
                p.requires_grad_(False)
        self.cls_token.requires_grad_(False)
        self.pos_embed.requires_grad_(False)

        if self.adaptation == "lora":
            for name, p in self.blocks.named_parameters():
                if "lora_a" in name or "lora_b" in name:
                    p.requires_grad_(True)

        # Decoder, multi-layer ViT taps, terrain gate, and segmentation head are always trainable.
        for mod in (
            self.terrain_encoder,
            self.tap_projs,
            self.tap_fuse,
            self.early_skip4,
            self.dec8,
            self.dec4,
            self.dec2,
            self.dec1,
            self.head,
        ):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)

    def trainable_parameter_summary(self) -> dict[str, int | float]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        pct = 100.0 * trainable / max(total, 1)
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "frozen_params": int(frozen),
            "trainable_pct": round(float(pct), 4),
        }

    def load_official_dofa_checkpoint(self, ckpt_path: Path) -> dict[str, Any]:
        """Load official ``earthflow/DOFA`` ViT weights cleanly with strict=False."""
        ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            if "model" in ckpt and isinstance(ckpt["model"], dict):
                raw_sd = ckpt["model"]
            elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
                raw_sd = ckpt["state_dict"]
            else:
                raw_sd = ckpt
        else:
            raise ValueError(f"Unsupported checkpoint payload type: {type(ckpt)}")

        model_sd = self.state_dict()
        mapped: dict[str, torch.Tensor] = {}
        unexpected: list[str] = []

        for orig_k, val in raw_sd.items():
            if not isinstance(val, torch.Tensor):
                continue
            k = orig_k
            for prefix in ("module.", "backbone."):
                if k.startswith(prefix):
                    k = k[len(prefix) :]

            # Handle fc_norm -> norm if needed
            if k.startswith("fc_norm.") and "norm." + k[len("fc_norm.") :] in model_sd:
                k = "norm." + k[len("fc_norm.") :]

            # Map blocks.*.attn.{qkv,proj}.{weight,bias} into LoRALinear.base.* when LoRA is active
            if ".attn.qkv." in k and k not in model_sd:
                cand = k.replace(".attn.qkv.", ".attn.qkv.base.")
                if cand in model_sd:
                    k = cand
            if ".attn.proj." in k and k not in model_sd:
                cand = k.replace(".attn.proj.", ".attn.proj.base.")
                if cand in model_sd:
                    k = cand

            # Handle pos_embed (1 + n_patches with CLS token at index 0)
            if k == "pos_embed":
                pe = val
                target_n = self.pos_embed.shape[1]
                if pe.ndim == 3 and pe.shape[2] == self.embed_dim:
                    if pe.shape[1] == target_n:
                        mapped[k] = pe
                        continue
                    if int(math.isqrt(pe.shape[1] - 1)) ** 2 == (pe.shape[1] - 1):
                        cls_pe = pe[:, :1, :]
                        patch_pe = pe[:, 1:, :]
                        side = int(math.isqrt(patch_pe.shape[1]))
                        patch_pe = _interpolate_pos_embed(patch_pe, (side, side), self.default_grid_hw)
                        pe = torch.cat([cls_pe, patch_pe], dim=1)
                    elif int(math.isqrt(pe.shape[1])) ** 2 == pe.shape[1]:
                        side = int(math.isqrt(pe.shape[1]))
                        patch_pe = _interpolate_pos_embed(pe, (side, side), self.default_grid_hw)
                        pe = torch.cat([self.pos_embed[:, :1, :].to(dtype=patch_pe.dtype), patch_pe], dim=1)
                    if pe.shape == self.pos_embed.shape:
                        mapped[k] = pe
                        continue

            if k in model_sd and model_sd[k].shape == val.shape:
                mapped[k] = val
            else:
                unexpected.append(orig_k)

        res = self.load_state_dict(mapped, strict=False)
        return {
            "loaded_keys": len(mapped),
            "missing_keys": len(res.missing_keys),
            "unexpected_keys": len(unexpected),
        }

    def forward(
        self,
        x_sensor: torch.Tensor,
        wavelengths: Sequence[float],
        aux_dem_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, _, h, w = x_sensor.shape
        tokens, patch_hw = self.patch_embed(x_sensor, wavelengths)
        pe_patch = _interpolate_pos_embed(
            self.pos_embed[:, 1:, :], self.default_grid_hw, patch_hw
        ).to(dtype=tokens.dtype)
        x = tokens + pe_patch
        cls_tok = (self.cls_token + self.pos_embed[:, :1, :]).to(dtype=tokens.dtype).expand(b, -1, -1)
        x = torch.cat([cls_tok, x], dim=1)

        tap_map = {blk_idx: tap_i for tap_i, blk_idx in enumerate(self.tap_indices)}
        tap_feats: list[torch.Tensor] = []
        last_idx = self.depth - 1
        for idx, blk in enumerate(self.blocks):
            x = blk(x)
            if idx in tap_map:
                tok = self.norm(x[:, 1:, :]) if idx == last_idx else x[:, 1:, :]
                tap_2d = tok.transpose(1, 2).reshape(b, self.embed_dim, patch_hw[0], patch_hw[1])
                tap_feats.append(self.tap_projs[tap_map[idx]](tap_2d))

        x_norm = self.norm(x[:, 1:, :])
        feat_final = x_norm.transpose(1, 2).reshape(b, self.embed_dim, patch_hw[0], patch_hw[1])
        feat = feat_final + self.tap_fuse(torch.cat(tap_feats, dim=1))

        terrain_feats: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
        if self.terrain_encoder is not None and aux_dem_mask is not None:
            terrain_feats = self.terrain_encoder(aux_dem_mask, patch_hw)
            t_patch, p_gate = terrain_feats["patch"]
            feat = feat + p_gate * t_patch

        hw8 = (max(1, h // 8), max(1, w // 8))
        hw4 = (max(1, h // 4), max(1, w // 4))
        hw2 = (max(1, h // 2), max(1, w // 2))
        hw1 = (h, w)

        d8 = self.dec8(feat, hw8, terrain_feats["s8"] if terrain_feats is not None else None)
        d4 = self.dec4(d8, hw4, terrain_feats["s4"] if terrain_feats is not None else None)
        d4 = d4 + F.interpolate(self.early_skip4(tap_feats[0]), size=hw4, mode="bilinear", align_corners=False)
        d2 = self.dec2(d4, hw2, terrain_feats["s2"] if terrain_feats is not None else None)
        d1 = self.dec1(d2, hw1, terrain_feats["s1"] if terrain_feats is not None else None)
        logits = self.head(d1)
        if logits.shape[-2:] != (h, w):
            logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        return logits


class MulticlassFusionUNet(nn.Module):
    """9-channel SAR+Optical+DEM U-Net supporting 5-class LULC or binary water segmentation."""

    def __init__(self, in_channels: int = 9, base_channels: int = 16, num_classes: int = 5) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.unet = FusionUNet(in_channels=in_channels, base_channels=base_channels, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.unet(x)


class RandomForestLULCBaseline:
    """Pixel-level Random Forest supporting multi-class LULC (0..K-1, ignoring -1) & binary masks."""

    def __init__(
        self,
        num_classes: int = 5,
        n_estimators: int = 80,
        max_depth: int = 14,
        seed: int = 42,
    ) -> None:
        self.num_classes = int(num_classes)
        self.seed = int(seed)
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=seed,
            n_jobs=1,
            class_weight="balanced_subsample",
        )

    def fit_chips(
        self,
        xs: Sequence[np.ndarray] | np.ndarray,
        ys: Sequence[np.ndarray] | np.ndarray,
        valids: Sequence[np.ndarray] | np.ndarray,
        max_samples: int = 50000,
    ) -> "RandomForestLULCBaseline":
        n_chips = len(xs)
        if n_chips == 0:
            raise ValueError("No valid labeled pixels found for RandomForestLULCBaseline.fit_chips")
        rng = np.random.default_rng(self.seed)
        per_chip_cap = max(256, int(math.ceil((max_samples * 1.5) / max(n_chips, 1))))

        feat_chunks: list[np.ndarray] = []
        lbl_chunks: list[np.ndarray] = []
        for x_chw, y_hw, v_hw in zip(xs, ys, valids):
            x_arr = np.asarray(x_chw, dtype=np.float32)
            y_arr = np.asarray(y_hw, dtype=np.int64)
            v_arr = np.asarray(v_hw, dtype=bool)
            mask = v_arr & (y_arr >= 0) & (y_arr < self.num_classes)
            if not np.any(mask):
                continue
            pts = np.moveaxis(x_arr, 0, -1)[mask]
            lbl = y_arr[mask]
            if pts.shape[0] > per_chip_cap:
                sub_idx = rng.choice(pts.shape[0], size=per_chip_cap, replace=False)
                pts, lbl = pts[sub_idx], lbl[sub_idx]
            feat_chunks.append(pts)
            lbl_chunks.append(lbl)

        if not feat_chunks:
            raise ValueError("No valid labeled pixels found for RandomForestLULCBaseline.fit_chips")

        x_all = np.concatenate(feat_chunks, axis=0)
        y_all = np.concatenate(lbl_chunks, axis=0)
        if x_all.shape[0] > max_samples:
            idx = rng.choice(x_all.shape[0], size=max_samples, replace=False)
            x_all, y_all = x_all[idx], y_all[idx]

        self.clf.fit(x_all, y_all)
        return self

    def predict_proba_hw(self, x_chw: np.ndarray) -> np.ndarray:
        c, h, w = x_chw.shape
        flat = np.moveaxis(np.asarray(x_chw, dtype=np.float32), 0, -1).reshape(h * w, c)
        raw_probs = self.clf.predict_proba(flat)
        full_probs = np.zeros((h * w, self.num_classes), dtype=np.float32)
        for col_idx, cls_id in enumerate(self.clf.classes_):
            cid = int(cls_id)
            if 0 <= cid < self.num_classes:
                full_probs[:, cid] = raw_probs[:, col_idx]
        return np.moveaxis(full_probs.reshape(h, w, self.num_classes), -1, 0).astype(np.float32)

    def predict_hw(self, x_chw: np.ndarray) -> np.ndarray:
        probs = self.predict_proba_hw(x_chw)
        return np.argmax(probs, axis=0).astype(np.int64)
