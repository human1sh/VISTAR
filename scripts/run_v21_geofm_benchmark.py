#!/usr/bin/env python3
"""VISTAR v2.1 DOFA GeoFM Benchmark: LOCO LULC, Label Efficiency, Cloud/Modality Sweep & LISS-4 Zero-Shot."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.geofm_dataset import MACRO_LULC_NAMES, load_chip_npz, load_liss4_chip_npz  # noqa: E402
from src.data.sar_opt_align import simulate_cloud_dropout_mask  # noqa: E402
from src.eval.geofm_metrics import (  # noqa: E402
    bootstrap_chip_ci,
    compute_ece_and_brier,
    compute_multiclass_metrics,
    compute_occluded_water_metrics,
    fit_temperature_scaling,
    select_worst_chips,
)
from src.models.dofa_geofm import (  # noqa: E402
    EOS04_ONLY_WAVELENGTHS,
    LISS3_EOS04_WAVELENGTHS,
    LISS3_ONLY_WAVELENGTHS,
    LISS4_EOS04_WAVELENGTHS,
    BalancedCEDiceLoss,
    DOFASegmenter,
    MulticlassFusionUNet,
    RandomForestLULCBaseline,
    compute_class_weights,
)

LULC_CLASS_NAMES: tuple[str, ...] = tuple(MACRO_LULC_NAMES[k] for k in range(1, 6))
NUM_CLASSES = 5
WATER_CLASS_IDX = 4  # 0-indexed water_wetland (MACRO_LULC_NAMES[5])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VISTAR v2.1 DOFA GeoFM LOCO benchmark")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/v21_geofm_chips/manifest.json"),
        help="Path to v2.1 GeoFM chip manifest.json",
    )
    parser.add_argument(
        "--liss4-manifest",
        type=Path,
        default=None,
        help="Optional LISS-4 eval manifest.json (auto-detects data/processed/v21_liss4_bengaluru/manifest.json)",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("outputs/reports/dofa_geofm_eval.json"),
        help="Output structured JSON evaluation report",
    )
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, or cuda")
    parser.add_argument(
        "--dofa-preset",
        type=str,
        default="vit_base",
        choices=["vit_base", "tiny"],
        help="DOFA backbone preset",
    )
    parser.add_argument(
        "--dofa-ckpt",
        type=Path,
        default=None,
        help="Optional path to official DOFA_ViT_base_e100.pth weights",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="rf,unet,dofa_probe,dofa_lora",
        help="Comma-separated models to evaluate: rf,unet,dofa_probe,dofa_lora",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Training epochs for neural models")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for neural models")
    parser.add_argument("--lr", type=float, default=5e-4, help="Peak learning rate for AdamW")
    parser.add_argument("--lora-r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=float, default=16.0, help="LoRA alpha scaling")
    parser.add_argument("--cloud-drop-prob", type=float, default=0.30, help="Training stochastic optical dropout")
    parser.add_argument("--max-chips-train", type=int, default=0, help="Optional cap on train/val chips (0=all)")
    parser.add_argument("--max-chips-eval", type=int, default=0, help="Optional cap on test chips (0=all)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--skip-ablations", action="store_true", help="Skip label efficiency and cloud/modality sweeps")
    parser.add_argument(
        "--save-qual-samples",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save 2 held-out qualitative sample chips to dofa_v22_qual_samples.npz",
    )
    parser.add_argument(
        "--save-qual-npz",
        type=Path,
        default=None,
        help="Optional explicit output path for qualitative sample chips .npz",
    )
    return parser.parse_args()


def _resolve_device(req: str) -> torch.device:
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_chips_by_id(
    manifest_dir: Path,
    chip_records: list[dict[str, Any]],
    chip_ids: list[str],
    cloud_frac: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    rec_map = {c["chip_id"]: c for c in chip_records}
    tensors: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    valids: list[np.ndarray] = []
    waters: list[np.ndarray] = []
    opt_masks: list[np.ndarray] = []
    meta_list: list[dict[str, Any]] = []

    rng = np.random.default_rng(seed)
    for cid in chip_ids:
        rec = rec_map[cid]
        npz_path = manifest_dir / rec["npz_path"]
        h = int(rec.get("chip_size", 224))
        opt_mask = simulate_cloud_dropout_mask((h, h), cloud_frac, rng) if cloud_frac > 0.0 else None
        sample = load_chip_npz(npz_path, optical_mask=opt_mask)
        ten = sample["tensor"]
        vm = sample["valid_mask"]
        lulc = sample["lulc_mask"]
        if lulc is not None:
            tgt = np.where(vm & (lulc > 0) & (lulc <= NUM_CLASSES), lulc.astype(np.int64) - 1, -1)
        else:
            tgt = np.full(vm.shape, -1, dtype=np.int64)
        wm = sample["water_mask"]
        if wm is None and lulc is not None:
            wm = (vm & (lulc == 5)).astype(np.uint8)
        elif wm is None:
            wm = np.zeros(vm.shape, dtype=np.uint8)

        tensors.append(ten)
        targets.append(tgt)
        valids.append(vm)
        waters.append(wm.astype(bool))
        opt_masks.append(ten[6] > 0.5)
        meta_list.append(rec)

    return {
        "x": np.stack(tensors, axis=0),
        "y": np.stack(targets, axis=0),
        "valid": np.stack(valids, axis=0),
        "water": np.stack(waters, axis=0),
        "opt_mask": np.stack(opt_masks, axis=0),
        "meta": meta_list,
    }


def fit_channel_stats(
    x_train: np.ndarray, valid_train: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel (mean, std) on channels 0..5 strictly on valid training pixels."""
    n_valid = int(np.asarray(valid_train, dtype=bool).sum())
    if n_valid == 0:
        return np.zeros(6, dtype=np.float32), np.ones(6, dtype=np.float32)

    if n_valid > 500_000:
        stride = max(2, int(np.ceil(np.sqrt(n_valid / 500_000.0))))
        xs = x_train[:, :6, ::stride, ::stride]
        vs = valid_train[:, ::stride, ::stride]
    else:
        xs = x_train[:, :6]
        vs = valid_train

    if not np.any(vs):
        return np.zeros(6, dtype=np.float32), np.ones(6, dtype=np.float32)

    vals = np.moveaxis(np.asarray(xs, dtype=np.float32), 1, -1)[np.asarray(vs, dtype=bool)]
    mean = vals.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(vals.std(axis=0, dtype=np.float64), 1e-3).astype(np.float32)
    return mean, std


def standardize_chips(
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    sensor_indices: tuple[int, ...] = (0, 1, 2, 3, 4, 5),
    opt_count: int = 4,
    mask_ch: int = 6,
) -> np.ndarray:
    """Standardize sensor channels using train-fold stats, clamp [-6, 6], and re-zero occluded optical pixels."""
    out = np.array(x, dtype=np.float32, copy=True)
    squeeze = out.ndim == 3
    if squeeze:
        out = out[None, ...]

    for i, ch in enumerate(sensor_indices):
        m = float(mean[i])
        s = max(float(std[i]), 1e-3)
        out[:, ch, :, :] = np.clip((out[:, ch, :, :] - m) / s, -6.0, 6.0)

    if opt_count > 0 and mask_ch is not None:
        opt_chs = list(sensor_indices[:opt_count])
        occluded = out[:, mask_ch : mask_ch + 1, :, :] <= 0.5
        if np.any(occluded):
            out[:, opt_chs, :, :] = np.where(occluded, 0.0, out[:, opt_chs, :, :])

    return out[0] if squeeze else out


def _apply_eo_geometric_aug(
    xb: torch.Tensor,
    yb: torch.Tensor,
    multiscale_prob: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply EO-safe D4 dihedral symmetry and optional multi-scale zoom identically to (xb, yb)."""
    out_x = xb
    out_y = yb

    if float(torch.rand(1).item()) < 0.5:
        out_x = out_x.flip(-1)
        out_y = out_y.flip(-1)
    if float(torch.rand(1).item()) < 0.5:
        out_x = out_x.flip(-2)
        out_y = out_y.flip(-2)
    rot_k = int(torch.randint(0, 4, (1,)).item())
    if rot_k > 0:
        out_x = torch.rot90(out_x, k=rot_k, dims=(-2, -1))
        out_y = torch.rot90(out_y, k=rot_k, dims=(-2, -1))

    if float(multiscale_prob) > 0.0 and float(torch.rand(1).item()) < float(multiscale_prob):
        _, c, h, w = out_x.shape
        scale = float(torch.empty(1).uniform_(0.55, 0.90).item())
        crop_h = max(2, min(h, int(round(h * scale))))
        crop_w = max(2, min(w, int(round(w * scale))))
        if crop_h < h or crop_w < w:
            top = int(torch.randint(0, h - crop_h + 1, (1,)).item())
            left = int(torch.randint(0, w - crop_w + 1, (1,)).item())
            x_crop = out_x[:, :, top : top + crop_h, left : left + crop_w]
            y_crop = out_y[:, top : top + crop_h, left : left + crop_w]

            x_dtype = out_x.dtype
            y_dtype = out_y.dtype
            out_x = F.interpolate(
                x_crop.float(), size=(h, w), mode="bilinear", align_corners=False
            ).to(dtype=x_dtype)
            if c > 6:
                m_near = F.interpolate(
                    x_crop[:, 6:7].float(), size=(h, w), mode="nearest"
                ).to(dtype=x_dtype)
                out_x[:, 6:7] = m_near
                occluded = m_near <= 0.5
                if occluded.any():
                    out_x[:, 0:4] = torch.where(occluded, torch.zeros_like(out_x[:, 0:4]), out_x[:, 0:4])
            out_y = F.interpolate(
                y_crop.unsqueeze(1).float(), size=(h, w), mode="nearest"
            ).squeeze(1).to(dtype=y_dtype)

    return out_x, out_y


def _apply_symmetric_modality_dropout(
    x: torch.Tensor,
    p_opt: float = 0.30,
    p_sar: float = 0.25,
    p_dem: float = 0.20,
) -> torch.Tensor:
    """Drop optical, SAR (never on the same sample as optical), and DEM channels independently."""
    out = x.clone()
    b = out.shape[0]
    drop_opt = torch.rand(b, device=out.device) < float(p_opt)
    drop_sar = (torch.rand(b, device=out.device) < float(p_sar)) & (~drop_opt)
    drop_dem = torch.rand(b, device=out.device) < float(p_dem)
    if drop_opt.any():
        out[drop_opt, 0:4, :, :] = 0.0
        out[drop_opt, 6:7, :, :] = 0.0
    if drop_sar.any():
        out[drop_sar, 4:6, :, :] = 0.0
    if drop_dem.any():
        out[drop_dem, 7:9, :, :] = 0.0
    return out


def _forward_neural(
    model: nn.Module,
    model_name: str,
    x_batch: torch.Tensor,
    wavelengths: tuple[float, ...] = LISS3_EOS04_WAVELENGTHS,
    use_dem: bool = True,
) -> torch.Tensor:
    if model_name == "unet":
        return model(x_batch)
    if len(wavelengths) == 4:
        x_sensor = x_batch[:, 0:4, :, :]
    elif len(wavelengths) == 2:
        x_sensor = x_batch[:, 4:6, :, :]
    else:
        x_sensor = x_batch[:, 0:6, :, :]
    aux = x_batch[:, [7, 8, 6], :, :] if use_dem else None
    return model(x_sensor, wavelengths, aux_dem_mask=aux)


def _train_neural_model(
    model_name: str,
    train_data: dict[str, Any],
    val_data: dict[str, Any],
    device: torch.device,
    dofa_preset: str,
    dofa_ckpt: Path | None,
    epochs: int,
    batch_size: int,
    lr: float,
    lora_r: int,
    lora_alpha: float,
    cloud_drop_prob: float,
    seed: int,
) -> tuple[nn.Module, dict[str, Any]]:
    _set_seed(seed)
    img_size = int(train_data["x"].shape[-1])
    if model_name == "unet":
        model: nn.Module = MulticlassFusionUNet(in_channels=9, base_channels=16, num_classes=NUM_CLASSES)
        ckpt_info: dict[str, Any] = {}
        eff_lr = max(lr, 1e-3)
    elif model_name in {"dofa_probe", "dofa_lora"}:
        adaptation = "frozen_probe" if model_name == "dofa_probe" else "lora"
        model = DOFASegmenter(
            preset=dofa_preset,
            adaptation=adaptation,
            use_dem_gate=True,
            num_classes=NUM_CLASSES,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            img_size=img_size,
        )
        ckpt_info = model.load_official_dofa_checkpoint(dofa_ckpt) if dofa_ckpt is not None else {}
        eff_lr = lr
    else:
        raise ValueError(f"Unknown neural model '{model_name}'")

    model.to(device)
    use_amp = device.type == "cuda"
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=eff_lr, weight_decay=1e-4)
    total_epochs = max(1, epochs)
    if total_epochs > 1:
        warmup_epochs = min(2, total_epochs - 1)
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.2, end_factor=1.0, total_iters=warmup_epochs
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_epochs - warmup_epochs)
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1)

    class_weights = compute_class_weights(train_data["y"], num_classes=NUM_CLASSES, ignore_index=-1)
    criterion = BalancedCEDiceLoss(class_weights=class_weights.to(device), ignore_index=-1)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    ds = TensorDataset(
        torch.from_numpy(train_data["x"]),
        torch.from_numpy(train_data["y"]),
    )
    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True, drop_last=False)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    val_x = torch.from_numpy(val_data["x"])
    val_y = torch.from_numpy(val_data["y"])

    for _ in range(total_epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            xb, yb = _apply_eo_geometric_aug(xb, yb, multiscale_prob=0.30)
            if model_name in {"dofa_probe", "dofa_lora"}:
                u = float(torch.rand(1).item())
                if u < 0.55:
                    xb_in = _apply_symmetric_modality_dropout(
                        xb, p_opt=cloud_drop_prob, p_sar=0.25, p_dem=0.20
                    )
                    batch_wvs: tuple[float, ...] = LISS3_EOS04_WAVELENGTHS
                elif u < 0.75:
                    xb_in = xb
                    batch_wvs = LISS3_ONLY_WAVELENGTHS
                else:
                    xb_in = xb
                    batch_wvs = EOS04_ONLY_WAVELENGTHS
                use_dem_batch = bool(torch.rand(1).item() >= 0.20)
            else:
                xb_in = _apply_symmetric_modality_dropout(
                    xb, p_opt=cloud_drop_prob, p_sar=0.25, p_dem=0.20
                )
                batch_wvs = LISS3_EOS04_WAVELENGTHS
                use_dem_batch = True

            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = _forward_neural(
                        model, model_name, xb_in, wavelengths=batch_wvs, use_dem=use_dem_batch
                    )
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = _forward_neural(
                    model, model_name, xb_in, wavelengths=batch_wvs, use_dem=use_dem_batch
                )
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
                optimizer.step()
        scheduler.step()

        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for i in range(0, val_x.shape[0], max(1, batch_size)):
                vxb = val_x[i : i + batch_size].to(device)
                vyb = val_y[i : i + batch_size].to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    v_logits = _forward_neural(model, model_name, vxb)
                    v_loss = criterion(v_logits, vyb)
                if torch.isfinite(v_loss):
                    val_losses.append(float(v_loss.item()))
        mean_vl = float(np.mean(val_losses)) if val_losses else float("inf")
        if mean_vl < best_val_loss:
            best_val_loss = mean_vl
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    info: dict[str, Any] = {"best_val_loss": round(best_val_loss, 6)}
    if hasattr(model, "trainable_parameter_summary"):
        info["param_summary"] = model.trainable_parameter_summary()
    if ckpt_info:
        info["checkpoint_load"] = ckpt_info
    return model, info


@torch.no_grad()
def _predict_neural_logits(
    model: nn.Module,
    model_name: str,
    x_np: np.ndarray,
    device: torch.device,
    batch_size: int = 8,
    wavelengths: tuple[float, ...] = LISS3_EOS04_WAVELENGTHS,
    use_dem: bool = True,
) -> np.ndarray:
    model.eval()
    logits_chunks: list[np.ndarray] = []
    xt = torch.from_numpy(x_np)
    for i in range(0, xt.shape[0], max(1, batch_size)):
        xb = xt[i : i + batch_size].to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            out = _forward_neural(model, model_name, xb, wavelengths=wavelengths, use_dem=use_dem)
        logits_chunks.append(out.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32))
    return np.concatenate(logits_chunks, axis=0)


def _softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / max(float(temperature), 1e-4)
    z = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z)
    return (exp_z / np.sum(exp_z, axis=-1, keepdims=True)).astype(np.float32)


def _subsample_for_calibration(
    arr: np.ndarray, targets: np.ndarray, valid: np.ndarray, max_pixels: int = 250_000
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_total = int(valid.sum())
    if n_total <= max_pixels:
        return arr, targets, valid
    stride = max(2, int(np.ceil(np.sqrt(n_total / max_pixels))))
    return arr[:, ::stride, ::stride], targets[:, ::stride, ::stride], valid[:, ::stride, ::stride]


def _evaluate_logits_split(
    logits: np.ndarray | None,
    probs_override: np.ndarray | None,
    data: dict[str, Any],
    temperature: float,
    seed: int,
) -> dict[str, Any]:
    targets = data["y"]
    valids = data["valid"]
    meta_list = data["meta"]

    if probs_override is not None:
        probs_pre = probs_override
        probs_post = probs_override
    else:
        assert logits is not None
        probs_pre = _softmax_np(logits, temperature=1.0)
        probs_post = _softmax_np(logits, temperature=temperature)

    preds = np.argmax(probs_post, axis=-1).astype(np.int64)
    overall = compute_multiclass_metrics(
        preds, targets, num_classes=NUM_CLASSES, ignore_index=-1, class_names=LULC_CLASS_NAMES
    )

    chip_records: list[dict[str, Any]] = []
    for idx, rec in enumerate(meta_list):
        cm = compute_multiclass_metrics(
            preds[idx], targets[idx], num_classes=NUM_CLASSES, ignore_index=-1, class_names=LULC_CLASS_NAMES
        )
        chip_records.append(
            {
                "chip_id": rec["chip_id"],
                "city": rec["city"],
                "miou": cm["miou"],
                "mf1": cm["mf1"],
                "pixel_accuracy": cm["pixel_accuracy"],
                "water_fraction": rec.get("water_fraction", 0.0),
            }
        )

    ci = bootstrap_chip_ci([r["miou"] for r in chip_records], n_boot=1000, seed=seed)
    worst = select_worst_chips(chip_records, metric_key="miou", k=3)

    p_pre_s, t_s, v_s = _subsample_for_calibration(probs_pre, targets, valids)
    p_post_s, _, _ = _subsample_for_calibration(probs_post, targets, valids)
    cal_pre = compute_ece_and_brier(p_pre_s, t_s, valid_mask=v_s, n_bins=15)
    cal_post = compute_ece_and_brier(p_post_s, t_s, valid_mask=v_s, n_bins=15)

    return {
        "miou": overall["miou"],
        "mf1": overall["mf1"],
        "pixel_accuracy": overall["pixel_accuracy"],
        "per_class": overall["per_class"],
        "confusion_matrix": overall["confusion_matrix"],
        "miou_bootstrap_ci": ci,
        "temperature": round(float(temperature), 4),
        "calibration_pre": {"ece": cal_pre["ece"], "mce": cal_pre["mce"], "brier": cal_pre["brier"]},
        "calibration_post": {"ece": cal_post["ece"], "mce": cal_post["mce"], "brier": cal_post["brier"]},
        "worst_chips": worst,
        "n_test_chips": len(chip_records),
    }


def _train_and_eval_fold_model(
    model_name: str,
    train_data: dict[str, Any],
    val_data: dict[str, Any],
    test_data: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, Any], Any]:
    if model_name == "rf":
        # Stream per-chip sampling (half clear, half 50% cloud-masked) without duplicating full arrays in RAM.
        rng = np.random.default_rng(args.seed)
        n_tr = train_data["x"].shape[0]
        h, w = train_data["x"].shape[-2], train_data["x"].shape[-1]
        per_chip_cap = max(128, int(np.ceil(60000 / max(n_tr, 1))))
        feat_chunks: list[np.ndarray] = []
        lbl_chunks: list[np.ndarray] = []
        for i in range(n_tr):
            xi = train_data["x"][i]
            yi = train_data["y"][i]
            vi = train_data["valid"][i]
            mask = vi & (yi >= 0) & (yi < NUM_CLASSES)
            if not np.any(mask):
                continue
            if i % 2 == 1:
                xi = xi.copy()
                cm = simulate_cloud_dropout_mask((h, w), 0.5, rng)
                xi[0:4] *= cm[None, :, :]
                xi[6] *= cm
            pts = np.moveaxis(xi, 0, -1)[mask]
            lbl = yi[mask]
            if pts.shape[0] > per_chip_cap:
                sub = rng.choice(pts.shape[0], size=per_chip_cap, replace=False)
                pts, lbl = pts[sub], lbl[sub]
            feat_chunks.append(pts)
            lbl_chunks.append(lbl)
        x_all = np.concatenate(feat_chunks, axis=0)
        y_all = np.concatenate(lbl_chunks, axis=0)
        if x_all.shape[0] > 40000:
            sub = rng.choice(x_all.shape[0], size=40000, replace=False)
            x_all, y_all = x_all[sub], y_all[sub]
        rf = RandomForestLULCBaseline(num_classes=NUM_CLASSES, n_estimators=60, max_depth=12, seed=args.seed)
        rf.clf.fit(x_all, y_all)
        del x_all, y_all, feat_chunks, lbl_chunks
        probs = np.stack(
            [np.moveaxis(rf.predict_proba_hw(test_data["x"][i]), 0, -1) for i in range(test_data["x"].shape[0])],
            axis=0,
        )
        metrics = _evaluate_logits_split(None, probs, test_data, temperature=1.0, seed=args.seed)
        return metrics, rf

    model, train_info = _train_neural_model(
        model_name=model_name,
        train_data=train_data,
        val_data=val_data,
        device=device,
        dofa_preset=args.dofa_preset,
        dofa_ckpt=args.dofa_ckpt,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        cloud_drop_prob=args.cloud_drop_prob,
        seed=args.seed,
    )
    val_logits = _predict_neural_logits(model, model_name, val_data["x"], device, batch_size=args.batch_size)
    vl_s, vt_s, vv_s = _subsample_for_calibration(val_logits, val_data["y"], val_data["valid"])
    temp = fit_temperature_scaling(vl_s, vt_s, valid_mask=vv_s, is_binary=False)

    test_logits = _predict_neural_logits(model, model_name, test_data["x"], device, batch_size=args.batch_size)
    metrics = _evaluate_logits_split(test_logits, None, test_data, temperature=temp, seed=args.seed)
    metrics["train_info"] = train_info
    return metrics, model


def _aggregate_model_folds(fold_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not fold_metrics:
        return {}
    keys = ["miou", "mf1", "pixel_accuracy"]
    summary: dict[str, Any] = {
        f"{k}_mean": round(float(np.mean([m[k] for m in fold_metrics.values()])), 6) for k in keys
    }
    summary["ece_pre_mean"] = round(
        float(np.mean([m["calibration_pre"]["ece"] for m in fold_metrics.values()])), 6
    )
    summary["ece_post_mean"] = round(
        float(np.mean([m["calibration_post"]["ece"] for m in fold_metrics.values()])), 6
    )
    summary["brier_post_mean"] = round(
        float(np.mean([m["calibration_post"]["brier"] for m in fold_metrics.values()])), 6
    )
    return summary


def main() -> None:
    args = parse_args()
    _set_seed(args.seed)
    device = _resolve_device(args.device)
    model_list = [m.strip() for m in args.models.split(",") if m.strip()]

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_dir = manifest_path.parent
    chips_meta: list[dict[str, Any]] = manifest["chips"]
    folds: dict[str, Any] = manifest["folds"]

    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    # 1. Main LOCO evaluation (100% labels, 0% synthetic cloud)
    loco_results: dict[str, dict[str, Any]] = {m: {"folds": {}, "summary": {}} for m in model_list}
    trained_fold_models: dict[tuple[str, str], Any] = {}
    fold_channel_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    qual_samples: dict[str, Any] = {}
    qual_fold = "test_bengaluru" if "test_bengaluru" in folds else next(iter(folds.keys()))
    qual_model = "dofa_lora" if "dofa_lora" in model_list else ("dofa_probe" if "dofa_probe" in model_list else None)
    want_qual = bool(args.save_qual_samples or args.save_qual_npz is not None)

    for fold_name, fold in folds.items():
        tr_ids = fold["train_ids"][: args.max_chips_train] if args.max_chips_train > 0 else fold["train_ids"]
        va_ids = fold["val_ids"][: args.max_chips_train] if args.max_chips_train > 0 else fold["val_ids"]
        te_ids = fold["test_ids"][: args.max_chips_eval] if args.max_chips_eval > 0 else fold["test_ids"]
        if not va_ids:
            va_ids = tr_ids[: max(1, len(tr_ids) // 5)]

        train_data = _load_chips_by_id(manifest_dir, chips_meta, tr_ids, cloud_frac=0.0, seed=args.seed)
        val_data = _load_chips_by_id(manifest_dir, chips_meta, va_ids, cloud_frac=0.0, seed=args.seed + 1)
        test_data = _load_chips_by_id(manifest_dir, chips_meta, te_ids, cloud_frac=0.0, seed=args.seed + 2)

        c_mean, c_std = fit_channel_stats(train_data["x"], train_data["valid"])
        fold_channel_stats[fold_name] = (c_mean, c_std)
        train_data["x"] = standardize_chips(train_data["x"], c_mean, c_std)
        val_data["x"] = standardize_chips(val_data["x"], c_mean, c_std)
        test_data["x"] = standardize_chips(test_data["x"], c_mean, c_std)

        for mname in model_list:
            metrics, trained_obj = _train_and_eval_fold_model(
                mname, train_data, val_data, test_data, args, device
            )
            loco_results[mname]["folds"][fold_name] = metrics
            if isinstance(trained_obj, nn.Module):
                trained_obj.to("cpu")
                trained_fold_models[(fold_name, mname)] = trained_obj
            print(
                f"[LOCO:{fold_name}][{mname}] mIoU={metrics['miou']:.4f} "
                f"CI=[{metrics['miou_bootstrap_ci']['ci_low']:.4f}, {metrics['miou_bootstrap_ci']['ci_high']:.4f}] "
                f"ECE_pre={metrics['calibration_pre']['ece']:.4f} ECE_post={metrics['calibration_post']['ece']:.4f}"
            )

        if want_qual and fold_name == qual_fold and qual_model is not None and len(test_data["meta"]) > 0:
            best_idx = 0
            best_score = (-1, -1.0)
            for idx in range(len(test_data["meta"])):
                yi = test_data["y"][idx]
                vi = test_data["valid"][idx] & (yi >= 0)
                n_cls = int(np.unique(yi[vi]).size) if np.any(vi) else 0
                w_frac = float((yi[vi] == WATER_CLASS_IDX).mean()) if np.any(vi) else 0.0
                score = (n_cls, min(w_frac, 0.35))
                if score > best_score:
                    best_score = score
                    best_idx = idx

            rec = test_data["meta"][best_idx]
            raw_clear = load_chip_npz(manifest_dir / rec["npz_path"])
            raw_ten = raw_clear["tensor"]
            h_q, w_q = raw_ten.shape[-2], raw_ten.shape[-1]
            raw_c100 = load_chip_npz(
                manifest_dir / rec["npz_path"], optical_mask=np.zeros((h_q, w_q), dtype=np.float32)
            )
            x_c100_std = standardize_chips(raw_c100["tensor"][None, ...], c_mean, c_std)

            q_mod = trained_fold_models[(qual_fold, qual_model)].to(device)
            pred_clr = np.argmax(
                _predict_neural_logits(
                    q_mod, qual_model, test_data["x"][best_idx : best_idx + 1], device, batch_size=1
                )[0],
                axis=-1,
            ).astype(np.int8)
            pred_c100 = np.argmax(
                _predict_neural_logits(q_mod, qual_model, x_c100_std, device, batch_size=1)[0],
                axis=-1,
            ).astype(np.int8)
            q_mod.to("cpu")

            qual_samples["l3_chip_id"] = np.array(str(rec["chip_id"]))
            qual_samples["l3_fcc"] = raw_ten[[2, 1, 0]].astype(np.float32)
            qual_samples["l3_hh"] = raw_ten[4].astype(np.float32)
            qual_samples["l3_gt"] = test_data["y"][best_idx].astype(np.int8)
            qual_samples["l3_pred_clear"] = pred_clr
            qual_samples["l3_pred_cloud100"] = pred_c100

        del train_data, val_data, test_data
        gc.collect()

    for mname in model_list:
        loco_results[mname]["summary"] = _aggregate_model_folds(loco_results[mname]["folds"])

    # 2. Ablation 1: Label efficiency (10%, 50%, 100%)
    label_efficiency: dict[str, dict[str, Any]] = {}
    if not args.skip_ablations:
        for frac_key in ("10%", "50%", "100%"):
            label_efficiency[frac_key] = {m: {"folds": {}, "summary": {}} for m in model_list}
            if frac_key == "100%":
                for mname in model_list:
                    label_efficiency[frac_key][mname] = copy.deepcopy(loco_results[mname])
                continue

            for fold_name, fold in folds.items():
                sub_ids = fold["label_subsets"].get(frac_key, fold["train_ids"])
                va_ids = fold["val_ids"][: args.max_chips_train] if args.max_chips_train > 0 else fold["val_ids"]
                te_ids = fold["test_ids"][: args.max_chips_eval] if args.max_chips_eval > 0 else fold["test_ids"]
                if args.max_chips_train > 0:
                    sub_ids = sub_ids[: args.max_chips_train]
                if not va_ids:
                    va_ids = sub_ids[: max(1, len(sub_ids) // 5)]
                sub_train = _load_chips_by_id(manifest_dir, chips_meta, sub_ids, cloud_frac=0.0, seed=args.seed)
                val_data = _load_chips_by_id(manifest_dir, chips_meta, va_ids, cloud_frac=0.0, seed=args.seed + 1)
                test_data = _load_chips_by_id(manifest_dir, chips_meta, te_ids, cloud_frac=0.0, seed=args.seed + 2)

                sub_mean, sub_std = fit_channel_stats(sub_train["x"], sub_train["valid"])
                sub_train["x"] = standardize_chips(sub_train["x"], sub_mean, sub_std)
                val_data["x"] = standardize_chips(val_data["x"], sub_mean, sub_std)
                test_data["x"] = standardize_chips(test_data["x"], sub_mean, sub_std)

                for mname in model_list:
                    metrics, _ = _train_and_eval_fold_model(
                        mname, sub_train, val_data, test_data, args, device
                    )
                    label_efficiency[frac_key][mname]["folds"][fold_name] = metrics
                del sub_train, val_data, test_data
                gc.collect()
            for mname in model_list:
                label_efficiency[frac_key][mname]["summary"] = _aggregate_model_folds(
                    label_efficiency[frac_key][mname]["folds"]
                )

    # 3. Ablation 2: Modality & Monsoon Cloud Sweep
    modality_ablation: dict[str, Any] = {}
    cloud_sweep: dict[str, Any] = {}
    dofa_ref_model = "dofa_lora" if "dofa_lora" in model_list else ("dofa_probe" if "dofa_probe" in model_list else None)

    if not args.skip_ablations and dofa_ref_model is not None:
        modality_configs = {
            "liss3_only": (LISS3_ONLY_WAVELENGTHS, False),
            "eos04_only": (EOS04_ONLY_WAVELENGTHS, False),
            "liss3_eos04": (LISS3_EOS04_WAVELENGTHS, False),
            "liss3_eos04_dem": (LISS3_EOS04_WAVELENGTHS, True),
        }
        for mod_key, (wvs, use_dem) in modality_configs.items():
            fold_scores: dict[str, Any] = {}
            for fold_name, fold in folds.items():
                te_ids = fold["test_ids"][: args.max_chips_eval] if args.max_chips_eval > 0 else fold["test_ids"]
                test_data = _load_chips_by_id(manifest_dir, chips_meta, te_ids, cloud_frac=0.0, seed=args.seed + 2)
                c_mean, c_std = fold_channel_stats[fold_name]
                test_data["x"] = standardize_chips(test_data["x"], c_mean, c_std)
                model = trained_fold_models[(fold_name, dofa_ref_model)].to(device)
                logits = _predict_neural_logits(
                    model, dofa_ref_model, test_data["x"], device, batch_size=args.batch_size, wavelengths=wvs, use_dem=use_dem
                )
                model.to("cpu")
                preds = np.argmax(logits, axis=-1).astype(np.int64)
                mm = compute_multiclass_metrics(
                    preds, test_data["y"], num_classes=NUM_CLASSES, ignore_index=-1, class_names=LULC_CLASS_NAMES
                )
                fold_scores[fold_name] = {
                    "miou": mm["miou"],
                    "mf1": mm["mf1"],
                    "pixel_accuracy": mm["pixel_accuracy"],
                }
                del test_data, logits, preds
                gc.collect()
            modality_ablation[mod_key] = {
                "model": dofa_ref_model,
                "folds": fold_scores,
                "miou_mean": round(float(np.mean([v["miou"] for v in fold_scores.values()])), 6),
                "mf1_mean": round(float(np.mean([v["mf1"] for v in fold_scores.values()])), 6),
            }

        cloud_levels = (0.0, 0.25, 0.50, 0.75, 1.00)
        sweep_models = [m for m in ("unet", "dofa_probe", "dofa_lora") if m in model_list]
        for cf in cloud_levels:
            cf_key = f"{int(round(cf * 100))}%"
            cloud_sweep[cf_key] = {}
            for mname in sweep_models:
                mious: list[float] = []
                occ_ious: list[float] = []
                full_water_ious: list[float] = []
                wc_occ_ious: list[float] = []
                wc_full_ious: list[float] = []
                for fold_name, fold in folds.items():
                    te_ids = fold["test_ids"][: args.max_chips_eval] if args.max_chips_eval > 0 else fold["test_ids"]
                    te_cloud = _load_chips_by_id(
                        manifest_dir, chips_meta, te_ids, cloud_frac=cf, seed=args.seed + int(cf * 100)
                    )
                    c_mean, c_std = fold_channel_stats[fold_name]
                    te_cloud["x"] = standardize_chips(te_cloud["x"], c_mean, c_std)
                    model = trained_fold_models[(fold_name, mname)].to(device)
                    logits = _predict_neural_logits(model, mname, te_cloud["x"], device, batch_size=args.batch_size)
                    model.to("cpu")
                    preds = np.argmax(logits, axis=-1).astype(np.int64)
                    mm = compute_multiclass_metrics(
                        preds, te_cloud["y"], num_classes=NUM_CLASSES, ignore_index=-1, class_names=LULC_CLASS_NAMES
                    )
                    mious.append(mm["miou"])

                    px_m = float(te_cloud["meta"][0].get("pixel_size_m", 24.0)) if te_cloud["meta"] else 24.0
                    ow = compute_occluded_water_metrics(
                        preds=(preds == WATER_CLASS_IDX),
                        targets=te_cloud["water"],
                        valid_mask=te_cloud["valid"],
                        optical_mask=te_cloud["opt_mask"],
                        pixel_size_m=px_m,
                    )
                    if ow["full_chip"]["iou"] is not None:
                        full_water_ious.append(float(ow["full_chip"]["iou"]))
                    if ow["occluded_only"]["iou"] is not None:
                        occ_ious.append(float(ow["occluded_only"]["iou"]))

                    ow_wc = compute_occluded_water_metrics(
                        preds=(preds == WATER_CLASS_IDX),
                        targets=(te_cloud["y"] == WATER_CLASS_IDX),
                        valid_mask=(te_cloud["valid"] & (te_cloud["y"] >= 0)),
                        optical_mask=te_cloud["opt_mask"],
                        pixel_size_m=px_m,
                    )
                    if ow_wc["full_chip"]["iou"] is not None:
                        wc_full_ious.append(float(ow_wc["full_chip"]["iou"]))
                    if ow_wc["occluded_only"]["iou"] is not None:
                        wc_occ_ious.append(float(ow_wc["occluded_only"]["iou"]))
                    del te_cloud, logits, preds
                    gc.collect()

                cloud_sweep[cf_key][mname] = {
                    "lulc_miou_mean": round(float(np.mean(mious)), 6),
                    "water_full_iou_mean": round(float(np.mean(full_water_ious)), 6) if full_water_ious else None,
                    "water_occluded_iou_mean": round(float(np.mean(occ_ious)), 6) if occ_ious else None,
                    "worldcover_water_full_iou_mean": round(float(np.mean(wc_full_ious)), 6) if wc_full_ious else None,
                    "worldcover_water_occluded_iou_mean": round(float(np.mean(wc_occ_ious)), 6) if wc_occ_ious else None,
                }

    # 4. Optional Task 3: Zero-shot LISS-4 5.8m Evaluation
    liss4_path = args.liss4_manifest
    if liss4_path is None:
        default_l4 = Path("data/processed/v21_liss4_bengaluru/manifest.json")
        if default_l4.exists():
            liss4_path = default_l4

    liss4_zeroshot: dict[str, Any] = {}
    dofa_eval_models = [m for m in ("dofa_probe", "dofa_lora") if m in model_list]
    if liss4_path is not None and Path(liss4_path).exists() and dofa_eval_models:
        l4_manifest = json.loads(Path(liss4_path).read_text(encoding="utf-8"))
        l4_dir = Path(liss4_path).parent
        l4_chips = l4_manifest["chips"][: args.max_chips_eval] if args.max_chips_eval > 0 else l4_manifest["chips"]
        l4_city = str(l4_manifest.get("city", "bengaluru"))
        zero_shot_fold = f"test_{l4_city}" if f"test_{l4_city}" in folds else next(iter(folds.keys()))

        l4_xs, l4_ys, l4_vs, l4_meta = [], [], [], []
        for rec in l4_chips:
            s = load_liss4_chip_npz(l4_dir / rec["npz_path"])
            ten = s["tensor"]  # (8, H, W) = [G, R, NIR, HH, HV, m_opt, dem, slope]
            vm = s["valid_mask"]
            lulc = s["lulc_mask"]
            tgt = (
                np.where(vm & (lulc > 0) & (lulc <= NUM_CLASSES), lulc.astype(np.int64) - 1, -1)
                if lulc is not None
                else np.full(vm.shape, -1, dtype=np.int64)
            )
            l4_xs.append(ten)
            l4_ys.append(tgt)
            l4_vs.append(vm)
            l4_meta.append(rec)

        if l4_xs:
            x_l4 = np.stack(l4_xs, axis=0)
            l4_mean, l4_std = fold_channel_stats[zero_shot_fold]
            x_l4 = standardize_chips(
                x_l4,
                l4_mean[[0, 1, 2, 4, 5]],
                l4_std[[0, 1, 2, 4, 5]],
                sensor_indices=(0, 1, 2, 3, 4),
                opt_count=3,
                mask_ch=5,
            )
            y_l4 = np.stack(l4_ys, axis=0)
            v_l4 = np.stack(l4_vs, axis=0)
            for mname in dofa_eval_models:
                model = trained_fold_models[(zero_shot_fold, mname)].to(device)
                model.eval()
                logits_list: list[np.ndarray] = []
                with torch.no_grad():
                    xt = torch.from_numpy(x_l4)
                    for i in range(0, xt.shape[0], max(1, args.batch_size)):
                        xb = xt[i : i + args.batch_size].to(device)
                        x_sens = xb[:, 0:5, :, :]  # [G, R, NIR, HH, HV]
                        aux = xb[:, [6, 7, 5], :, :]  # [dem, slope, m_opt]
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                            out = model(x_sens, LISS4_EOS04_WAVELENGTHS, aux_dem_mask=aux)
                        logits_list.append(out.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32))
                model.to("cpu")
                l4_logits = np.concatenate(logits_list, axis=0)
                l4_data = {"y": y_l4, "valid": v_l4, "meta": l4_meta}
                liss4_zeroshot[mname] = _evaluate_logits_split(
                    l4_logits, None, l4_data, temperature=1.0, seed=args.seed
                )
                liss4_zeroshot[mname]["source_fold"] = zero_shot_fold
                liss4_zeroshot[mname]["wavelengths_um"] = list(LISS4_EOS04_WAVELENGTHS)

                if want_qual and mname == qual_model:
                    best_l4_idx = 0
                    best_l4_score = (-1.0, -1)
                    for j in range(len(l4_meta)):
                        yj = y_l4[j]
                        vj = v_l4[j] & (yj >= 0)
                        wf = float((yj[vj] == WATER_CLASS_IDX).mean()) if np.any(vj) else 0.0
                        nc = int(np.unique(yj[vj]).size) if np.any(vj) else 0
                        sc = (wf, nc)
                        if sc > best_l4_score:
                            best_l4_score = sc
                            best_l4_idx = j
                    raw_l4 = load_liss4_chip_npz(l4_dir / l4_meta[best_l4_idx]["npz_path"])
                    qual_samples["l4_chip_id"] = np.array(str(l4_meta[best_l4_idx]["chip_id"]))
                    qual_samples["l4_fcc"] = raw_l4["tensor"][[2, 1, 0]].astype(np.float32)
                    qual_samples["l4_gt"] = y_l4[best_l4_idx].astype(np.int8)
                    qual_samples["l4_pred"] = np.argmax(l4_logits[best_l4_idx], axis=-1).astype(np.int8)

    if want_qual and qual_samples:
        qual_path = args.save_qual_npz if args.save_qual_npz is not None else (args.out_json.parent / "dofa_v22_qual_samples.npz")
        qual_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(qual_path, **qual_samples)
        print(f"Saved qualitative sample chips -> {qual_path}")

    report = {
        "schema_version": "2.2",
        "v22_upgrades": [
            "balanced_ce_dice",
            "train_fold_zscore_amp",
            "symmetric_modality_dropout",
            "multilayer_vit_taps",
            "d4_eo_aug",
            "multiscale_crop_aug",
        ],
        "config": {
            "manifest": str(manifest_path),
            "device": str(device),
            "dofa_preset": args.dofa_preset,
            "dofa_ckpt": str(args.dofa_ckpt) if args.dofa_ckpt is not None else None,
            "models": model_list,
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "lora_r": int(args.lora_r),
            "lora_alpha": float(args.lora_alpha),
            "seed": int(args.seed),
            "class_names": list(LULC_CLASS_NAMES),
            "cities": sorted({c["city"] for c in chips_meta}),
            "total_chips": len(chips_meta),
        },
        "loco_results": loco_results,
        "label_efficiency": label_efficiency,
        "modality_ablation": modality_ablation,
        "cloud_sweep": cloud_sweep,
        "liss4_zeroshot": liss4_zeroshot,
    }
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved evaluation report -> {args.out_json}")


if __name__ == "__main__":
    main()
