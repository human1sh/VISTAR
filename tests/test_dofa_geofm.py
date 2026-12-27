"""100% offline CPU-only unit tests for VISTAR v2.1 DOFA GeoFM, LoRA, metrics, LISS-4, and benchmark."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
import torch
import torch.nn as nn

from src.data.geofm_dataset import (
    CITY_SCENE_DIRS,
    MACRO_LULC_NAMES,
    build_loco_splits,
    compute_spatial_hash,
    load_liss4_chip_npz,
    tile_city_scene,
    tile_liss4_eval_scene,
)
from src.data.sar_opt_align import LISS4_WAVELENGTHS_UM, load_liss4_chip
from src.eval.geofm_metrics import (
    bootstrap_chip_ci,
    compute_ece_and_brier,
    compute_multiclass_metrics,
    compute_occluded_water_metrics,
    fit_temperature_scaling,
    select_worst_chips,
)
from src.models.dofa_geofm import (
    EOS04_ONLY_WAVELENGTHS,
    LISS3_EOS04_WAVELENGTHS,
    LISS3_ONLY_WAVELENGTHS,
    LISS4_EOS04_WAVELENGTHS,
    BalancedCEDiceLoss,
    DOFASegmenter,
    LoRALinear,
    compute_class_weights,
)


def _write_geotiff(
    path: Path,
    arr: np.ndarray,
    transform: rasterio.Affine,
    crs: str = "EPSG:32643",
    nodata: float | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype=arr.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(arr, 1)
    return path


def test_dofa_dynamic_wavelength_variable_channels() -> None:
    torch.manual_seed(42)
    model = DOFASegmenter(preset="tiny", adaptation="lora", use_dem_gate=True, num_classes=5)
    model.eval()
    b, h, w = 2, 64, 64
    aux = torch.rand(b, 3, h, w)

    configs = [
        (LISS3_EOS04_WAVELENGTHS, 6, aux),
        (LISS4_EOS04_WAVELENGTHS, 5, aux),
        (LISS3_ONLY_WAVELENGTHS, 4, None),
        (EOS04_ONLY_WAVELENGTHS, 2, None),
    ]
    with torch.no_grad():
        for wvs, ch, aux_in in configs:
            x = torch.rand(b, ch, h, w)
            logits = model(x, wvs, aux_dem_mask=aux_in)
            assert logits.shape == (b, 5, h, w)
            assert torch.all(torch.isfinite(logits))


def test_lora_linear_freeze_zero_init_and_merge() -> None:
    torch.manual_seed(7)
    base = nn.Linear(16, 24, bias=True)
    lora = LoRALinear(base, r=4, alpha=8.0)

    assert not lora.base.weight.requires_grad
    assert lora.base.bias is not None and not lora.base.bias.requires_grad
    assert lora.lora_a.requires_grad
    assert lora.lora_b.requires_grad
    assert torch.all(lora.lora_b == 0.0)

    x = torch.randn(3, 16)
    with torch.no_grad():
        assert torch.allclose(lora(x), base(x), atol=1e-6)
        lora.lora_b.normal_(mean=0.0, std=0.25)
        y_lora = lora(x)
        merged = lora.merge_lora()
        y_merged = merged(x)
        assert isinstance(merged, nn.Linear)
        assert torch.allclose(y_lora, y_merged, atol=1e-5)


def test_dofa_frozen_probe_vs_lora_trainable_params() -> None:
    probe = DOFASegmenter(preset="tiny", adaptation="frozen_probe", use_dem_gate=True, num_classes=5)
    lora = DOFASegmenter(preset="tiny", adaptation="lora", use_dem_gate=True, num_classes=5, lora_r=4)

    probe_sum = probe.trainable_parameter_summary()
    lora_sum = lora.trainable_parameter_summary()

    assert probe_sum["frozen_params"] > 0
    assert probe_sum["trainable_params"] > 0
    assert lora_sum["trainable_params"] > probe_sum["trainable_params"]
    assert lora_sum["trainable_pct"] < 100.0

    for name, p in probe.named_parameters():
        if name.startswith(("patch_embed.", "blocks.", "norm.")) or name in {"pos_embed", "cls_token"}:
            assert not p.requires_grad, f"Expected frozen param in probe: {name}"
        else:
            assert p.requires_grad, f"Expected trainable param in probe: {name}"

    for name, p in lora.named_parameters():
        if "lora_a" in name or "lora_b" in name:
            assert p.requires_grad
        elif name.startswith(("patch_embed.", "blocks.", "norm.")) or name in {"pos_embed", "cls_token"}:
            assert not p.requires_grad


def test_dofa_checkpoint_loading_maps_official_keys(tmp_path: Path) -> None:
    ref_probe = DOFASegmenter(preset="tiny", adaptation="frozen_probe", num_classes=5)
    backbone_prefixes = ("cls_token", "pos_embed", "patch_embed.", "blocks.", "norm.")

    # Build a complete official-DOFA-named state_dict (including fc_norm instead of norm)
    raw_sd: dict[str, torch.Tensor] = {}
    for k, v in ref_probe.state_dict().items():
        if not k.startswith(backbone_prefixes):
            continue
        out_k = k.replace("norm.", "fc_norm.", 1) if k.startswith("norm.") else k
        if k == "cls_token":
            raw_sd[out_k] = torch.ones_like(v) * 0.25
        elif k == "pos_embed":
            raw_sd[out_k] = torch.randn(1, 1 + 14 * 14, 64)
        elif k == "patch_embed.fclayer.w1.weight":
            raw_sd[out_k] = torch.ones_like(v) * 0.75
        elif k == "patch_embed.weight_generator.weight_tokens":
            raw_sd[out_k] = torch.ones_like(v) * 0.125
        elif k == "patch_embed.weight_generator.fc_weight.weight":
            raw_sd[out_k] = torch.ones_like(v) * 0.5
        elif k == "blocks.0.attn.qkv.weight":
            raw_sd[out_k] = torch.randn_like(v)
        elif k == "norm.weight":
            raw_sd[out_k] = torch.ones_like(v) * 2.0
        else:
            raw_sd[out_k] = torch.randn_like(v)

    expected_backbone_keys = len(raw_sd)
    raw_sd["unexpected_head.weight"] = torch.randn(10, 64)
    ckpt_path = tmp_path / "mock_dofa.pth"
    torch.save({"model": raw_sd}, ckpt_path)

    probe = DOFASegmenter(preset="tiny", adaptation="frozen_probe", num_classes=5)
    res_probe = probe.load_official_dofa_checkpoint(ckpt_path)
    assert res_probe["loaded_keys"] == expected_backbone_keys
    assert res_probe["unexpected_keys"] == 1
    assert torch.allclose(probe.cls_token, raw_sd["cls_token"])
    assert torch.allclose(probe.pos_embed, raw_sd["pos_embed"])
    assert torch.allclose(probe.patch_embed.fclayer.w1.weight, raw_sd["patch_embed.fclayer.w1.weight"])
    assert torch.allclose(
        probe.patch_embed.weight_generator.weight_tokens,
        raw_sd["patch_embed.weight_generator.weight_tokens"],
    )
    assert torch.allclose(
        probe.patch_embed.weight_generator.fc_weight.weight,
        raw_sd["patch_embed.weight_generator.fc_weight.weight"],
    )
    assert torch.allclose(probe.norm.weight, raw_sd["fc_norm.weight"])

    lora = DOFASegmenter(preset="tiny", adaptation="lora", num_classes=5, lora_r=4)
    res_lora = lora.load_official_dofa_checkpoint(ckpt_path)
    assert res_lora["loaded_keys"] == expected_backbone_keys
    assert res_lora["unexpected_keys"] == 1
    assert torch.allclose(lora.blocks[0].attn.qkv.base.weight, raw_sd["blocks.0.attn.qkv.weight"])
    assert torch.allclose(
        lora.patch_embed.weight_generator.fc_weight.weight,
        raw_sd["patch_embed.weight_generator.fc_weight.weight"],
    )


def test_multiclass_metrics_bootstrap_and_worst_chips() -> None:
    targets = np.array(
        [
            [0, 0, 1, 1, -1],
            [2, 2, 3, 4, -1],
        ],
        dtype=np.int64,
    )
    preds = np.array(
        [
            [0, 0, 1, 2, 3],  # ignore_index at (0, 4)
            [2, 2, 3, 4, 0],  # ignore_index at (1, 4)
        ],
        dtype=np.int64,
    )
    res = compute_multiclass_metrics(
        preds,
        targets,
        num_classes=5,
        ignore_index=-1,
        class_names=[MACRO_LULC_NAMES[k] for k in range(1, 6)],
    )
    assert res["pixel_accuracy"] == pytest.approx(7.0 / 8.0)
    assert res["per_class"]["tree"]["iou"] == pytest.approx(1.0)
    assert res["per_class"]["water_wetland"]["iou"] == pytest.approx(1.0)
    assert res["per_class"]["shrub_grass_barren"]["iou"] == pytest.approx(0.5)
    assert res["per_class"]["cropland"]["iou"] == pytest.approx(2.0 / 3.0)
    assert 0.7 < res["miou"] < 0.9

    ci1 = bootstrap_chip_ci([0.4, 0.5, 0.6, 0.7, 0.8], n_boot=500, seed=42)
    ci2 = bootstrap_chip_ci([0.4, 0.5, 0.6, 0.7, 0.8], n_boot=500, seed=42)
    assert ci1 == ci2
    assert ci1["ci_low"] < ci1["mean"] < ci1["ci_high"]
    assert ci1["n_chips"] == 5

    chips = [
        {"chip_id": "b", "miou": 0.4},
        {"chip_id": "a", "miou": 0.4},
        {"chip_id": "c", "miou": 0.9},
        {"chip_id": "d", "miou": 0.2},
    ]
    worst = select_worst_chips(chips, metric_key="miou", k=2)
    assert [w["chip_id"] for w in worst] == ["d", "a"]


def test_occluded_water_metrics_excludes_clear_pixels() -> None:
    gt = np.zeros((4, 4), dtype=bool)
    gt[:, :2] = True

    preds = np.zeros((4, 4), dtype=bool)
    # Clear top half (opt_mask=1): perfect predictions
    preds[:2, :2] = True
    # Occluded bottom half (opt_mask=0): predict all False -> IoU on occluded_only must be 0.0!
    opt_mask = np.zeros((4, 4), dtype=np.float32)
    opt_mask[:2, :] = 1.0
    valid = np.ones((4, 4), dtype=bool)

    res = compute_occluded_water_metrics(preds, gt, valid, opt_mask, pixel_size_m=24.0)
    assert res["full_chip"]["iou"] == pytest.approx(0.5)
    assert res["occluded_only"]["occluded_pixels"] == 8
    assert res["occluded_only"]["iou"] == pytest.approx(0.0)

    # 0% cloud case -> occluded_pixels == 0
    res_clear = compute_occluded_water_metrics(preds, gt, valid, np.ones((4, 4), dtype=np.float32))
    assert res_clear["occluded_only"]["occluded_pixels"] == 0
    assert res_clear["occluded_only"]["iou"] is None


def test_ece_brier_and_temperature_scaling_reduces_nll() -> None:
    rng = np.random.default_rng(123)
    n = 1500
    k = 5
    true_logits = rng.normal(0.0, 1.5, size=(n, k))
    probs_true = np.exp(true_logits - np.max(true_logits, axis=1, keepdims=True))
    probs_true /= probs_true.sum(axis=1, keepdims=True)
    targets = np.array([rng.choice(k, p=probs_true[i]) for i in range(n)], dtype=np.int64)

    # Overconfident logits (multiplied by 4.0)
    overconf_logits = true_logits * 4.0
    t_opt = fit_temperature_scaling(overconf_logits, targets, is_binary=False)
    assert t_opt > 2.0

    def _softmax(z: np.ndarray) -> np.ndarray:
        z_s = z - np.max(z, axis=1, keepdims=True)
        e = np.exp(z_s)
        return e / e.sum(axis=1, keepdims=True)

    p_pre = _softmax(overconf_logits)
    p_post = _softmax(overconf_logits / t_opt)
    cal_pre = compute_ece_and_brier(p_pre, targets, n_bins=15)
    cal_post = compute_ece_and_brier(p_post, targets, n_bins=15)
    assert cal_post["ece"] < cal_pre["ece"]
    assert cal_post["brier"] < cal_pre["brier"]

    # Binary ECE check
    bin_probs = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float64)
    bin_targets = np.array([1, 1, 0, 0], dtype=np.int64)
    bin_cal = compute_ece_and_brier(bin_probs, bin_targets, n_bins=5)
    assert bin_cal["n_pixels"] == 4
    assert bin_cal["brier"] < 0.05


def test_liss4_tiling_and_lulc_summary_stats(tmp_path: Path) -> None:
    assert "patna" in CITY_SCENE_DIRS
    assert "jaipur" in CITY_SCENE_DIRS
    assert LISS4_WAVELENGTHS_UM == (0.555, 0.650, 0.815)

    city = "bengaluru"
    h, w, chip_size = 64, 64, 32
    transform = from_origin(770000.0, 1440000.0, 5.8, 5.8)
    crs = "EPSG:32643"

    l4_root = tmp_path / "liss4"
    e04_root = tmp_path / "eos04"
    dem_root = tmp_path / "cartodem"
    wc_root = tmp_path / "worldcover"
    out_dir = tmp_path / "l4_out"

    for fname, val in (("BAND2.tif", 140.0), ("BAND3.tif", 120.0), ("BAND4.tif", 210.0)):
        _write_geotiff(l4_root / fname, np.full((h, w), val, dtype=np.float32), transform, crs=crs)
    _write_geotiff(e04_root / "imagery_HH.tif", np.full((h, w), 1000.0, dtype=np.float32), transform, crs=crs)
    _write_geotiff(e04_root / "imagery_HV.tif", np.full((h, w), 500.0, dtype=np.float32), transform, crs=crs)
    _write_geotiff(dem_root / "DEM.tif", np.full((h, w), 900.0, dtype=np.float32), transform, crs=crs)
    wc_arr = np.full((h, w), 10, dtype=np.uint8)
    wc_arr[:16, :16] = 80
    wc_arr[16:32, :] = 50
    _write_geotiff(wc_root / "wc.tif", wc_arr, transform, crs=crs, nodata=0)

    bands, valid, meta = load_liss4_chip(l4_root)
    assert set(bands.keys()) == {"G", "R", "NIR"}
    assert valid.shape == (h, w)
    assert meta["shape"] == (h, w)

    records, summary = tile_liss4_eval_scene(
        city=city,
        liss4_root=l4_root,
        eos04_root=e04_root,
        cartodem_root=dem_root,
        worldcover_root=wc_root,
        out_dir=out_dir,
        chip_size=chip_size,
        max_chips=120,
    )
    assert summary["kept"] == 4
    assert "lulc_class_fracs" in summary
    assert summary["lulc_class_fracs"]["tree"] > 0.0
    assert "lulc_present_classes" in records[0]

    loaded = load_liss4_chip_npz(out_dir / records[0]["npz_path"])
    assert loaded["tensor"].shape == (8, chip_size, chip_size)
    assert loaded["wavelengths_um"] == [0.555, 0.650, 0.815]
    assert loaded["sar_wavelength_token"] == 3.75


def test_benchmark_cpu_smoke_end_to_end(tmp_path: Path) -> None:
    cities = {
        "anantapur": (77.60, 14.68),
        "bengaluru": (77.59, 12.97),
    }
    chips_dir = tmp_path / "chips"
    chip_size = 32
    chips: list[dict] = []
    rng = np.random.default_rng(99)

    for city, (lon0, lat0) in cities.items():
        cdir = chips_dir / city
        cdir.mkdir(parents=True, exist_ok=True)
        for br in range(3):
            for bc in range(2):
                row0 = br * chip_size
                col0 = bc * chip_size
                cid = f"{city}_r{row0:05d}_c{col0:05d}"
                npz_rel = f"{city}/{cid}.npz"

                opt_dn = rng.integers(80, 260, size=(4, chip_size, chip_size), dtype=np.uint16)
                sar_db = rng.normal(-12.0, 2.0, size=(2, chip_size, chip_size)).astype(np.float16)
                dem_m = np.full((chip_size, chip_size), 400.0, dtype=np.float16)
                slope_deg = np.full((chip_size, chip_size), 3.0, dtype=np.float16)
                valid_mask = np.ones((chip_size, chip_size), dtype=np.uint8)
                lulc_mask = np.full((chip_size, chip_size), 3, dtype=np.uint8)
                lulc_mask[:12, :12] = 5
                lulc_mask[12:24, :12] = 1
                lulc_mask[:12, 12:24] = 4
                water_mask = (lulc_mask == 5).astype(np.uint8)

                np.savez_compressed(
                    chips_dir / npz_rel,
                    opt_dn=opt_dn,
                    sar_db=sar_db,
                    dem_m=dem_m,
                    slope_deg=slope_deg,
                    valid_mask=valid_mask,
                    water_mask=water_mask,
                    lulc_mask=lulc_mask,
                )
                w = lon0 + bc * 0.05
                s = lat0 + br * 0.05
                e = w + 0.04
                n = s + 0.04
                chips.append(
                    {
                        "chip_id": cid,
                        "city": city,
                        "row0": row0,
                        "col0": col0,
                        "chip_size": chip_size,
                        "pixel_size_m": 24.0,
                        "wgs84_bounds": [w, s, e, n],
                        "centroid_wgs84": [0.5 * (w + e), 0.5 * (s + n)],
                        "spatial_hash": compute_spatial_hash(city, (w, s, e, n)),
                        "spatial_block": [br, bc],
                        "has_water": True,
                        "water_fraction": float(water_mask.mean()),
                        "npz_path": npz_rel,
                    }
                )

    folds = build_loco_splits(chips, val_ratio=0.25, seed=42)
    manifest_path = chips_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"chips": chips, "folds": folds}), encoding="utf-8")

    # Optional synthetic LISS-4 manifest for zero-shot Task 3 smoke check
    l4_dir = tmp_path / "liss4_eval"
    (l4_dir / "bengaluru").mkdir(parents=True, exist_ok=True)
    l4_npz = l4_dir / "bengaluru" / "bengaluru_l4_0.npz"
    np.savez_compressed(
        l4_npz,
        opt_dn=rng.integers(80, 260, size=(3, chip_size, chip_size), dtype=np.uint16),
        sar_db=rng.normal(-12.0, 2.0, size=(2, chip_size, chip_size)).astype(np.float16),
        dem_m=np.full((chip_size, chip_size), 900.0, dtype=np.float16),
        slope_deg=np.full((chip_size, chip_size), 2.0, dtype=np.float16),
        valid_mask=np.ones((chip_size, chip_size), dtype=np.uint8),
        lulc_mask=np.full((chip_size, chip_size), 1, dtype=np.uint8),
    )
    l4_manifest = l4_dir / "manifest.json"
    l4_manifest.write_text(
        json.dumps(
            {
                "city": "bengaluru",
                "chips": [{"chip_id": "bengaluru_l4_0", "city": "bengaluru", "npz_path": "bengaluru/bengaluru_l4_0.npz"}],
            }
        ),
        encoding="utf-8",
    )

    out_json = tmp_path / "dofa_eval.json"
    cmd = [
        sys.executable,
        "scripts/run_v21_geofm_benchmark.py",
        "--manifest",
        str(manifest_path),
        "--liss4-manifest",
        str(l4_manifest),
        "--out-json",
        str(out_json),
        "--device",
        "cpu",
        "--dofa-preset",
        "tiny",
        "--models",
        "rf,unet,dofa_probe,dofa_lora",
        "--epochs",
        "2",
        "--batch-size",
        "2",
        "--max-chips-eval",
        "4",
    ]
    env = dict(os.environ)
    if "LD_LIBRARY_PATH" in env:
        cleaned = [p for p in env["LD_LIBRARY_PATH"].split(":") if p and "cv2" not in p]
        if cleaned:
            env["LD_LIBRARY_PATH"] = ":".join(cleaned)
        else:
            env.pop("LD_LIBRARY_PATH", None)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    assert proc.returncode == 0, f"Benchmark failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert out_json.exists()

    rep = json.loads(out_json.read_text(encoding="utf-8"))
    for model_name in ("rf", "unet", "dofa_probe", "dofa_lora"):
        assert model_name in rep["loco_results"]
        assert "miou_mean" in rep["loco_results"][model_name]["summary"]
    assert "10%" in rep["label_efficiency"]
    assert "50%" in rep["label_efficiency"]
    assert "100%" in rep["label_efficiency"]
    assert set(rep["modality_ablation"].keys()) == {"liss3_only", "eos04_only", "liss3_eos04", "liss3_eos04_dem"}
    assert "0%" in rep["cloud_sweep"] and "100%" in rep["cloud_sweep"]
    assert "dofa_probe" in rep["liss4_zeroshot"]
    assert "dofa_lora" in rep["liss4_zeroshot"]
    assert rep["schema_version"] == "2.2"
    assert "d4_eo_aug" in rep["v22_upgrades"]
    assert "multiscale_crop_aug" in rep["v22_upgrades"]

    qual_npz = tmp_path / "dofa_v22_qual_samples.npz"
    assert qual_npz.exists()
    with np.load(qual_npz) as qd:
        for k in ("l3_fcc", "l3_hh", "l3_gt", "l3_pred_clear", "l3_pred_cloud100", "l4_fcc", "l4_gt", "l4_pred"):
            assert k in qd.files


def test_balanced_ce_dice_loss_handles_imbalance_and_missing_class() -> None:
    targets_np = np.full((2, 16, 16), 0, dtype=np.int64)
    targets_np[0, :4, :4] = 1  # rare class 1 (16 px vs 496 px of class 0)
    targets_np[1, 0, 0] = 2
    targets_np[1, :2, 2:4] = -1  # ignore_index
    # classes 3 and 4 completely absent

    weights = compute_class_weights(targets_np, num_classes=5, ignore_index=-1)
    assert weights.shape == (5,)
    assert torch.all(torch.isfinite(weights))
    assert float(weights.mean()) == pytest.approx(1.0, abs=1e-5)
    assert float(weights[1]) > float(weights[0])
    assert float(weights[4]) > float(weights[0])

    loss_fn = BalancedCEDiceLoss(class_weights=weights, ignore_index=-1)
    logits = torch.randn(2, 5, 16, 16, requires_grad=True)
    targets_t = torch.from_numpy(targets_np)
    loss = loss_fn(logits, targets_t)
    assert torch.isfinite(loss)
    assert float(loss.item()) > 0.0
    loss.backward()
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))

    # All-ignored batch should also return finite zero without NaN
    all_ign = torch.full((1, 8, 8), -1, dtype=torch.long)
    logits_ign = torch.randn(1, 5, 8, 8, requires_grad=True)
    loss_ign = loss_fn(logits_ign, all_ign)
    assert torch.isfinite(loss_ign)
    assert float(loss_ign.item()) == pytest.approx(0.0)


def test_multilayer_vit_taps_and_official_checkpoint_parity(tmp_path: Path) -> None:
    ref_base = DOFASegmenter(preset="vit_base", adaptation="frozen_probe", num_classes=5)
    assert ref_base.tap_indices == (2, 5, 8, 11)

    tiny_model = DOFASegmenter(preset="tiny", adaptation="lora", num_classes=5, lora_r=4)
    assert tiny_model.tap_indices == (0, 1)

    backbone_prefixes = ("cls_token", "pos_embed", "patch_embed.", "blocks.", "norm.")
    raw_sd: dict[str, torch.Tensor] = {}
    for k, v in ref_base.state_dict().items():
        if k.startswith(backbone_prefixes):
            out_k = k.replace("norm.", "fc_norm.", 1) if k.startswith("norm.") else k
            raw_sd[out_k] = torch.zeros_like(v)

    assert len(raw_sd) == 170
    ckpt_path = tmp_path / "official_vit_base_zeros.pth"
    torch.save({"model": raw_sd}, ckpt_path)

    lora_base = DOFASegmenter(preset="vit_base", adaptation="lora", num_classes=5, lora_r=4)
    res = lora_base.load_official_dofa_checkpoint(ckpt_path)
    assert res["loaded_keys"] == 170
    assert res["unexpected_keys"] == 0

    # Verify multi-layer tap modules are trainable even in frozen_probe mode
    for name, p in ref_base.named_parameters():
        if name.startswith(("tap_projs.", "tap_fuse.", "early_skip4.")):
            assert p.requires_grad, f"Expected trainable tap param: {name}"

    # Verify forward pass shapes and finite output with tiny model
    x = torch.randn(2, 6, 64, 64)
    aux = torch.randn(2, 3, 64, 64)
    out = tiny_model(x, LISS3_EOS04_WAVELENGTHS, aux_dem_mask=aux)
    assert out.shape == (2, 5, 64, 64)
    assert torch.all(torch.isfinite(out))


def test_symmetric_modality_dropout_never_drops_both_opt_and_sar() -> None:
    from scripts.run_v21_geofm_benchmark import _apply_symmetric_modality_dropout

    torch.manual_seed(123)
    x = torch.ones(64, 9, 8, 8, dtype=torch.float32)
    out = _apply_symmetric_modality_dropout(x, p_opt=0.45, p_sar=0.45, p_dem=0.35)

    opt_dropped = (out[:, 0:4].abs().sum(dim=(1, 2, 3)) == 0.0) & (out[:, 6].abs().sum(dim=(1, 2)) == 0.0)
    sar_dropped = out[:, 4:6].abs().sum(dim=(1, 2, 3)) == 0.0
    dem_dropped = out[:, 7:9].abs().sum(dim=(1, 2, 3)) == 0.0

    assert not torch.any(opt_dropped & sar_dropped)
    assert opt_dropped.any()
    assert sar_dropped.any()
    assert dem_dropped.any()


def test_train_fold_channel_standardization_preserves_cloud_zeroing() -> None:
    from scripts.run_v21_geofm_benchmark import fit_channel_stats, standardize_chips

    rng = np.random.default_rng(7)
    x_train = np.zeros((3, 9, 16, 16), dtype=np.float32)
    for ch in range(6):
        x_train[:, ch] = 100.0 * (ch + 1) + rng.normal(0.0, 10.0 * (ch + 1), size=(3, 16, 16))
    # Constant channel check (channel 2 constant -> std clamped >= 1e-3)
    x_train[:, 2] = 50.0
    x_train[:, 6] = 1.0  # m_opt clear
    x_train[:, 7] = 500.0  # dem
    x_train[:, 8] = 5.0  # slope

    valid_train = np.ones((3, 16, 16), dtype=bool)
    # Inject massive invalid outlier pixels that must be ignored by fit_channel_stats
    valid_train[0, :4, :4] = False
    x_train[0, :6, :4, :4] = 1e6

    mean, std = fit_channel_stats(x_train, valid_train)
    assert mean.shape == (6,) and std.shape == (6,)
    assert abs(float(mean[0]) - 100.0) < 5.0
    assert float(std[2]) >= 1e-3

    x_eval = x_train.copy()
    x_eval[1, 6, :8, :8] = 0.0  # clouded region m_opt = 0
    x_eval[2, 0, 0, 0] = 1e5  # extreme outlier -> clamped to 6.0

    x_std = standardize_chips(x_eval, mean, std)
    assert np.all(x_std[:, :6] >= -6.0) and np.all(x_std[:, :6] <= 6.0)
    # Optical channels 0:4 re-zeroed wherever m_opt <= 0.5
    assert np.all(x_std[1, 0:4, :8, :8] == 0.0)
    # SAR channels 4:6 remain non-zero even under cloud occlusion
    assert np.any(x_std[1, 4:6, :8, :8] != 0.0)
    # DEM and slope remain untouched
    assert np.allclose(x_std[:, 7], 500.0)
    assert np.allclose(x_std[:, 8], 5.0)

    # 8-ch LISS-4 standardization preserves cloud zeroing on 3 optical channels
    x_l4 = np.ones((2, 8, 8, 8), dtype=np.float32) * 200.0
    x_l4[0, 5, :4, :4] = 0.0
    x_l4[:, 6] = 900.0
    x_l4_std = standardize_chips(
        x_l4,
        mean[[0, 1, 2, 4, 5]],
        std[[0, 1, 2, 4, 5]],
        sensor_indices=(0, 1, 2, 3, 4),
        opt_count=3,
        mask_ch=5,
    )
    assert np.all(x_l4_std[0, 0:3, :4, :4] == 0.0)
    assert np.any(x_l4_std[0, 3:5, :4, :4] != 0.0)
    assert np.allclose(x_l4_std[:, 6], 900.0)


def test_eo_geometric_and_multiscale_aug_preserves_shapes_and_labels() -> None:
    from scripts.run_v21_geofm_benchmark import _apply_eo_geometric_aug

    torch.manual_seed(42)
    b, c, h, w = 2, 9, 32, 32
    xb = torch.randn(b, c, h, w)
    xb[:, 6] = 1.0
    xb[:, 6, :8, :8] = 0.0
    xb[:, 0:4, :8, :8] = 0.0

    yb = torch.full((b, h, w), -1, dtype=torch.int64)
    yb[:, 4:28, 4:28] = 2
    yb[:, 8:16, 8:16] = 4
    # Place co-located marker in channel 7 (DEM) and label 3
    xb[:, 7, 10:14, 18:22] = 999.0
    yb[:, 10:14, 18:22] = 3

    # 1. Pure D4 symmetry preserves exact shapes, label values, and spatial co-location
    x_d4, y_d4 = _apply_eo_geometric_aug(xb, yb, multiscale_prob=0.0)
    assert x_d4.shape == (b, c, h, w)
    assert y_d4.shape == (b, h, w)
    assert y_d4.dtype == torch.int64
    assert set(torch.unique(y_d4).tolist()) == {-1, 2, 3, 4}
    assert torch.all((x_d4[:, 7] == 999.0) == (y_d4 == 3))

    # 2. Multi-scale random zoom keeps shapes, integer labels, binary m_opt, and cloud zeroing
    x_ms, y_ms = _apply_eo_geometric_aug(xb, yb, multiscale_prob=1.0)
    assert x_ms.shape == (b, c, h, w)
    assert y_ms.shape == (b, h, w)
    assert y_ms.dtype == torch.int64
    assert set(torch.unique(y_ms).tolist()).issubset({-1, 2, 3, 4})
    assert set(torch.unique(x_ms[:, 6]).tolist()).issubset({0.0, 1.0})
    occ = x_ms[:, 6:7] <= 0.5
    if occ.any():
        assert torch.all(x_ms[:, 0:4][occ.expand(-1, 4, -1, -1)] == 0.0)
