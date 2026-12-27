"""Offline CPU-only unit tests for VISTAR v2.1 multi-sensor chip builder and LOCO guards."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.data.geofm_dataset import (
    build_loco_splits,
    compute_spatial_hash,
    load_chip_npz,
    remap_worldcover_to_macro,
    tile_city_scene,
    validate_chip_qa,
    verify_loco_splits,
)
from src.data.sar_opt_align import (
    EOS04_DOFA_WAVELENGTH_TOKEN,
    LISS3_WAVELENGTHS_UM,
    V21_CHANNEL_NAMES,
    build_multimodal_tensor,
    load_cartodem_to_grid,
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


def test_multimodal_tensor_cloud_mask_and_fixed_scaling() -> None:
    shape = (16, 16)
    g = np.full(shape, 256.0, dtype=np.float32)  # 256 / 512 = 0.5
    r = np.full(shape, 1024.0, dtype=np.float32)  # clipped to 1.0
    nir = np.full(shape, 128.0, dtype=np.float32)  # 0.25
    swir = np.full(shape, 64.0, dtype=np.float32)  # 0.125
    hh = np.full(shape, -14.0, dtype=np.float32)  # (-14 - (-28)) / 28 = 0.5
    hv = np.full(shape, -21.0, dtype=np.float32)  # 0.25
    elev = np.full(shape, 750.0, dtype=np.float32)  # 750 / 1500 = 0.5
    slope = np.full(shape, 22.5, dtype=np.float32)  # 22.5 / 45 = 0.5

    m_opt = np.ones(shape, dtype=np.float32)
    m_opt[:8, :] = 0.0

    ten = build_multimodal_tensor(g, r, nir, swir, hh, hv, elev, slope, optical_mask=m_opt)
    assert ten.shape == (9, 16, 16)
    assert ten.dtype == np.float32
    assert len(V21_CHANNEL_NAMES) == 9

    # Clouded half: optical channels zeroed, m_opt == 0, SAR & DEM stay active
    assert np.all(ten[0:4, :8, :] == 0.0)
    assert np.all(ten[6, :8, :] == 0.0)
    assert np.allclose(ten[4, :8, :], 0.5)
    assert np.allclose(ten[5, :8, :], 0.25)
    assert np.allclose(ten[7, :8, :], 0.5)
    assert np.allclose(ten[8, :8, :], 0.5)

    # Clear half: fixed physical scaling independent of per-chip percentiles
    assert np.allclose(ten[0, 8:, :], 0.5)
    assert np.allclose(ten[1, 8:, :], 1.0)
    assert np.allclose(ten[2, 8:, :], 0.25)
    assert np.allclose(ten[3, 8:, :], 0.125)
    assert np.all(ten[6, 8:, :] == 1.0)


def test_validate_chip_qa_catches_defects() -> None:
    sz = 16

    def _base_inputs() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        opt = {k: np.full((sz, sz), 120.0, dtype=np.float32) for k in ("G", "R", "NIR", "SWIR")}
        hh = np.full((sz, sz), -12.0, dtype=np.float32)
        hv = np.full((sz, sz), -18.0, dtype=np.float32)
        elev = np.full((sz, sz), 300.0, dtype=np.float32)
        slope = np.full((sz, sz), 4.0, dtype=np.float32)
        valid = np.ones((sz, sz), dtype=bool)
        return opt, hh, hv, elev, slope, valid

    opt, hh, hv, elev, slope, valid = _base_inputs()
    ok, reasons, stats = validate_chip_qa(opt, hh, hv, elev, slope, valid, "EPSG:32643", 24.0, sz)
    assert ok and reasons == []
    assert stats["valid_fraction"] == 1.0

    # Shape defect
    opt_bad, hh, hv, elev, slope, valid = _base_inputs()
    opt_bad["G"] = np.full((sz - 1, sz), 120.0, dtype=np.float32)
    ok, reasons, _ = validate_chip_qa(opt_bad, hh, hv, elev, slope, valid, "EPSG:32643", 24.0, sz)
    assert not ok and "shape_mismatch" in reasons

    # Low valid fraction defect
    opt, hh, hv, elev, slope, valid = _base_inputs()
    valid[:2, :] = False  # 14/16 = 0.875 < 0.95
    ok, reasons, _ = validate_chip_qa(opt, hh, hv, elev, slope, valid, "EPSG:32643", 24.0, sz, min_valid_frac=0.95)
    assert not ok and "low_valid_fraction" in reasons

    # NaN optical defect
    opt, hh, hv, elev, slope, valid = _base_inputs()
    opt["NIR"][3, 3] = np.nan
    ok, reasons, _ = validate_chip_qa(opt, hh, hv, elev, slope, valid, "EPSG:32643", 24.0, sz)
    assert not ok and "optical_nonfinite_or_nonpositive" in reasons

    # Out-of-range SAR dB defect
    opt, hh, hv, elev, slope, valid = _base_inputs()
    hh[4, 4] = 40.0
    ok, reasons, _ = validate_chip_qa(opt, hh, hv, elev, slope, valid, "EPSG:32643", 24.0, sz)
    assert not ok and "sar_nonfinite_or_out_of_range" in reasons

    # CartoDEM coastal/void -498 m and nodata -32768 m defects
    for void_val in (-498.0, -32768.0):
        opt, hh, hv, elev, slope, valid = _base_inputs()
        elev[5, 5] = void_val
        ok, reasons, _ = validate_chip_qa(opt, hh, hv, elev, slope, valid, "EPSG:32643", 24.0, sz)
        assert not ok and "elev_nonfinite_or_out_of_range" in reasons


def test_load_cartodem_masks_coastal_void_and_computes_slope(tmp_path: Path) -> None:
    dem_root = tmp_path / "cartodem"
    transform = from_origin(700000.0, 1500000.0, 24.0, 24.0)
    h, w = 24, 24
    yy, xx = np.mgrid[0:h, 0:w]
    dem_arr = (100.0 + 2.0 * xx + 1.0 * yy).astype(np.float32)
    # Inject CartoDEM coastal -498 m void and -32768 m nodata
    dem_arr[:4, :] = -498.0
    dem_arr[:, :3] = -32768.0
    _write_geotiff(dem_root / "P5_TEST_DEM_30m.tif", dem_arr, transform, crs="EPSG:32643", nodata=-32768.0)

    elev_m, slope_deg, dem_valid = load_cartodem_to_grid(
        dem_root,
        dst_crs="EPSG:32643",
        dst_transform=transform,
        dst_shape=(h, w),
        pixel_size_m=24.0,
    )
    assert not np.any(dem_valid[:4, :])
    assert not np.any(dem_valid[:, :3])
    assert np.all(np.isnan(elev_m[~dem_valid]))
    assert np.all(np.isnan(slope_deg[~dem_valid]))

    # Valid interior pixels have finite elevation & slope, and edge NaNs do not bleed into interior
    interior = dem_valid[5:, 4:]
    assert np.all(interior)
    assert np.all(np.isfinite(elev_m[dem_valid]))
    assert np.all(np.isfinite(slope_deg[dem_valid]))
    assert np.all((slope_deg[dem_valid] >= 0.0) & (slope_deg[dem_valid] < 20.0))


def _make_synthetic_loco_chips() -> list[dict]:
    city_centers = {
        "anantapur": (77.60, 14.68),
        "bengaluru": (77.59, 12.97),
        "vizianagaram": (83.40, 18.11),
    }
    chips: list[dict] = []
    chip_size = 224
    deg_step = 0.05
    for city, (lon0, lat0) in city_centers.items():
        for br in range(3):
            for bc in range(3):
                row0 = br * chip_size
                col0 = bc * chip_size
                w = lon0 + bc * deg_step
                s = lat0 + br * deg_step
                e = w + 0.04
                n = s + 0.04
                wgs_b = [w, s, e, n]
                chips.append(
                    {
                        "chip_id": f"{city}_r{row0:05d}_c{col0:05d}",
                        "city": city,
                        "row0": row0,
                        "col0": col0,
                        "chip_size": chip_size,
                        "wgs84_bounds": wgs_b,
                        "centroid_wgs84": [0.5 * (w + e), 0.5 * (s + n)],
                        "spatial_hash": compute_spatial_hash(city, (w, s, e, n)),
                        "spatial_block": [br, bc],
                        "has_water": ((br + bc) % 2 == 0),
                    }
                )
    return chips


def test_loco_splits_and_leakage_guards() -> None:
    chips = _make_synthetic_loco_chips()
    folds = build_loco_splits(chips, val_ratio=0.15, seed=42)
    res = verify_loco_splits(chips, folds)
    assert res["leakage_verified"] is True
    assert res["num_folds"] == 3
    assert res["min_intercity_km_observed"] > 100.0

    # Check strictly nested deterministic label subsets
    for fold in folds.values():
        s10 = set(fold["label_subsets"]["10%"])
        s50 = set(fold["label_subsets"]["50%"])
        s100 = set(fold["label_subsets"]["100%"])
        assert s10 <= s50 <= s100 == set(fold["train_ids"])

    # 1. Duplicate chip_id
    dup_chips = [dict(c) for c in chips]
    dup_chips[1]["chip_id"] = dup_chips[0]["chip_id"]
    with pytest.raises(AssertionError, match="Duplicate chip_id"):
        verify_loco_splits(dup_chips, folds)

    # 2. Intra-city pixel overlap
    ov_chips = [dict(c) for c in chips]
    ov_chips[1]["row0"] = ov_chips[0]["row0"] + 100
    ov_chips[1]["col0"] = ov_chips[0]["col0"] + 100
    with pytest.raises(AssertionError, match="pixel overlap"):
        verify_loco_splits(ov_chips, folds)

    # 3. City crossover between train and test
    bad_folds = copy.deepcopy(folds)
    f0 = bad_folds["test_anantapur"]
    moved = f0["test_ids"].pop()
    f0["train_ids"].append(moved)
    f0["label_subsets"]["100%"] = list(f0["train_ids"])
    with pytest.raises(AssertionError, match="city crossover"):
        verify_loco_splits(chips, bad_folds)

    # 4. Duplicate spatial_hash across train and val
    hash_chips = [dict(c) for c in chips]
    f0_ok = folds["test_anantapur"]
    tr_id = f0_ok["train_ids"][0]
    va_id = f0_ok["val_ids"][0]
    for c in hash_chips:
        if c["chip_id"] == va_id:
            c["spatial_hash"] = next(x["spatial_hash"] for x in hash_chips if x["chip_id"] == tr_id)
    with pytest.raises(AssertionError, match="spatial_hash"):
        verify_loco_splits(hash_chips, folds)

    # 5. Train/val spatial_block overlap
    blk_chips = [dict(c) for c in chips]
    tr_blk = next(x["spatial_block"] for x in blk_chips if x["chip_id"] == tr_id)
    for c in blk_chips:
        if c["chip_id"] == va_id:
            c["spatial_block"] = list(tr_blk)
    with pytest.raises(AssertionError, match="spatial_block"):
        verify_loco_splits(blk_chips, folds)

    # 6. WGS84 bbox intersection across cities
    bbox_chips = [dict(c) for c in chips]
    te_id = f0_ok["test_ids"][0]
    tr_box = next(x["wgs84_bounds"] for x in bbox_chips if x["chip_id"] == tr_id)
    for c in bbox_chips:
        if c["chip_id"] == te_id:
            c["wgs84_bounds"] = list(tr_box)
    with pytest.raises(AssertionError, match="WGS84 bbox"):
        verify_loco_splits(bbox_chips, folds)

    # 7. Broken label_subset nesting
    nest_folds = copy.deepcopy(folds)
    nf0 = nest_folds["test_anantapur"]
    nf0["label_subsets"]["10%"] = [nf0["train_ids"][0], nf0["train_ids"][1]]
    nf0["label_subsets"]["50%"] = [nf0["train_ids"][0]]
    with pytest.raises(AssertionError, match="nesting"):
        verify_loco_splits(chips, nest_folds)


def test_end_to_end_synthetic_multisensor_tiling_and_worldcover(tmp_path: Path) -> None:
    city = "anantapur"
    chip_size = 32
    h, w = 64, 64
    transform = from_origin(760000.0, 1630000.0, 24.0, 24.0)
    crs = "EPSG:32643"

    liss3_root = tmp_path / "liss3"
    eos04_root = tmp_path / "eos04"
    cartodem_root = tmp_path / "cartodem"
    wc_root = tmp_path / "worldcover"
    out_dir = tmp_path / "chips_out"

    # Optical bands: make top-left quadrant water-like (high G, low NIR/SWIR)
    g = np.full((h, w), 110.0, dtype=np.float32)
    r = np.full((h, w), 120.0, dtype=np.float32)
    nir = np.full((h, w), 240.0, dtype=np.float32)
    swir = np.full((h, w), 220.0, dtype=np.float32)
    g[:16, :16] = 180.0
    r[:16, :16] = 90.0
    nir[:16, :16] = 40.0
    swir[:16, :16] = 30.0
    for fname, arr in (("BAND2.tif", g), ("BAND3.tif", r), ("BAND4.tif", nir), ("BAND5.tif", swir)):
        _write_geotiff(liss3_root / fname, arr, transform, crs=crs)

    # EOS-04 HH/HV DN with K_dB = 68.23 -> DN=1000 gives 20*3 - 68.23 = -8.23 dB
    hh_dn = np.full((h, w), 1000.0, dtype=np.float32)
    hv_dn = np.full((h, w), 500.0, dtype=np.float32)
    _write_geotiff(eos04_root / "imagery_HH.tif", hh_dn, transform, crs=crs)
    _write_geotiff(eos04_root / "imagery_HV.tif", hv_dn, transform, crs=crs)
    (eos04_root / "product.xml").write_text(
        "<Product><BackscatterConversionEq>10*log10(DN^2) - 68.23</BackscatterConversionEq></Product>",
        encoding="utf-8",
    )

    # CartoDEM gentle slope
    yy, xx = np.mgrid[0:h, 0:w]
    dem_arr = (350.0 + 1.5 * xx + 0.5 * yy).astype(np.float32)
    _write_geotiff(cartodem_root / "SYNTH_DEM_30m.tif", dem_arr, transform, crs=crs, nodata=-32768.0)

    # WorldCover raw classes: 10 (tree->1), 40 (crop->3), 50 (built->4), 80 (water->5)
    wc_arr = np.full((h, w), 40, dtype=np.uint8)
    wc_arr[:16, :16] = 80
    wc_arr[16:32, :16] = 10
    wc_arr[:16, 16:32] = 50
    _write_geotiff(wc_root / "ESA_WorldCover_10m_test.tif", wc_arr, transform, crs=crs, nodata=0)

    # Verify standalone remap helper
    assert set(np.unique(remap_worldcover_to_macro(wc_arr)).tolist()) == {1, 3, 4, 5}

    records, summary = tile_city_scene(
        city=city,
        liss3_root=liss3_root,
        eos04_root=eos04_root,
        cartodem_root=cartodem_root,
        out_dir=out_dir,
        chip_size=chip_size,
        min_valid_frac=0.95,
        worldcover_root=wc_root,
    )
    assert summary["kept"] == 4
    assert summary["rejected"] == 0
    assert summary["has_worldcover"] is True
    assert len(records) == 4

    sample = load_chip_npz(out_dir / records[0]["npz_path"])
    assert sample["tensor"].shape == (9, chip_size, chip_size)
    assert sample["tensor"].dtype == np.float32
    assert np.all(np.isfinite(sample["tensor"]))
    assert sample["valid_mask"].shape == (chip_size, chip_size)
    assert sample["water_mask"].shape == (chip_size, chip_size)
    assert sample["lulc_mask"] is not None
    assert sample["lulc_mask"].shape == (chip_size, chip_size)
    assert set(np.unique(sample["lulc_mask"]).tolist()) == {1, 3, 4, 5}
    assert sample["wavelengths_um"] == list(LISS3_WAVELENGTHS_UM)
    assert sample["sar_wavelength_token"] == EOS04_DOFA_WAVELENGTH_TOKEN
    assert sample["channel_names"] == list(V21_CHANNEL_NAMES)
