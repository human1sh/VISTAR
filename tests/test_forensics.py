"""Offline synthetic CPU unit tests for src/forensics/ (zero raw .tif required)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from src.forensics.geometry import (
    compute_ce90,
    destripe_moment_fft,
    estimate_shadow_lengths_from_crop,
    estimate_slanted_edge_mtf,
    estimate_subpixel_shift,
    measure_striping,
    quadrant_boresight,
    read_window_fullres,
    relief_displacement_m,
    shadow_height_probe,
    write_pyramid_clean_cog,
)
from src.forensics.radiometry import (
    dn_to_radiance,
    dynamic_range_and_saturation,
    earth_sun_distance_au,
    estimate_ptc_noise,
    radiance_to_toa,
    rayleigh_dos,
    scale_ptc_variance,
)


def test_dn_radiance_toa_and_variance_scaling():
    dn = np.array([[0, 100, 1000, 2047]], dtype=np.uint16)
    rad, alpha = dn_to_radiance(dn, lmin=0.0, lmax=25.88, bit_depth=11, nodata=0.0)
    assert np.isnan(rad[0, 0])
    assert math.isclose(rad[0, 3], 25.88, rel_tol=1e-4)
    assert math.isclose(alpha, 25.88 / 2047.0, rel_tol=1e-6)

    d_au = earth_sun_distance_au(137)
    toa, beta = radiance_to_toa(rad, esun=1500.0, sun_elev_deg=57.79, earth_sun_dist_au=d_au)
    assert np.isnan(toa[0, 0])
    assert np.all(toa[0, 1:] > 0.0)

    # Affine variance propagation check against Monte Carlo.
    rng = np.random.default_rng(7)
    mu_dn = 400.0
    sr2_dn, g_dn = 12.0, 0.45
    samples_dn = mu_dn + rng.normal(0.0, math.sqrt(sr2_dn + g_dn * mu_dn), size=20000)
    total_scale = alpha * beta
    samples_toa = total_scale * samples_dn
    sr2_t, g_t = scale_ptc_variance(sr2_dn, g_dn, total_scale, offset=0.0)
    pred_var = sr2_t + g_t * float(np.mean(samples_toa))
    emp_var = float(np.var(samples_toa))
    assert math.isclose(pred_var, emp_var, rel_tol=0.08)


def test_rayleigh_dos_and_dynamic_range():
    rng = np.random.default_rng(1)
    dn = np.clip(rng.normal(200.0, 40.0, size=(64, 64)), 10.0, 2047.0)
    dn[:5, :5] = 2047.0
    dn[0, 0] = 0.0
    stats = dynamic_range_and_saturation(dn, bit_depth=11)
    assert stats["sat_frac"] > 0.0
    assert stats["zero_frac"] > 0.0
    corr, floor = rayleigh_dos(dn, percentile=1.0)
    assert floor > 50.0
    assert float(np.nanmin(corr)) == 0.0


def test_estimate_ptc_noise_recovers_read_and_shot():
    rng = np.random.default_rng(42)
    h, w = 256, 256
    # Horizontal brightness ramp covering 100..1500 DN.
    base = np.linspace(100.0, 1500.0, w)[None, :].repeat(h, axis=0)
    sr2_true, g_true = 25.0, 0.35
    noise_std = np.sqrt(sr2_true + g_true * base)
    noisy = base + rng.normal(0.0, noise_std)
    res = estimate_ptc_noise(noisy, patch_size=16)
    assert res["n_patches_used"] >= 5
    assert res["r2"] > 0.80
    assert math.isclose(res["gain_dn_per_e_proxy"], g_true, rel_tol=0.35)
    assert math.isclose(res["sigma_r2_dn2"], sr2_true, rel_tol=0.6)


def test_slanted_edge_mtf_and_ringing():
    yy, xx = np.mgrid[0:64, 0:64]
    # 8-degree slanted step edge.
    ang = math.radians(8.0)
    dist = (xx - 32.0) * math.cos(ang) + (yy - 32.0) * math.sin(ang)
    edge = (dist > 0).astype(np.float64) * 800.0 + 200.0
    blurred = ndimage.gaussian_filter(edge, sigma=1.1)
    m_blur = estimate_slanted_edge_mtf(blurred, oversample=4)
    assert 0.0 < m_blur["mtf_at_nyquist"] < 0.5
    assert 0.5 <= m_blur["sigma_psf_px"] <= 1.8
    assert m_blur["overshoot_pct"] < 2.0

    # Inject MTF-compensation ringing overshoot.
    ringed = blurred + 1.2 * (blurred - ndimage.gaussian_filter(blurred, sigma=1.5))
    m_ring = estimate_slanted_edge_mtf(ringed, oversample=4)
    assert m_ring["overshoot_pct"] > m_blur["overshoot_pct"] + 2.0


def test_destriping_reduces_stripes_and_preserves_mean():
    rng = np.random.default_rng(11)
    h, w = 128, 128
    base = 500.0 + 120.0 * np.sin(np.linspace(0, 3 * math.pi, h))[:, None] + rng.normal(0.0, 5.0, (h, w))
    # Inject strong vertical TDI striping.
    col_bias = rng.normal(0.0, 35.0, size=(1, w))
    striped = np.maximum(base + col_bias, 1.0)
    pre = measure_striping(striped)
    assert pre["striping_ratio"] > 2.0
    clean, stats = destripe_moment_fft(striped)
    assert stats["post_striping_ratio"] < stats["pre_striping_ratio"] * 0.5
    assert stats["mean_drift_pct"] < 0.05
    assert clean.shape == striped.shape


def test_subpixel_shift_and_noninteger_boresight():
    rng = np.random.default_rng(9)
    h_hr, w_hr = 256, 256
    scene = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (h_hr, w_hr)), sigma=3.0)
    scene = (scene - scene.min()) / (scene.max() - scene.min()) * 1000.0 + 100.0
    dy_true, dx_true = 1.4, -0.8
    moved = ndimage.shift(scene, (dy_true, dx_true), mode="nearest")
    dy_est, dx_est, peak = estimate_subpixel_shift(moved, scene)
    assert peak > 0.05
    assert math.isclose(dy_est, dy_true, abs_tol=0.15)
    assert math.isclose(dx_est, dx_true, abs_tol=0.15)

    # Non-integer 2.67:1 (256 / 96) boresight check.
    mx = np.stack([ndimage.zoom(scene, 96 / 256.0, order=1) * (0.8 + 0.1 * i) for i in range(4)], axis=0)
    b_res = quadrant_boresight(scene, mx)
    assert math.isclose(b_res["scale_ratio_y"], 256 / 96.0, rel_tol=1e-4)
    assert b_res["mean_pan_mx_shift_px"] < 0.6


def test_shadow_height_relief_and_ce90():
    h = shadow_height_probe(10.0, 45.0)
    assert math.isclose(h, 10.0, rel_tol=1e-6)
    dx = relief_displacement_m(100.0, -8.87)
    assert math.isclose(dx, 100.0 * math.tan(math.radians(8.87)), rel_tol=1e-6)

    # Synthetic vertical dark shadow bars of length 10 px pointing East (shadow_az = 90 deg -> sun_az = 270 deg).
    img = np.full((64, 64), 500.0, dtype=np.float32)
    img[10:15, 20:30] = 50.0
    img[35:40, 15:25] = 50.0
    s_res = estimate_shadow_lengths_from_crop(img, gsd_m=0.6, sun_elev_deg=57.79, sun_az_deg=270.0, shadow_percentile=10.0)
    assert s_res["n_runs"] >= 2
    assert math.isclose(s_res["p50_shadow_m"], 6.0, abs_tol=1.5)

    ce = compute_ce90(np.array([3.0, -3.0, 3.0, -3.0]), np.array([4.0, 4.0, -4.0, -4.0]))
    assert math.isclose(ce["rmse_radial_m"], 5.0, rel_tol=1e-6)
    assert math.isclose(ce["ce90_nssda_m"], 1.5175 * 5.0, rel_tol=1e-5)


def test_pyramid_clean_cog_and_fullres_reader(tmp_path: Path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    arr = np.arange(128 * 128, dtype=np.uint16).reshape(128, 128)
    out_p = tmp_path / "clean_cog.tif"
    write_pyramid_clean_cog(out_p, arr, from_origin(1000.0, 2000.0, 0.28, 0.28), "EPSG:32644")
    with rasterio.open(out_p) as src:
        assert src.overviews(1) == [2, 4, 8]
        ov = src.read(1, out_shape=(32, 32))
        assert float(np.mean(ov)) > 0.0  # pyramid overview is valid (non-zero)
    win, info = read_window_fullres(out_p, 16, 20, 32, 40)
    assert win.shape == (32, 40)
    assert np.array_equal(win, arr[16:48, 20:60])
