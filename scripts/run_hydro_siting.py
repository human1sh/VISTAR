#!/usr/bin/env python3
"""Run D8 check-dam siting and relative EAC storage curves for VISTAR.

Uses real CartoDEM 30 m GeoTIFFs if placed under ``data/raw/cartodem/``.
If not present yet, builds a clearly labeled terrain relief proxy anchored to
the real Vizianagaram LISS-3 water mask so the full pipeline and visual artifacts
are reproducible end-to-end without blocking on downloads.

Outputs:
  - outputs/reports/siting_sites.geojson
  - outputs/reports/eac_storage_report.json
  - outputs/figures/18_d8_checkdam_siting.png
  - outputs/figures/19_eac_storage_curves.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt, gaussian_filter, label as nd_label

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.sar_opt_align import compute_spectral_indices, find_band_file, load_liss3_chip, reproject_to_grid  # noqa: E402
from src.eval.eac_volume import CARTODEM_VERTICAL_RMSE_M, compute_relative_eac  # noqa: E402
from src.eval.hydro_siting import candidates_to_geojson, score_checkdam_sites  # noqa: E402


def _make_terrain_proxy_from_water(water_mask: np.ndarray, seed: int = 42) -> np.ndarray:
    """Create a smooth catchment relief proxy where observed ponds sit in local depressions."""
    rng = np.random.default_rng(seed)
    h, w = water_mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Regional slope from NW hills toward SE plains (matches Vizianagaram drainage).
    base = 115.0 - 0.14 * xx - 0.10 * yy
    ridge = 14.0 * np.sin(xx / 42.0) * np.cos(yy / 48.0) + 8.0 * gaussian_filter(rng.normal(0.0, 1.0, (h, w)), sigma=6.0)
    dist_water = distance_transform_edt(~water_mask).astype(np.float32)
    basin_carve = -9.0 * np.exp(-(dist_water**2) / (2.0 * 9.0**2))
    dem = base + ridge + basin_carve
    return gaussian_filter(dem, sigma=1.5).astype(np.float32)


def _load_dem_and_water() -> tuple[np.ndarray, np.ndarray, float, Any, str, str]:
    # Anchor extent & water basins to a water-rich real Vizianagaram LISS-3 window.
    scene = ROOT / "data" / "raw" / "liss3" / "vizianagaram_p104"
    win = Window(4550, 2200, 384, 384)
    bands, valid, meta = load_liss3_chip(scene, window=win)
    idx = compute_spectral_indices(bands["G"], bands["R"], bands["NIR"], bands["SWIR"], valid)
    water = valid & (idx["mndwi"] > 0.0) & (idx["ndvi"] < 0.25)

    dem_hits = (
        sorted((ROOT / "data" / "raw" / "cartodem" / "vizianagaram").rglob("*_DEM_30m.tif"))
        if (ROOT / "data" / "raw" / "cartodem" / "vizianagaram").exists()
        else []
    )
    if not dem_hits and (ROOT / "data" / "raw" / "cartodem").exists():
        dem_hits = sorted((ROOT / "data" / "raw" / "cartodem").rglob("*_DEM_30m.tif"))

    if dem_hits:
        with rasterio.open(find_band_file(scene, "BAND2.tif")) as ref_ds:
            dst_crs = ref_ds.crs
        dem = reproject_to_grid(dem_hits[0], dst_crs, meta["transform"], water.shape)
        ok = np.isfinite(dem) & (dem > -100.0)
        if np.any(ok):
            fill = float(np.median(dem[ok]))
            dem_clean = np.where(ok, dem, fill).astype(np.float32)
            return dem_clean, water, float(abs(meta["res"][0])), meta["transform"], str(dst_crs), "REAL_CARTODEM_30M_PLUS_LISS3"

    dem_proxy = _make_terrain_proxy_from_water(water)
    return dem_proxy, water, float(abs(meta["res"][0])), meta["transform"], str(meta["crs"]), "REAL_LISS3_WATER_WITH_DEM_RELIEF_PROXY"


def _plot_siting_map(
    dem: np.ndarray,
    facc: np.ndarray,
    water: np.ndarray,
    candidates: list[Any],
    data_mode: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=150)

    ax0 = axes[0]
    im0 = ax0.imshow(dem, cmap="terrain")
    ax0.contour(water.astype(np.float32), levels=[0.5], colors=["#00b4d8"], linewidths=0.8)
    plt.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04, label="Elevation (m)")
    ax0.set_title("Elevation & Observed LISS-3 Water Mask", fontweight="bold")
    ax0.set_xlabel("Column (px)")
    ax0.set_ylabel("Row (px)")

    ax1 = axes[1]
    im1 = ax1.imshow(np.log1p(facc), cmap="PuBu")
    if water.any():
        ax1.contour(water.astype(np.float32), levels=[0.5], colors=["#0077b6"], linewidths=0.7, alpha=0.8)
    xs = [c.col for c in candidates]
    ys = [c.row for c in candidates]
    sc = ax1.scatter(xs, ys, c=[c.score for c in candidates], cmap="autumn_r", s=70, edgecolors="black", linewidths=0.7, zorder=4)
    for c in candidates[:8]:
        ax1.text(c.col + 4, c.row - 4, f"#{c.rank}", fontsize=7.5, fontweight="bold", color="#111111",
                 bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.8, edgecolor="none"))
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="log(1 + D8 Flow Accum. cells)")
    ax1.set_title(f"Top-{len(candidates)} Check-Dam / Pond Siting Candidates", fontweight="bold")
    ax1.set_xlabel("Column (px)")
    ax1.set_ylabel("Row (px)")

    fig.suptitle(f"VISTAR D8 Hydrological Siting — Vizianagaram AOI [{data_mode}]", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.text(
        0.5, 0.005,
        "Note: Replace DEM relief proxy with CartoDEM 30 m (data/raw/cartodem/) via scripts/fetch_isro_v2_data.py for production siting.",
        ha="center", fontsize=8, color="#555555", style="italic",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_eac_curves(results: list[Any], data_mode: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=150)
    colors = ["#023e8a", "#0077b6", "#0096c7", "#48cae4"]

    for i, res in enumerate(results):
        hs = [p.height_above_min_m for p in res.curve]
        areas = [p.area_ha for p in res.curve]
        vols = [p.volume_m3 / 1000.0 for p in res.curve]
        v_lo = [p.volume_low_m3 / 1000.0 for p in res.curve]
        v_hi = [p.volume_high_m3 / 1000.0 for p in res.curve]
        c = colors[i % len(colors)]

        axes[0].plot(hs, areas, marker="o", markersize=3.5, color=c, label=f"{res.basin_id} ({res.max_area_ha:.1f} ha)")
        axes[1].plot(hs, vols, marker="o", markersize=3.5, color=c, label=f"{res.basin_id} ({res.max_relative_volume_m3/1000:.1f}k m³)")
        axes[1].fill_between(hs, v_lo, v_hi, color=c, alpha=0.14)

    axes[0].set_title("Relative Elevation vs. Surface Area", fontweight="bold")
    axes[0].set_xlabel("Height Above Basin Floor (m)")
    axes[0].set_ylabel("Inundation Area (ha)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Relative Storage Capacity Proxy (±RMSE band)", fontweight="bold")
    axes[1].set_xlabel("Height Above Basin Floor (m)")
    axes[1].set_ylabel("Cumulative Relative Volume (10³ m³)")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.suptitle(
        f"VISTAR Relative EAC Curves — Screening Proxy Only (CartoDEM ±{CARTODEM_VERTICAL_RMSE_M:.1f} m RMSE) [{data_mode}]",
        fontsize=11.5, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.text(
        0.5, 0.005,
        "Caveat: Relative storage index for tank prioritization only — NOT survey-grade bathymetry.",
        ha="center", fontsize=8, color="#8a1c1c", style="italic",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    dem, water, px_m, tr, crs, data_mode = _load_dem_and_water()
    candidates, _score_map, facc, _slope = score_checkdam_sites(
        dem,
        pixel_size_m=px_m,
        water_mask=water,
        min_flow_cells=25,
        max_slope_deg=12.0,
        top_k=20,
        nms_radius_px=12,
        transform=tr,
    )

    geojson = candidates_to_geojson(
        candidates,
        crs_name=crs,
        metadata={"data_mode": data_mode, "pixel_size_m": px_m, "n_candidates": len(candidates)},
    )
    reports_dir = ROOT / "outputs" / "reports"
    figs_dir = ROOT / "outputs" / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    siting_path = reports_dir / "siting_sites.geojson"
    siting_path.write_text(json.dumps(geojson, indent=2), encoding="utf-8")

    # Select up to 4 largest connected water basins for EAC curves.
    labeled, n_cc = nd_label(water)
    eac_results = []
    if n_cc > 0:
        sizes = np.bincount(labeled.ravel())[1:]
        top_ids = (np.argsort(-sizes)[:4] + 1).tolist()
        for rank, lid in enumerate(top_ids, start=1):
            mask = labeled == lid
            if int(mask.sum()) >= 10:
                eac_results.append(
                    compute_relative_eac(dem, mask, basin_id=f"basin_{rank:02d}", pixel_size_m=px_m)
                )
    if not eac_results:
        # Fallback: sample basin around top siting candidate.
        r0, c0 = candidates[0].row, candidates[0].col
        yy, xx = np.ogrid[: dem.shape[0], : dem.shape[1]]
        mask = (yy - r0) ** 2 + (xx - c0) ** 2 <= 18**2
        eac_results.append(compute_relative_eac(dem, mask, basin_id="candidate_01", pixel_size_m=px_m))

    eac_report = {
        "schema_version": "2.0",
        "data_mode": data_mode,
        "vertical_rmse_m": CARTODEM_VERTICAL_RMSE_M,
        "is_screening_proxy_only": True,
        "basins": [r.to_dict() for r in eac_results],
    }
    eac_path = reports_dir / "eac_storage_report.json"
    eac_path.write_text(json.dumps(eac_report, indent=2), encoding="utf-8")

    _plot_siting_map(dem, facc, water, candidates, data_mode, figs_dir / "18_d8_checkdam_siting.png")
    _plot_eac_curves(eac_results, data_mode, figs_dir / "19_eac_storage_curves.png")

    print(f"Saved {len(candidates)} siting candidates -> {siting_path}")
    print(f"Saved {len(eac_results)} relative EAC curves -> {eac_path}")


if __name__ == "__main__":
    main()
