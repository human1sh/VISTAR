#!/usr/bin/env python3
"""Three-city FREE ISRO water-infrastructure & drought-vulnerability audit for VISTAR.

Compares three Indian regions spanning the tank-infrastructure / aridity gradient
using 100% REAL sovereign ISRO data (Dec 2026 ResourceSat-2A LISS-3 L2 + CartoDEM 30 m):
  1. Bengaluru, KA     — High urban cascading lake infrastructure (2026-12-13)
  2. Vizianagaram, AP  — Mid-tier rural irrigation-tank network (2026-12-09, Path 104)
  3. Anantapur, AP     — Drought-prone rain-shadow district (2026-12-13, Rayalaseema)

Filters out coastal ocean bodies (> 5,000 ha connected component) so Vizianagaram
is compared apples-to-apples with inland Bengaluru and Anantapur.

Outputs:
  - outputs/reports/multicity_drought_audit.json
  - outputs/figures/22_multicity_drought_comparison.png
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
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
from scipy.ndimage import label as nd_label

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.sar_opt_align import (  # noqa: E402
    compute_spectral_indices,
    find_band_file,
    load_liss3_chip,
    reproject_to_grid,
)
from src.eval.eac_volume import CARTODEM_VERTICAL_RMSE_M, compute_relative_eac  # noqa: E402
from src.eval.hydro_siting import score_checkdam_sites  # noqa: E402

CITIES: list[dict[str, Any]] = [
    {
        "key": "bengaluru",
        "label": "Bengaluru, KA",
        "tier": "High Infra (Urban Lake Chain)",
        "date": "2026-12-13",
        "lon": 77.5946,
        "lat": 12.9716,
        "liss3_dir": ROOT / "data" / "raw" / "liss3" / "bengaluru",
        "dem_dir": ROOT / "data" / "raw" / "cartodem" / "bengaluru",
    },
    {
        "key": "vizianagaram",
        "label": "Vizianagaram, AP",
        "tier": "Mid Infra (Rural Tanks)",
        "date": "2026-12-09",
        "lon": 83.3956,
        "lat": 18.1067,
        "liss3_dir": ROOT / "data" / "raw" / "liss3" / "vizianagaram_p104",
        "dem_dir": ROOT / "data" / "raw" / "cartodem" / "vizianagaram",
    },
    {
        "key": "anantapur",
        "label": "Anantapur, AP",
        "tier": "Struggling (Drought-Prone)",
        "date": "2026-12-13",
        "lon": 77.6006,
        "lat": 14.6819,
        "liss3_dir": ROOT / "data" / "raw" / "liss3" / "anantapur",
        "dem_dir": ROOT / "data" / "raw" / "cartodem" / "anantapur",
    },
]


def _centered_window(band_path: Path, lon: float, lat: float, size_px: int = 1280) -> Window:
    with rasterio.open(band_path) as ds:
        xs, ys = warp_transform("EPSG:4326", ds.crs, [lon], [lat])
        col_f, row_f = ~ds.transform * (xs[0], ys[0])
        c0 = int(np.clip(round(col_f) - size_px // 2, 0, max(0, ds.width - size_px)))
        r0 = int(np.clip(round(row_f) - size_px // 2, 0, max(0, ds.height - size_px)))
        w = min(size_px, ds.width - c0)
        h = min(size_px, ds.height - r0)
        return Window(c0, r0, w, h)


def _analyze_city(spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    b2_path = find_band_file(spec["liss3_dir"], "BAND2.tif")
    dem_path = sorted(spec["dem_dir"].rglob("*_DEM_30m.tif"))[0]

    # ~30.7 km x 30.7 km apples-to-apples window centered on each city (1280 x 1280 @ 24 m).
    win = _centered_window(b2_path, spec["lon"], spec["lat"], size_px=1280)
    bands, valid, meta = load_liss3_chip(spec["liss3_dir"], window=win)
    px_m = float(abs(meta["res"][0]))
    px_ha = (px_m**2) / 10000.0
    idx = compute_spectral_indices(bands["G"], bands["R"], bands["NIR"], bands["SWIR"], valid)

    raw_water = valid & (idx["mndwi"] > 0.0) & (idx["ndvi"] < 0.25)
    # Remove giant ocean/coastal components (> 5,000 ha) for inland parity.
    labeled, n_cc = nd_label(raw_water)
    max_inland_px = int(round(5000.0 / px_ha))
    if n_cc > 0:
        counts = np.bincount(labeled.ravel())
        inland_keep = np.zeros(n_cc + 1, dtype=bool)
        inland_keep[1:] = counts[1:] <= max_inland_px
        water = inland_keep[labeled]
        inland_sizes_px = counts[1:][counts[1:] <= max_inland_px]
    else:
        water = raw_water
        inland_sizes_px = np.zeros(0, dtype=np.int64)

    valid_km2 = max(float(valid.sum()) * (px_m**2) / 1e6, 1e-6)
    water_ha = float(water.sum()) * px_ha
    water_pct = 100.0 * float(water.sum()) / max(1, int(valid.sum()))
    n_ge_0p5 = int(np.sum(inland_sizes_px >= max(1, int(round(0.5 / px_ha)))))
    n_ge_5 = int(np.sum(inland_sizes_px >= max(1, int(round(5.0 / px_ha)))))
    mean_ndvi = float(np.nanmean(idx["ndvi"][valid])) if np.any(valid) else 0.0
    low_veg_frac = float(np.mean(idx["ndvi"][valid] < 0.20)) if np.any(valid) else 0.0

    # Reproject REAL CartoDEM 30 m onto the exact LISS-3 UTM metric grid.
    with rasterio.open(b2_path) as ref_ds:
        dst_crs = ref_ds.crs
    dem_full = reproject_to_grid(dem_path, dst_crs, meta["transform"], water.shape)
    # Replace occasional DEM nodata voids (<= -100 m) with median.
    dem_ok = np.isfinite(dem_full) & (dem_full > -100.0)
    dem_fill = float(np.median(dem_full[dem_ok])) if np.any(dem_ok) else 0.0
    dem_clean = np.where(dem_ok, dem_full, dem_fill).astype(np.float32)

    # Subsample 4x (~96 m) for fast full-window D8 siting on real CartoDEM.
    step = 4
    dem_s = dem_clean[::step, ::step]
    wat_s = water[::step, ::step]
    cands, _score, facc_s, _slope = score_checkdam_sites(
        dem_s, pixel_size_m=px_m * step, water_mask=wat_s, min_flow_cells=12, max_slope_deg=12.0, top_k=15, nms_radius_px=8
    )

    # Compute relative EAC curve on the largest inland water body inside the window.
    eac_summary: dict[str, Any] | None = None
    if inland_sizes_px.size > 0:
        w_lab, _ = nd_label(water)
        w_cnt = np.bincount(w_lab.ravel())[1:]
        largest_id = int(np.argmax(w_cnt)) + 1
        basin_mask = (w_lab == largest_id) & dem_ok
        if int(basin_mask.sum()) >= 15:
            eac = compute_relative_eac(
                dem_clean, basin_mask, basin_id=f"{spec['key']}_largest_lake", pixel_size_m=px_m, n_levels=10
            )
            eac_summary = {
                "max_area_ha": eac.max_area_ha,
                "max_relative_volume_m3": eac.max_relative_volume_m3,
                "base_elevation_m": eac.base_elevation_m,
                "crest_elevation_m": eac.crest_elevation_m,
                "is_screening_proxy_only": True,
                "vertical_rmse_m": CARTODEM_VERTICAL_RMSE_M,
            }

    metrics = {
        "city": spec["label"],
        "key": spec["key"],
        "expected_tier": spec["tier"],
        "liss3_date": spec["date"],
        "crs": str(dst_crs),
        "window_km2": round(valid_km2, 1),
        "inland_water_ha": round(water_ha, 1),
        "inland_water_pct": round(water_pct, 3),
        "bodies_ge_0p5ha": n_ge_0p5,
        "bodies_ge_5ha": n_ge_5,
        "bodies_per_1000km2": round(1000.0 * n_ge_0p5 / valid_km2, 1),
        "water_ha_per_1000km2": round(1000.0 * water_ha / valid_km2, 1),
        "mean_ndvi": round(mean_ndvi, 3),
        "bare_or_dry_frac_ndvi_lt_0p2": round(low_veg_frac, 3),
        "cartodem_elev_median_m": round(dem_fill, 1),
        "cartodem_relief_p95_p05_m": round(
            float(np.percentile(dem_full[dem_ok], 95) - np.percentile(dem_full[dem_ok], 5)) if np.any(dem_ok) else 0.0,
            1,
        ),
        "top_checkdam_catchment_ha": cands[0].catchment_ha if cands else 0.0,
        "n_siting_candidates": len(cands),
        "largest_basin_eac_proxy": eac_summary,
    }
    vis = {
        "dem": dem_s,
        "facc": facc_s,
        "water": water[::step, ::step],
        "ndvi": idx["ndvi"][::step, ::step],
        "cand_cols": np.array([c.col for c in cands], dtype=np.int32),
        "cand_rows": np.array([c.row for c in cands], dtype=np.int32),
    }
    return metrics, vis


def _add_drought_index(rows: list[dict[str, Any]]) -> None:
    """Transparent min-max normalized drought-vulnerability screening index (0=resilient, 100=most stressed)."""
    w_dens = np.array([r["water_ha_per_1000km2"] for r in rows], dtype=np.float64)
    p_dens = np.array([r["bodies_per_1000km2"] for r in rows], dtype=np.float64)
    ndvis = np.array([r["mean_ndvi"] for r in rows], dtype=np.float64)

    def _inv_norm(arr: np.ndarray) -> np.ndarray:
        lo, hi = float(arr.min()), float(arr.max())
        if hi <= lo:
            return np.full_like(arr, 0.5)
        return (hi - arr) / (hi - lo)

    stress = 100.0 * (0.45 * _inv_norm(w_dens) + 0.30 * _inv_norm(p_dens) + 0.25 * _inv_norm(ndvis))
    for r, s in zip(rows, stress):
        r["drought_stress_index_0_100"] = round(float(s), 1)


def _plot_comparison(rows: list[dict[str, Any]], vis_list: list[dict[str, np.ndarray]], out_path: Path) -> None:
    fig = plt.figure(figsize=(15.0, 8.8), dpi=150)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.36, wspace=0.20)

    for i, (r, v) in enumerate(zip(rows, vis_list)):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(v["dem"], cmap="terrain", alpha=0.88)
        if v["water"].any():
            ax.contourf(v["water"].astype(np.float32), levels=[0.5, 1.5], colors=["#0077b6"], alpha=0.85)
        if v["cand_cols"].size > 0:
            ax.scatter(v["cand_cols"], v["cand_rows"], s=28, c="#ffbe0b", edgecolors="black", linewidths=0.5, zorder=4)
        ax.set_title(
            f"{r['city']} ({r['liss3_date']})\n{r['expected_tier']}",
            fontsize=10.5, fontweight="bold",
        )
        ax.set_xlabel(
            f"Water: {r['inland_water_ha']:.0f} ha ({r['inland_water_pct']:.2f}%) | "
            f"Ponds ≥0.5 ha: {r['bodies_ge_0p5ha']}\n"
            f"Mean NDVI: {r['mean_ndvi']:.2f} | Stress Idx: {r['drought_stress_index_0_100']:.1f}/100",
            fontsize=8.5,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    labels = [r["city"].split(",")[0] for r in rows]
    colors = ["#023e8a", "#0096c7", "#d62828"]

    ax_b1 = fig.add_subplot(gs[1, 0])
    ax_b1.bar(labels, [r["water_ha_per_1000km2"] for r in rows], color=colors, edgecolor="black", linewidth=0.6)
    ax_b1.set_title("Inland Water Area (ha / 1,000 km²)", fontweight="bold")
    ax_b1.grid(axis="y", alpha=0.25)

    ax_b2 = fig.add_subplot(gs[1, 1])
    ax_b2.bar(labels, [r["bodies_per_1000km2"] for r in rows], color=colors, edgecolor="black", linewidth=0.6)
    ax_b2.set_title("Water Bodies ≥0.5 ha (/ 1,000 km²)", fontweight="bold")
    ax_b2.grid(axis="y", alpha=0.25)

    ax_b3 = fig.add_subplot(gs[1, 2])
    ax_b3.bar(labels, [r["drought_stress_index_0_100"] for r in rows], color=colors, edgecolor="black", linewidth=0.6)
    ax_b3.set_ylim(0, 110)
    ax_b3.set_title("Drought-Stress Screening Index (0–100)", fontweight="bold")
    ax_b3.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "VISTAR v2.0 — 3-City Free ISRO Water-Infra & Drought Audit (LISS-3 L2 + CartoDEM 30 m)",
        fontsize=13, fontweight="bold",
    )
    fig.text(
        0.5, 0.01,
        "100% REAL free ISRO data (Dec 2026 LISS-3 L2 + CartoDEM 30 m). Yellow dots = top-15 real CartoDEM D8 check-dam siting candidates. Blue = inland open water (≤5,000 ha).",
        ha="center", fontsize=8.2, color="#444444", style="italic",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rows, vis_list = [], []
    for spec in CITIES:
        print(f"[Audit] {spec['label']} ...", flush=True)
        m, v = _analyze_city(spec)
        rows.append(m)
        vis_list.append(v)
        print(f"  water={m['inland_water_ha']} ha ({m['inland_water_pct']}%), bodies>=0.5ha={m['bodies_ge_0p5ha']}, ndvi={m['mean_ndvi']}", flush=True)

    _add_drought_index(rows)
    out_json = ROOT / "outputs" / "reports" / "multicity_drought_audit.json"
    out_fig = ROOT / "outputs" / "figures" / "22_multicity_drought_comparison.png"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema_version": "2.0",
        "data_mode": "REAL_SOVEREIGN_FREE_ISRO_LISS3_PLUS_CARTODEM",
        "sensors": ["ResourceSat-2A LISS-3 L2 (24 m, free)", "CartoDEM 30 m (free)"],
        "note": (
            "Apples-to-apples ~30.7 x 30.7 km city-centered windows (coastal components >5,000 ha excluded). "
            "Drought-stress screening index weights low water area/km2 (45%), low pond density/km2 (30%), and low mean NDVI (25%)."
        ),
        "cities": rows,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _plot_comparison(rows, vis_list, out_fig)
    print(f"Saved -> {out_json}")
    print(f"Saved -> {out_fig}")


if __name__ == "__main__":
    main()
