"""Post-Monsoon Water-Asset Utilization Audit on ISRO Cartosat-3 MX 4-band radiometry.

Evaluates every mapped `pond` across the Vizianagaram scene
(30-Oct-2020 post-monsoon pass) using Cartosat-3's Green, Red, and NIR bands:
  - Active open-water pixel mask: NDWI >= 0.26 AND NDVI <= 0.18 (calibrated against
    Cartosat-3's scene background median NDWI = 0.126 to exclude wet paddy vegetation)
  - Classifies each registered water asset into:
      * ACTIVE_FILLED     (fill_fraction >= 0.40)
      * PARTIAL_STRESSED  (0.15 <= fill_fraction < 0.40)
      * DRY_OR_SILTED     (fill_fraction < 0.15)
  - Estimates total registered vs. active surface-water area (hectares) and generates
    a 2-panel geo-economic audit figure (`outputs/figures/water_asset_audit.png`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import rasterio
from pyproj import Transformer

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from src.config import resolve_path
from src.data.audit import parse_band_meta

STATUS_ORDER = ["ACTIVE_FILLED", "PARTIAL_STRESSED", "DRY_OR_SILTED"]
STATUS_COLORS = {
    "ACTIVE_FILLED": "#0077B6",
    "PARTIAL_STRESSED": "#F4A261",
    "DRY_OR_SILTED": "#E63946",
}


def build_polygon_roi_mask(
    shape: tuple[int, int],
    bbox: list[float],
    polygon: list[list[float]] | None,
) -> np.ndarray:
    """Rasterize exact OSM polygon inside tile (AUTO-GASP segmentation-aperture style), falling back to bbox."""
    h, w = shape
    x1 = max(0, min(w, int(round(bbox[0]))))
    y1 = max(0, min(h, int(round(bbox[1]))))
    x2 = max(0, min(w, int(round(bbox[2]))))
    y2 = max(0, min(h, int(round(bbox[3]))))

    mask = np.zeros((h, w), dtype=np.uint8)
    if polygon and len(polygon) >= 3:
        pts = np.round(np.asarray(polygon, dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
        # Clip polygon mask to tile bbox region to stay consistent with tile crop
        bbox_mask = np.zeros((h, w), dtype=np.uint8)
        bbox_mask[y1:y2, x1:x2] = 1
        poly_bool = (mask > 0) & (bbox_mask > 0)
        if np.any(poly_bool):
            return poly_bool
    mask[y1:y2, x1:x2] = 1
    return mask > 0


def classify_pond_fill(
    ndwi_roi: np.ndarray,
    ndvi_roi: np.ndarray,
    valid_roi: np.ndarray,
    ndwi_water_thr: float = 0.26,
    ndvi_water_max: float = 0.18,
    gsd_m: float = 1.1,
    active_fill_min: float = 0.40,
    partial_fill_min: float = 0.15,
) -> dict[str, Any]:
    """Compute open-water fill fraction and surface-water area (ha) for a single pond ROI."""
    valid_px = int(np.sum(valid_roi))
    if valid_px == 0:
        return {
            "valid_px": 0,
            "water_px": 0,
            "fill_fraction": 0.0,
            "registered_area_ha": 0.0,
            "active_water_ha": 0.0,
            "mean_ndwi": 0.0,
            "mean_ndvi": 0.0,
            "status": "DRY_OR_SILTED",
        }

    water_mask = valid_roi & (ndwi_roi >= ndwi_water_thr) & (ndvi_roi <= ndvi_water_max)
    water_px = int(np.sum(water_mask))
    fill_frac = float(water_px / valid_px)
    px_area_ha = (gsd_m**2) / 10000.0

    if fill_frac >= active_fill_min:
        status = "ACTIVE_FILLED"
    elif fill_frac >= partial_fill_min:
        status = "PARTIAL_STRESSED"
    else:
        status = "DRY_OR_SILTED"

    return {
        "valid_px": valid_px,
        "water_px": water_px,
        "fill_fraction": round(fill_frac, 4),
        "registered_area_ha": round(valid_px * px_area_ha, 3),
        "active_water_ha": round(water_px * px_area_ha, 3),
        "mean_ndwi": round(float(np.mean(ndwi_roi[valid_roi])), 4),
        "mean_ndvi": round(float(np.mean(ndvi_roi[valid_roi])), 4),
        "status": status,
    }


def plot_water_audit(report: dict[str, Any], out_path: Path) -> Path:
    """Render 2-panel geo-economic water-asset utilization figure."""
    records = report["assets"]
    fills = [r["fill_fraction"] * 100.0 for r in records]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=160)

    # Panel 1: Distribution of post-monsoon water fill percentage across all mapped ponds
    ax0 = axes[0]
    bins = np.linspace(0, 100, 21)
    ax0.hist(fills, bins=bins, color="#1D3557", edgecolor="white", alpha=0.88)
    ax0.axvline(15.0, color="#E63946", linestyle="--", linewidth=1.6, label="Dry / Silted (<15%)")
    ax0.axvline(40.0, color="#0077B6", linestyle="--", linewidth=1.6, label="Active / Filled (>=40%)")
    ax0.set_title("Post-Monsoon Open-Water Fill Distribution (Cartosat-3, 30-Oct-2020)", fontsize=10, fontweight="bold")
    ax0.set_xlabel("Active Open-Water Fill inside Registered Pond Box (%)")
    ax0.set_ylabel("Number of Mapped Water Assets")
    ax0.grid(axis="y", linestyle=":", alpha=0.5)
    ax0.legend(fontsize=8.5)

    # Panel 2: Breakdown by Small Pond (< 1 ha) vs Large Irrigation Tank (>= 1 ha)
    ax1 = axes[1]
    groups = ["small_pond", "large_tank"]
    x = np.arange(len(groups))
    bottoms = np.zeros(len(groups))
    for st in STATUS_ORDER:
        vals = [report["by_size_tier"][g]["status_counts"].get(st, 0) for g in groups]
        bars = ax1.bar(
            x,
            vals,
            bottom=bottoms,
            width=0.5,
            color=STATUS_COLORS[st],
            label=st.replace("_", " ").title(),
        )
        for bar, v in zip(bars, vals):
            if v >= 6:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_y() + bar.get_height() / 2.0,
                    str(v),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )
        bottoms += np.asarray(vals)

    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [
            f"Small Pond (< 1 ha)\n(n={report['by_size_tier']['small_pond']['count']}, "
            f"{report['by_size_tier']['small_pond']['active_water_ha']:.1f} ha active)",
            f"Large Tank (>= 1 ha)\n(n={report['by_size_tier']['large_tank']['count']}, "
            f"{report['by_size_tier']['large_tank']['active_water_ha']:.1f} ha active)",
        ],
        fontsize=9,
    )
    ax1.set_ylabel("Number of Ponds")
    ax1.set_title("Hydrological Pond Status by Basin Size Tier", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5, loc="upper left")

    s = report["summary"]
    fig.suptitle(
        f"VISTAR Geo-Economic Water-Asset Audit (Vizianagaram) — "
        f"{s['active_water_ha']:.1f} / {s['registered_area_ha']:.1f} ha Active "
        f"({s['overall_utilization_pct']:.1f}% utilization; {s['dry_or_silted_pct']:.1f}% dry/silted)",
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_cutout_grid(
    cfg: dict[str, Any],
    items: list[dict[str, Any]],
    tile_map: dict[str, dict[str, Any]],
    out_path: Path,
    title: str,
    box_color: str,
) -> Path:
    """Render a 2x5 optical Cartosat-3 cutout gallery with open-water NDWI tint & GPS."""
    fig, axes = plt.subplots(2, 5, figsize=(17.5, 7.6), dpi=160)
    for idx, (ax, item) in enumerate(zip(axes.flat, items), start=1):
        rec = tile_map[item["tile_id"]]
        rgb = cv2.cvtColor(cv2.imread(str(resolve_path(cfg, rec["image_path"]))), cv2.COLOR_BGR2RGB)
        spec = np.load(resolve_path(cfg, rec["spectral_path"]))
        ndwi = spec["ndwi"].astype(np.float32)
        ndvi = spec["ndvi"].astype(np.float32)
        valid = spec["valid_mask"].astype(bool)

        H, W = rgb.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in item["bbox"]]
        pad = max(24, int(0.18 * max(x2 - x1, y2 - y1)))
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(W, x2 + pad), min(H, y2 + pad)

        crop_rgb = rgb[cy1:cy2, cx1:cx2].copy()
        wcfg = cfg.get("water_audit", {})
        ndwi_thr = float(wcfg.get("ndwi_water_threshold", 0.26))
        ndvi_max = float(wcfg.get("ndvi_water_max", 0.18))
        water_crop = (
            valid[cy1:cy2, cx1:cx2]
            & (ndwi[cy1:cy2, cx1:cx2] >= ndwi_thr)
            & (ndvi[cy1:cy2, cx1:cx2] <= ndvi_max)
        )

        # Subtle cyan highlight on active open-water pixels inside the cutout
        overlay = crop_rgb.astype(np.float32)
        overlay[water_crop] = 0.65 * overlay[water_crop] + 0.35 * np.array([0.0, 210.0, 255.0], dtype=np.float32)
        ax.imshow(np.clip(overlay, 0, 255).astype(np.uint8))

        poly = item.get("polygon")
        if poly and len(poly) >= 3:
            pts = np.asarray(poly, dtype=np.float32) - np.array([[cx1, cy1]], dtype=np.float32)
            patch = patches.Polygon(
                pts,
                closed=True,
                linewidth=1.8,
                edgecolor=box_color,
                facecolor="none",
                linestyle="--",
            )
            ax.add_patch(patch)
        else:
            rect = patches.Rectangle(
                (x1 - cx1, y1 - cy1),
                x2 - x1,
                y2 - y1,
                linewidth=1.8,
                edgecolor=box_color,
                facecolor="none",
                linestyle="--",
            )
            ax.add_patch(rect)
        lat = item.get("lat", 0.0)
        lon = item.get("lon", 0.0)
        ax.set_title(
            f"#{idx} {item['class_name']} ({item['registered_area_ha']:.1f} ha)\n"
            f"Fill: {item['fill_fraction']*100:.1f}% | NDVI: {item['mean_ndvi']:.2f}\n"
            f"GPS: {lat:.4f}°N, {lon:.4f}°E",
            fontsize=8.0,
            fontweight="bold",
        )
        ax.axis("off")

    for ax in axes.flat[len(items):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_water_asset_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    """Audit all mapped pond assets using Cartosat-3 NDWI/NDVI."""
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])
    scene_dir = resolve_path(cfg, cfg["paths"]["raw_scene_dir"])
    scene_band1 = scene_dir / "BAND1.tif"

    wcfg = cfg.get("water_audit", {})
    ndwi_thr = float(wcfg.get("ndwi_water_threshold", 0.26))
    ndvi_max = float(wcfg.get("ndvi_water_max", 0.18))
    active_min = float(wcfg.get("active_fill_min", 0.40))
    partial_min = float(wcfg.get("partial_fill_min", 0.15))
    use_poly = bool(wcfg.get("use_polygon_mask", True))

    meta = parse_band_meta(scene_dir / "BAND_META.txt")
    pass_date = meta.get("DateOfPass", "30-Oct-2020")

    with open(processed_dir / "tiles_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    tile_map = {t["tile_id"]: t for t in manifest["tiles"]}

    tform = None
    to_wgs = None
    gsd_m = 1.1
    if scene_band1.exists():
        with rasterio.open(scene_band1) as src:
            tform = src.transform
            gsd_m = float(src.res[0])
            to_wgs = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)

    # Deduplicate by osm_id (keep the tile slice with the largest valid pixel area)
    best_by_osm: dict[int, dict[str, Any]] = {}
    bbox_by_osm: dict[int, dict[str, Any]] = {}
    large_min_ha = float(wcfg.get("large_tank_min_ha", 1.0))
    for rec in manifest["tiles"]:
        pond_boxes = [b for b in rec["boxes"] if b["class_name"] == "pond"]
        if not pond_boxes:
            continue
        spec = np.load(resolve_path(cfg, rec["spectral_path"]))
        ndwi = spec["ndwi"].astype(np.float32)
        ndvi = spec["ndvi"].astype(np.float32)
        valid = spec["valid_mask"].astype(bool)

        for b in pond_boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in b["bbox"]]
            poly = b.get("polygon")
            res_bbox = classify_pond_fill(
                ndwi[y1:y2, x1:x2],
                ndvi[y1:y2, x1:x2],
                valid[y1:y2, x1:x2],
                ndwi_water_thr=ndwi_thr,
                ndvi_water_max=ndvi_max,
                gsd_m=gsd_m,
                active_fill_min=active_min,
                partial_fill_min=partial_min,
            )
            if use_poly and poly and len(poly) >= 3:
                poly_mask = build_polygon_roi_mask(ndwi.shape, b["bbox"], poly)
                roi_valid = valid & poly_mask
                res = classify_pond_fill(
                    ndwi,
                    ndvi,
                    roi_valid,
                    ndwi_water_thr=ndwi_thr,
                    ndvi_water_max=ndvi_max,
                    gsd_m=gsd_m,
                    active_fill_min=active_min,
                    partial_fill_min=partial_min,
                )
                mask_mode = "polygon"
            else:
                res = res_bbox
                mask_mode = "bbox"

            lat, lon = 0.0, 0.0
            if tform is not None and to_wgs is not None:
                cx = rec["x0"] + 0.5 * (x1 + x2)
                cy = rec["y0"] + 0.5 * (y1 + y2)
                ux, uy = tform * (cx, cy)
                lon, lat = to_wgs.transform(ux, uy)

            entry = {
                "osm_id": int(b["osm_id"]),
                "tile_id": rec["tile_id"],
                "split": rec.get("split", "unknown"),
                "class_name": b["class_name"],
                "bbox": b["bbox"],
                "polygon": poly,
                "mask_mode": mask_mode,
                "lat": round(float(lat), 5),
                "lon": round(float(lon), 5),
                **res,
            }
            oid = entry["osm_id"]
            if oid not in best_by_osm or entry["valid_px"] > best_by_osm[oid]["valid_px"]:
                best_by_osm[oid] = entry
            if oid not in bbox_by_osm or res_bbox["valid_px"] > bbox_by_osm[oid]["valid_px"]:
                bbox_by_osm[oid] = res_bbox

    assets = sorted(best_by_osm.values(), key=lambda r: r["fill_fraction"])
    status_counts = {st: sum(1 for a in assets if a["status"] == st) for st in STATUS_ORDER}
    total_reg_ha = round(sum(a["registered_area_ha"] for a in assets), 2)
    total_act_ha = round(sum(a["active_water_ha"] for a in assets), 2)
    n_total = max(len(assets), 1)

    bbox_reg_ha = round(sum(a["registered_area_ha"] for a in bbox_by_osm.values()), 2)
    bbox_act_ha = round(sum(a["active_water_ha"] for a in bbox_by_osm.values()), 2)
    bbox_util_pct = round(100.0 * bbox_act_ha / max(bbox_reg_ha, 1e-6), 1)
    poly_count = sum(1 for a in assets if a["mask_mode"] == "polygon")

    by_size_tier: dict[str, Any] = {}
    for tier_name, sub in [
        ("small_pond", [a for a in assets if a["registered_area_ha"] < large_min_ha]),
        ("large_tank", [a for a in assets if a["registered_area_ha"] >= large_min_ha]),
    ]:
        by_size_tier[tier_name] = {
            "count": len(sub),
            "registered_area_ha": round(sum(a["registered_area_ha"] for a in sub), 2),
            "active_water_ha": round(sum(a["active_water_ha"] for a in sub), 2),
            "median_fill_pct": round(float(np.median([a["fill_fraction"] * 100.0 for a in sub])), 1) if sub else 0.0,
            "status_counts": {st: sum(1 for a in sub if a["status"] == st) for st in STATUS_ORDER},
        }

    top10_vulnerable = sorted(
        [x for x in assets if x["status"] == "DRY_OR_SILTED"],
        key=lambda x: x["registered_area_ha"],
        reverse=True,
    )[:10]

    top10_best = sorted(
        [x for x in assets if x["status"] == "ACTIVE_FILLED" and x["registered_area_ha"] >= 1.0],
        key=lambda x: (x["fill_fraction"], x["active_water_ha"]),
        reverse=True,
    )[:10]

    # NDWI threshold sensitivity check (ndwi_thr +/- 0.02) for physical robustness
    sens_thresholds = [round(ndwi_thr - 0.02, 2), round(ndwi_thr, 2), round(ndwi_thr + 0.02, 2)]
    sens_by_thr: dict[float, dict[int, dict[str, Any]]] = {t: {} for t in sens_thresholds}
    for rec in manifest["tiles"]:
        pond_boxes = [b for b in rec["boxes"] if b["class_name"] == "pond"]
        if not pond_boxes:
            continue
        spec = np.load(resolve_path(cfg, rec["spectral_path"]))
        ndwi = spec["ndwi"].astype(np.float32)
        ndvi = spec["ndvi"].astype(np.float32)
        valid = spec["valid_mask"].astype(bool)
        for b in pond_boxes:
            oid = int(b["osm_id"])
            poly = b.get("polygon")
            if use_poly and poly and len(poly) >= 3:
                roi_valid = valid & build_polygon_roi_mask(ndwi.shape, b["bbox"], poly)
                n_roi, v_roi = ndwi, ndvi
            else:
                x1, y1, x2, y2 = [int(round(v)) for v in b["bbox"]]
                n_roi, v_roi, roi_valid = ndwi[y1:y2, x1:x2], ndvi[y1:y2, x1:x2], valid[y1:y2, x1:x2]
            for thr in sens_thresholds:
                r = classify_pond_fill(
                    n_roi, v_roi, roi_valid,
                    ndwi_water_thr=thr, ndvi_water_max=ndvi_max,
                    gsd_m=gsd_m, active_fill_min=active_min, partial_fill_min=partial_min,
                )
                if oid not in sens_by_thr[thr] or r["valid_px"] > sens_by_thr[thr][oid]["valid_px"]:
                    sens_by_thr[thr][oid] = r

    sensitivity_analysis = []
    for thr in sens_thresholds:
        vals = list(sens_by_thr[thr].values())
        reg_ha = round(sum(v["registered_area_ha"] for v in vals), 2)
        act_ha = round(sum(v["active_water_ha"] for v in vals), 2)
        n_v = max(len(vals), 1)
        n_dry = sum(1 for v in vals if v["status"] == "DRY_OR_SILTED")
        n_act = sum(1 for v in vals if v["status"] == "ACTIVE_FILLED")
        sensitivity_analysis.append({
            "ndwi_threshold": thr,
            "active_water_ha": act_ha,
            "utilization_pct": round(100.0 * act_ha / max(reg_ha, 1e-6), 1),
            "active_filled_count": n_act,
            "dry_or_silted_count": n_dry,
            "dry_or_silted_pct": round(100.0 * n_dry / n_v, 1),
        })

    report = {
        "scene_date": f"{pass_date} (post-monsoon Cartosat-3 MX)",
        "calibration": {
            "ndwi_water_threshold": ndwi_thr,
            "ndvi_water_max": ndvi_max,
            "gsd_m": gsd_m,
            "mask_mode": "polygon_exact" if use_poly else "bbox",
            "polygon_masked_assets": poly_count,
            "note": "Calibrated against Cartosat-3 scene background median NDWI (0.126) to reject wet paddy vegetation.",
        },
        "sensitivity_analysis": sensitivity_analysis,
        "bbox_vs_polygon_comparison": {
            "bbox_registered_area_ha": bbox_reg_ha,
            "bbox_active_water_ha": bbox_act_ha,
            "bbox_utilization_pct": bbox_util_pct,
            "polygon_registered_area_ha": total_reg_ha,
            "polygon_active_water_ha": total_act_ha,
            "polygon_utilization_pct": round(100.0 * total_act_ha / max(total_reg_ha, 1e-6), 1),
        },
        "summary": {
            "num_unique_water_assets": len(assets),
            "registered_area_ha": total_reg_ha,
            "active_water_ha": total_act_ha,
            "overall_utilization_pct": round(100.0 * total_act_ha / max(total_reg_ha, 1e-6), 1),
            "status_counts": status_counts,
            "active_filled_pct": round(100.0 * status_counts["ACTIVE_FILLED"] / n_total, 1),
            "partial_stressed_pct": round(100.0 * status_counts["PARTIAL_STRESSED"] / n_total, 1),
            "dry_or_silted_pct": round(100.0 * status_counts["DRY_OR_SILTED"] / n_total, 1),
        },
        "by_size_tier": by_size_tier,
        "priority_rejuvenation_top10": [
            {
                "osm_id": a["osm_id"],
                "tile_id": a["tile_id"],
                "class_name": a["class_name"],
                "lat": a["lat"],
                "lon": a["lon"],
                "registered_area_ha": a["registered_area_ha"],
                "fill_fraction": a["fill_fraction"],
                "mean_ndvi": a["mean_ndvi"],
            }
            for a in top10_vulnerable
        ],
        "top10_best_active": [
            {
                "osm_id": a["osm_id"],
                "tile_id": a["tile_id"],
                "class_name": a["class_name"],
                "lat": a["lat"],
                "lon": a["lon"],
                "registered_area_ha": a["registered_area_ha"],
                "active_water_ha": a["active_water_ha"],
                "fill_fraction": a["fill_fraction"],
                "mean_ndvi": a["mean_ndvi"],
            }
            for a in top10_best
        ],
        "assets": assets,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "water_asset_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    plot_water_audit(report, figures_dir / "13_water_asset_audit.png")
    _plot_cutout_grid(
        cfg,
        top10_vulnerable,
        tile_map,
        figures_dir / "15_top10_vulnerable_ponds.png",
        title="Top 10 Vulnerable (Dry / Silted / Encroached) Ponds — Vizianagaram Cartosat-3 (Cyan = Active Water)",
        box_color="#E63946",
    )
    _plot_cutout_grid(
        cfg,
        top10_best,
        tile_map,
        figures_dir / "16_top10_best_ponds.png",
        title="Top 10 Healthiest Active Ponds (>= 1 ha) — Vizianagaram Cartosat-3 (Cyan = Active Water)",
        box_color="#2ECC71",
    )
    return report
