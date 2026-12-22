#!/usr/bin/env python3
"""Build a 4-state GIS Inventory Reconciliation Report from real VISTAR outputs.

Converts raw Cartosat-3 pond detections + OSM polygon audit into an actionable
municipal/asset-manager reconciliation table (verified / requires_investigation /
new_asset_candidate / geometry_update_candidate) plus test-set recall & status
breakdown by asset size bin.

Saves: outputs/reports/inventory_reconciliation.json
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _size_bin_ha(area_ha: float) -> str:
    if area_ha <= 0.0:
        return "unobserved_swath_edge"
    if area_ha < 0.5:
        return "<0.5_ha"
    if area_ha < 1.5:
        return "0.5-1.5_ha"
    if area_ha < 5.0:
        return "1.5-5.0_ha"
    return ">=5.0_ha"


def main() -> None:
    audit = json.loads((ROOT / "outputs" / "reports" / "water_asset_audit.json").read_text(encoding="utf-8"))
    polish = json.loads((ROOT / "outputs" / "reports" / "polish_stats.json").read_text(encoding="utf-8"))
    assets: list[dict[str, Any]] = audit["assets"]

    recon_counts: Counter[str] = Counter()
    by_size: dict[str, Counter[str]] = {}
    records: list[dict[str, Any]] = []

    for a in assets:
        area = float(a.get("registered_area_ha", 0.0))
        valid_px = int(a.get("valid_px", 0))
        fill = float(a.get("fill_fraction", 0.0))
        status = str(a.get("status", "UNKNOWN"))
        sb = _size_bin_ha(area)
        by_size.setdefault(sb, Counter())

        if valid_px == 0 or area <= 0.0:
            action = "unobserved_no_coverage"
        elif status == "ACTIVE_FILLED" and fill >= 0.40:
            action = "verified_active_asset"
        elif fill >= 0.15:
            action = "geometry_or_seasonal_update_candidate"
        else:
            action = "existing_missing_or_dry_requires_investigation"

        recon_counts[action] += 1
        by_size[sb][action] += 1
        records.append(
            {
                "osm_id": a.get("osm_id"),
                "tile_id": a.get("tile_id"),
                "split": a.get("split"),
                "size_bin_ha": sb,
                "registered_area_ha": round(area, 3),
                "active_water_ha": round(float(a.get("active_water_ha", 0.0)), 3),
                "fill_fraction": round(fill, 4),
                "status": status,
                "reconciliation_state": action,
            }
        )

    # Integrate test-set unmatched detections verified spectrally as real unmapped water
    det_def = polish["detection_by_conf"]["default_0p25"]
    det_cal = polish["detection_by_conf"]["valcal_0p075"]

    summary = {
        "scene_date": audit["scene_date"],
        "source_audit_assets": len(assets),
        "test_set_gt_ponds": polish["n_test_gt_ponds"],
        "test_set_tiles": polish["n_test_tiles"],
        "inventory_reconciliation_table": {
            "osm_registered_verified_active_ge40pct": recon_counts["verified_active_asset"],
            "osm_registered_partial_update_15_to_40pct": recon_counts["geometry_or_seasonal_update_candidate"],
            "osm_registered_dry_or_missing_requires_investigation": recon_counts["existing_missing_or_dry_requires_investigation"],
            "osm_registered_unobserved_swath_edge": recon_counts["unobserved_no_coverage"],
            "new_asset_candidates_unmapped_in_osm_conf0p25": det_def["fp_spectral_water_ge25pct"],
            "new_asset_candidates_unmapped_in_osm_conf0p075": det_cal["fp_spectral_water_ge25pct"],
        },
        "reconciliation_by_size_bin_ha": {
            k: dict(v) for k, v in sorted(by_size.items())
        },
        "test_detection_summary": {
            "conf_0p25": {
                "tp": det_def["tp"],
                "fp_total": det_def["fp"],
                "fp_verified_unmapped_water_ge25pct": det_def["fp_spectral_water_ge25pct"],
                "adj_precision": det_def["adj_precision_counting_unmapped_ge25pct"],
                "recall": det_def["recall"],
                "recall_ci95": det_def["recall_ci95"],
            },
            "conf_0p075_valcal": {
                "tp": det_cal["tp"],
                "fp_total": det_cal["fp"],
                "fp_verified_unmapped_water_ge25pct": det_cal["fp_spectral_water_ge25pct"],
                "adj_precision": det_cal["adj_precision_counting_unmapped_ge25pct"],
                "recall": det_cal["recall"],
                "recall_ci95": det_cal["recall_ci95"],
            },
        },
        "note": "Reconciles existing OSM polygons (n=281) against Cartosat-3 NDWI/NDVI observations and flags unmatched YOLOv8n detections containing >=25% open water as new unmapped asset candidates.",
    }
    out_path = ROOT / "outputs" / "reports" / "inventory_reconciliation.json"
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
