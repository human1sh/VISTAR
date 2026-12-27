#!/usr/bin/env python3
"""Build leak-free 3-city VISTAR v2.1 multi-sensor GeoFM chips and LOCO splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.geofm_dataset import (  # noqa: E402
    CITY_SCENE_DIRS,
    MACRO_LULC_NAMES,
    build_loco_splits,
    tile_city_scene,
    tile_liss4_eval_scene,
    verify_loco_splits,
)
from src.data.sar_opt_align import (  # noqa: E402
    EOS04_DOFA_WAVELENGTH_TOKEN,
    EOS04_FREQ_GHZ,
    LISS3_WAVELENGTHS_UM,
    LISS4_CHANNEL_NAMES,
    LISS4_WAVELENGTHS_UM,
    V21_CHANNEL_NAMES,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build VISTAR v2.1 multi-sensor GeoFM chip dataset")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Root raw sensor directory")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed/v21_geofm_chips"),
        help="Output directory for .npz chips and manifest.json",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("outputs/reports/vistar_v21_dataset_qa.json"),
        help="Tracked lightweight QA summary report JSON",
    )
    parser.add_argument("--chip-size", type=int, default=224, help="Square chip size in pixels")
    parser.add_argument("--min-valid-frac", type=float, default=0.95, help="Minimum 3-sensor valid pixel fraction")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Target validation fraction per train city")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument(
        "--max-chips-per-city",
        type=int,
        default=0,
        help="Optional cap on kept chips per city (0 = all valid chips)",
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        default=None,
        help="Cities to tile (defaults to all CITY_SCENE_DIRS with liss3, eos04, cartodem on disk)",
    )
    parser.add_argument(
        "--build-liss4-city",
        type=str,
        default=None,
        help="Optional city name (e.g. bengaluru) for building 5.8 m LISS-4 eval chips",
    )
    parser.add_argument(
        "--include-liss4",
        action="store_true",
        help="Auto-build LISS-4 eval dataset for bengaluru if raw LISS-4 GeoTIFFs exist",
    )
    parser.add_argument(
        "--liss4-max-chips",
        type=int,
        default=120,
        help="Maximum LISS-4 eval chips to keep",
    )
    return parser.parse_args()


def _discover_available_cities(raw_dir: Path) -> list[str]:
    cities: list[str] = []
    for city, (l3_rel, e04_rel, dem_rel, _) in CITY_SCENE_DIRS.items():
        l3_dir, e04_dir, dem_dir = raw_dir / l3_rel, raw_dir / e04_rel, raw_dir / dem_rel
        if (
            l3_dir.exists()
            and e04_dir.exists()
            and dem_dir.exists()
            and any(l3_dir.rglob("BAND2.tif"))
            and any(e04_dir.rglob("imagery_HH.tif"))
            and any(p.suffix.lower() in {".tif", ".tiff"} for p in dem_dir.rglob("*"))
        ):
            cities.append(city)
    return cities


def _build_liss4_dataset(
    city: str,
    raw_dir: Path,
    out_root: Path,
    chip_size: int,
    min_valid_frac: float,
    max_chips: int,
) -> Path | None:
    if city not in CITY_SCENE_DIRS:
        raise ValueError(f"Unknown LISS-4 city '{city}'")
    _, e04_rel, dem_rel, wc_rel = CITY_SCENE_DIRS[city]
    liss4_root = raw_dir / "liss4" / city
    if not liss4_root.exists() or not any(p.suffix.lower() in {".tif", ".tiff"} for p in liss4_root.rglob("*")):
        print(f"[LISS-4:{city}] Skipping: no .tif files under {liss4_root}")
        return None

    liss4_out_dir = out_root / f"v21_liss4_{city}"
    records, summary = tile_liss4_eval_scene(
        city=city,
        liss4_root=liss4_root,
        eos04_root=raw_dir / e04_rel,
        cartodem_root=raw_dir / dem_rel,
        worldcover_root=raw_dir / wc_rel,
        out_dir=liss4_out_dir,
        chip_size=chip_size,
        min_valid_frac=min_valid_frac,
        max_chips=max_chips,
    )
    manifest = {
        "schema_version": "2.1-liss4",
        "data_mode": "REAL_SOVEREIGN_FREE_ISRO_LISS4_EOS04_CARTODEM",
        "city": city,
        "chip_size": int(chip_size),
        "min_valid_frac": float(min_valid_frac),
        "wavelength_metadata": {
            "liss4_wavelengths_um": list(LISS4_WAVELENGTHS_UM),
            "eos04_freq_ghz": float(EOS04_FREQ_GHZ),
            "eos04_dofa_wavelength_token": float(EOS04_DOFA_WAVELENGTH_TOKEN),
            "channel_names": list(LISS4_CHANNEL_NAMES),
            "macro_lulc_names": {str(k): v for k, v in MACRO_LULC_NAMES.items()},
        },
        "city_qa": summary,
        "chips": records,
    }
    manifest_path = liss4_out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[LISS-4:{city}] kept={summary['kept']} rejected={summary['rejected']} -> {manifest_path}")
    return manifest_path


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    report_path = Path(args.report_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    selected_cities = args.cities if args.cities is not None else _discover_available_cities(raw_dir)
    if not selected_cities:
        raise RuntimeError(f"No valid cities found under {raw_dir}")

    all_chips: list[dict[str, Any]] = []
    city_qa: dict[str, Any] = {}

    for city in selected_cities:
        if city not in CITY_SCENE_DIRS:
            raise ValueError(f"Unknown city '{city}'. Expected one of {sorted(CITY_SCENE_DIRS.keys())}")
        l3_rel, e04_rel, dem_rel, wc_rel = CITY_SCENE_DIRS[city]
        wc_root = raw_dir / wc_rel
        records, summary = tile_city_scene(
            city=city,
            liss3_root=raw_dir / l3_rel,
            eos04_root=raw_dir / e04_rel,
            cartodem_root=raw_dir / dem_rel,
            out_dir=out_dir,
            chip_size=args.chip_size,
            min_valid_frac=args.min_valid_frac,
            worldcover_root=wc_root if wc_root.exists() else None,
            max_chips=args.max_chips_per_city,
        )
        all_chips.extend(records)
        city_qa[city] = summary
        print(
            f"[{city}] kept={summary['kept']} rejected={summary['rejected']} "
            f"(prefilter_skipped={summary['prefilter_skipped']}) "
            f"water_chips={summary['water_chips']} water_px_frac={summary['water_px_frac']:.5f}"
        )

    folds = build_loco_splits(all_chips, val_ratio=args.val_ratio, seed=args.seed)
    loco_verification = verify_loco_splits(all_chips, folds)

    has_any_wc = any(bool(s["has_worldcover"]) for s in city_qa.values())
    label_source = "esa_worldcover_10m_plus_mndwi_ndvi" if has_any_wc else "mndwi_ndvi_water_mask"

    wavelength_meta = {
        "liss3_wavelengths_um": list(LISS3_WAVELENGTHS_UM),
        "eos04_freq_ghz": float(EOS04_FREQ_GHZ),
        "eos04_dofa_wavelength_token": float(EOS04_DOFA_WAVELENGTH_TOKEN),
        "channel_names": list(V21_CHANNEL_NAMES),
        "macro_lulc_names": {str(k): v for k, v in MACRO_LULC_NAMES.items()},
    }

    manifest = {
        "schema_version": "2.1",
        "data_mode": "REAL_SOVEREIGN_FREE_ISRO_LISS3_EOS04_CARTODEM",
        "label_source": label_source,
        "chip_size": int(args.chip_size),
        "min_valid_frac": float(args.min_valid_frac),
        "val_ratio": float(args.val_ratio),
        "seed": int(args.seed),
        "wavelength_metadata": wavelength_meta,
        "city_qa": city_qa,
        "loco_verification": loco_verification,
        "chips": all_chips,
        "folds": folds,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    fold_subset_counts = {
        fname: {k: len(v) for k, v in fdata["label_subsets"].items()}
        for fname, fdata in folds.items()
    }
    qa_report = {
        "schema_version": "2.1",
        "data_mode": "REAL_SOVEREIGN_FREE_ISRO_LISS3_EOS04_CARTODEM",
        "label_source": label_source,
        "chip_size": int(args.chip_size),
        "min_valid_frac": float(args.min_valid_frac),
        "total_chips": len(all_chips),
        "wavelength_metadata": wavelength_meta,
        "cities": city_qa,
        "loco_verification": loco_verification,
        "fold_counts": loco_verification["fold_counts"],
        "fold_label_subset_counts": fold_subset_counts,
        "manifest_path": manifest_path.as_posix(),
    }
    report_path.write_text(json.dumps(qa_report, indent=2), encoding="utf-8")

    print(
        f"Built {len(all_chips)} total chips across {len(selected_cities)} cities | "
        f"leakage_verified={loco_verification['leakage_verified']} | "
        f"min_intercity_km={loco_verification['min_intercity_km_observed']}"
    )
    print(f"Manifest: {manifest_path}")
    print(f"QA Report: {report_path}")

    liss4_city = args.build_liss4_city or ("bengaluru" if args.include_liss4 else None)
    if liss4_city is not None:
        _build_liss4_dataset(
            city=liss4_city,
            raw_dir=raw_dir,
            out_root=out_dir.parent,
            chip_size=args.chip_size,
            min_valid_frac=args.min_valid_frac,
            max_chips=args.liss4_max_chips,
        )


if __name__ == "__main__":
    main()
