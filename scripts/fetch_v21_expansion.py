#!/usr/bin/env python3
"""Download Bengaluru LISS-4 (5.8 m) + Patna & Jaipur ISRO scenes + WorldCover COGs."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fetch_worldcover_cog import fetch_city_worldcover  # noqa: E402
from src.data.bhoonidhi import BhoonidhiClient, resolve_credentials  # noqa: E402
from src.data.sar_opt_align import find_cartodem_file  # noqa: E402
import rasterio  # noqa: E402
from rasterio.warp import transform_bounds  # noqa: E402

DOWNLOAD_PLAN: list[tuple[str, str, str, str]] = [
    # (label, collection, product_id, rel_target_dir)
    (
        "bengaluru_liss4",
        "ResourceSat-2A_LISS4-MX70_L2",
        "RAF09FEB2025042427010000064SSANSTUC00GTDC",
        "liss4/bengaluru",
    ),
    (
        "patna_cartodem",
        "CartoSat-1_PAN_CartoDEM_30m",
        "P5_PAN_CD_N25_000_E085_000_30m",
        "cartodem/patna",
    ),
    (
        "patna_liss3",
        "ResourceSat-2A_LISS3_L2",
        "RA314DEC2026051989010500054PSANSTUC00GTDF",
        "liss3/patna",
    ),
    (
        "patna_eos04",
        "EOS-04_SAR-MRS_L2B",
        "E04_SAR_MRS_19DEC2026_353001451345_26744_STUC00ZTD_4029_6_DH_D_R_N25120_E085355",
        "eos04/patna",
    ),
    (
        "jaipur_cartodem",
        "CartoSat-1_PAN_CartoDEM_30m",
        "P5_PAN_CD_N26_000_E075_000_30m",
        "cartodem/jaipur",
    ),
    (
        "jaipur_liss3",
        "ResourceSat-2A_LISS3_L2",
        "RA312DEC2026051961009500053PSANSTUC00GTDF",
        "liss3/jaipur",
    ),
    (
        "jaipur_eos04",
        "EOS-04_SAR-MRS_L2B",
        "E04_SAR_MRS_24DEC2026_358005342911_26820_STUC00ZTD_4151_12_DH_D_R_N26396_E075802",
        "eos04/jaipur",
    ),
]


def _unzip_if_needed(zip_path: Path) -> Path:
    extract_dir = zip_path.with_suffix("")
    if extract_dir.exists() and any(extract_dir.rglob("*.tif")):
        return extract_dir
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return extract_dir


def main() -> None:
    raw_dir = ROOT / "data" / "raw"
    uid, pwd = resolve_credentials(project_root=ROOT)
    cli = BhoonidhiClient(uid, pwd, request_delay_sec=3.0, timeout_sec=180)

    for label, col, pid, rel_dir in DOWNLOAD_PLAN:
        out_zip = raw_dir / rel_dir / f"{pid}.zip"
        print(f"[{label}] Downloading {pid} -> {out_zip} ...", flush=True)
        cli.download_product(pid, col, out_zip)
        size_mb = out_zip.stat().st_size / (1024 * 1024)
        print(f"[{label}] Verified ZIP ({size_mb:.1f} MB), extracting...", flush=True)
        _unzip_if_needed(out_zip)
        print(f"[{label}] Ready.", flush=True)

    for city in ("patna", "jaipur"):
        dem_path = find_cartodem_file(raw_dir / "cartodem" / city)
        with rasterio.open(dem_path) as ds:
            bbox_wgs84 = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
        wc_out = raw_dir / "worldcover" / city / f"worldcover_2021_{city}.tif"
        fetch_city_worldcover(city, bbox_wgs84, wc_out, pad_deg=0.0)

    print("ALL EXPANSION DOWNLOADS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
