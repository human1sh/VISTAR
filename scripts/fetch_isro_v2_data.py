#!/usr/bin/env python3
"""Fetch metadata for coincident free ISRO EOS-04 MRS + CartoDEM 30 m scenes via Bhoonidhi.

Usage:
    python scripts/fetch_isro_v2_data.py --aoi vizianagaram --dry-run
    python scripts/fetch_isro_v2_data.py --aoi bengaluru --start 2026-12-01 --end 2026-12-20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.bhoonidhi import BhoonidhiClient, resolve_credentials  # noqa: E402

AOI_BBOXES: dict[str, tuple[float, float, float, float]] = {
    "vizianagaram": (83.22, 17.95, 83.52, 18.22),
    "bengaluru": (77.45, 12.82, 77.78, 13.15),
}

COLLECTIONS: tuple[str, ...] = (
    "EOS-04_SAR_MRS",
    "CartoDEM_30m",
    "ResourceSat-2A_LISS4_MX",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Query free ISRO scenes on NRSC Bhoonidhi.")
    parser.add_argument("--aoi", choices=sorted(AOI_BBOXES.keys()), default="vizianagaram")
    parser.add_argument("--start", default="2026-12-01", help="ISO start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-12-20", help="ISO end date (YYYY-MM-DD)")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true", help="Print planned query without calling the API.")
    args = parser.parse_args()

    bbox = AOI_BBOXES[args.aoi]
    dt_range = f"{args.start}T00:00:00Z/{args.end}T23:59:59Z"

    if args.dry_run:
        print(json.dumps({"aoi": args.aoi, "bbox": bbox, "datetime": dt_range, "collections": list(COLLECTIONS)}, indent=2))
        return

    uid, pwd = resolve_credentials(project_root=ROOT)
    client = BhoonidhiClient(user_id=uid, password=pwd)
    results = {}
    for col in COLLECTIONS:
        try:
            feats = client.search_stac(collection=col, bbox=bbox, datetime_range=dt_range, limit=args.limit)
            results[col] = [
                {"id": f.get("id"), "datetime": f.get("properties", {}).get("datetime")}
                for f in feats
            ]
        except Exception as exc:
            results[col] = {"error": str(exc)}

    out_path = ROOT / "outputs" / "reports" / f"bhoonidhi_query_{args.aoi}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved query summary -> {out_path}")


if __name__ == "__main__":
    main()
