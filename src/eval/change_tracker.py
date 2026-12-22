"""Bi-temporal T1 -> T2 surface-water change state machine for VISTAR.

Classifies every pixel into one of six mutually exclusive labels:
  - 0: land (dry at both T1 and T2)
  - 1: permanent (water at both T1 and T2)
  - 2: seasonal (water at T1, dry at T2, modest confidence / typical dry-down)
  - 3: drying_early (strong drop in water probability from T1 to T2)
  - 4: newly_observed (dry at T1, water at T2)
  - 5: uncertain (invalid / cloud-masked in either epoch)
"""

from __future__ import annotations

from typing import Any

import numpy as np

STATE_NAMES: dict[int, str] = {
    0: "land",
    1: "permanent",
    2: "seasonal",
    3: "drying_early",
    4: "newly_observed",
    5: "uncertain",
}


def classify_water_change(
    prob_t1: np.ndarray,
    prob_t2: np.ndarray,
    valid_t1: np.ndarray | None = None,
    valid_t2: np.ndarray | None = None,
    water_thresh: float = 0.50,
    early_dry_delta: float = 0.35,
) -> np.ndarray:
    """Classify bi-temporal water probabilities into VISTAR change states (uint8)."""
    p1 = np.asarray(prob_t1, dtype=np.float32)
    p2 = np.asarray(prob_t2, dtype=np.float32)
    if p1.shape != p2.shape:
        raise ValueError(f"Shape mismatch: {p1.shape} vs {p2.shape}")

    v1 = np.isfinite(p1) if valid_t1 is None else (np.asarray(valid_t1, dtype=bool) & np.isfinite(p1))
    v2 = np.isfinite(p2) if valid_t2 is None else (np.asarray(valid_t2, dtype=bool) & np.isfinite(p2))
    both_valid = v1 & v2

    w1 = p1 >= float(water_thresh)
    w2 = p2 >= float(water_thresh)
    drop = p1 - p2

    out = np.full(p1.shape, 5, dtype=np.uint8)  # uncertain default
    out[both_valid & ~w1 & ~w2] = 0  # land
    out[both_valid & w1 & w2] = 1  # permanent
    out[both_valid & w1 & ~w2 & (drop < float(early_dry_delta))] = 2  # seasonal
    out[both_valid & w1 & ~w2 & (drop >= float(early_dry_delta))] = 3  # drying_early
    out[both_valid & ~w1 & w2] = 4  # newly_observed
    return out


def summarize_water_change(state_map: np.ndarray, pixel_size_m: float = 24.0) -> dict[str, Any]:
    """Summarize transition counts, areas (ha), and shares of observed pixels."""
    arr = np.asarray(state_map, dtype=np.uint8)
    total_px = int(arr.size)
    px_ha = (float(pixel_size_m) ** 2) / 10000.0
    counts = {name: int(np.sum(arr == code)) for code, name in STATE_NAMES.items()}
    valid_px = total_px - counts["uncertain"]
    water_px = counts["permanent"] + counts["seasonal"] + counts["drying_early"] + counts["newly_observed"]

    return {
        "pixel_size_m": float(pixel_size_m),
        "total_pixels": total_px,
        "valid_pixels": int(valid_px),
        "uncertain_pixels": int(counts["uncertain"]),
        "total_water_affected_ha": round(water_px * px_ha, 2),
        "states": {
            name: {
                "code": int(code),
                "pixels": int(counts[name]),
                "area_ha": round(counts[name] * px_ha, 2),
                "share_of_valid_pct": (
                    round(100.0 * counts[name] / max(1, valid_px), 3)
                    if name != "uncertain" and valid_px > 0
                    else 0.0
                ),
                "share_of_water_pct": (
                    round(100.0 * counts[name] / max(1, water_px), 2)
                    if name in {"permanent", "seasonal", "drying_early", "newly_observed"}
                    else 0.0
                ),
            }
            for code, name in STATE_NAMES.items()
        },
    }
