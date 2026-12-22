"""D8 flow-accumulation hydrology and check-dam candidate siting for VISTAR.

Designed for free ISRO CartoDEM (30 m) rasters. Operates purely on NumPy arrays
and returns deterministic, georeferenced rankings of drainage cells suitable for
village pond / check-dam screening.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter

# Standard D8 neighbor offsets (dr, dc) ordered clockwise from East.
_D8_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
)


@dataclass(frozen=True)
class SitingCandidate:
    """A ranked candidate location for a village pond or check-dam."""

    rank: int
    row: int
    col: int
    x: float
    y: float
    score: float
    flow_accum_cells: int
    catchment_ha: float
    slope_deg: float
    elevation_m: float
    water_nearby: bool


def compute_slope_deg(dem: np.ndarray, pixel_size_m: float = 30.0) -> np.ndarray:
    """Compute surface slope in degrees using finite differences."""
    arr = np.asarray(dem, dtype=np.float32)
    gy, gx = np.gradient(arr, float(pixel_size_m))
    slope_rad = np.arctan(np.hypot(gx, gy))
    return np.degrees(slope_rad).astype(np.float32)


def compute_d8_flow_direction(dem: np.ndarray, pixel_size_m: float = 30.0) -> np.ndarray:
    """Compute D8 steepest-descent flow direction index (0..7) or -1 for sink/boundary.

    Flat pixels route to a lower neighbor only if strictly lower; otherwise marked -1.
    """
    h, w = dem.shape
    arr = np.asarray(dem, dtype=np.float32)
    valid = np.isfinite(arr)
    best_drop = np.zeros((h, w), dtype=np.float32)
    flow_dir = np.full((h, w), -1, dtype=np.int8)

    for idx, (dr, dc) in enumerate(_D8_OFFSETS):
        dist = float(pixel_size_m) * (np.sqrt(2.0) if (dr != 0 and dc != 0) else 1.0)
        # Source slice and target (neighbor) slice
        r0 = max(0, -dr)
        r1 = min(h, h - dr)
        c0 = max(0, -dc)
        c1 = min(w, w - dc)

        src = arr[r0:r1, c0:c1]
        nbr = arr[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        pair_valid = valid[r0:r1, c0:c1] & valid[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        drop = np.where(pair_valid, (src - nbr) / dist, -1.0)

        better = drop > best_drop[r0:r1, c0:c1]
        best_drop[r0:r1, c0:c1] = np.where(better, drop, best_drop[r0:r1, c0:c1])
        flow_dir[r0:r1, c0:c1] = np.where(better, np.int8(idx), flow_dir[r0:r1, c0:c1])

    return flow_dir


def compute_d8_flow_accumulation(flow_dir: np.ndarray) -> np.ndarray:
    """Compute upstream contributing cell count using topological Kahn traversal.

    Each cell starts with accumulation 1 (itself) and pushes its total downstream.
    Guaranteed O(N) runtime without Python recursion depth limits.
    """
    h, w = flow_dir.shape
    n = h * w
    flat_dir = flow_dir.ravel()
    target = np.full(n, -1, dtype=np.int32)
    indegree = np.zeros(n, dtype=np.int32)

    rows = np.arange(h, dtype=np.int32)[:, None]
    cols = np.arange(w, dtype=np.int32)[None, :]
    src_idx = (rows * w + cols).ravel()

    for idx, (dr, dc) in enumerate(_D8_OFFSETS):
        mask = flat_dir == idx
        if not np.any(mask):
            continue
        r = src_idx[mask] // w + dr
        c = src_idx[mask] % w + dc
        in_bounds = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        s = src_idx[mask][in_bounds]
        t = r[in_bounds] * w + c[in_bounds]
        target[s] = t

    valid_t = target >= 0
    np.add.at(indegree, target[valid_t], 1)

    acc = np.ones(n, dtype=np.int32)
    queue = np.flatnonzero(indegree == 0).tolist()
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        v = int(target[u])
        if v >= 0:
            acc[v] += acc[u]
            indegree[v] -= 1
            if indegree[v] == 0:
                queue.append(v)

    return acc.reshape((h, w))


def score_checkdam_sites(
    dem: np.ndarray,
    pixel_size_m: float = 30.0,
    water_mask: np.ndarray | None = None,
    min_flow_cells: int = 25,
    max_slope_deg: float = 12.0,
    top_k: int = 25,
    nms_radius_px: int = 8,
    transform: Any | None = None,
) -> tuple[list[SitingCandidate], np.ndarray, np.ndarray, np.ndarray]:
    """Rank check-dam / village pond candidate sites from a DEM.

    Returns ``(candidates, score_map, flow_accum, slope_deg)``.
    The composite score favors:
      - High upstream drainage accumulation (log-scaled)
      - Gentle valley slopes suitable for earthen bunds (peak around 1–5 deg)
      - Avoiding pixels already flooded by permanent open water
    """
    arr = np.asarray(dem, dtype=np.float32)
    valid = np.isfinite(arr)
    slope = compute_slope_deg(np.where(valid, arr, np.nanmedian(arr)), pixel_size_m=pixel_size_m)
    fdir = compute_d8_flow_direction(arr, pixel_size_m=pixel_size_m)
    facc = compute_d8_flow_accumulation(fdir)

    # Normalize log flow accumulation among cells meeting the minimum catchment.
    log_acc = np.log1p(facc.astype(np.float32))
    acc_max = float(np.max(log_acc[valid])) if np.any(valid) else 1.0
    acc_norm = np.clip(log_acc / max(acc_max, 1e-6), 0.0, 1.0)

    # Gentle-slope preference: optimal around 2.5 deg, decays toward max_slope_deg.
    slope_score = np.exp(-((slope - 2.5) ** 2) / (2.0 * 4.0**2)).astype(np.float32)

    # Mild local concavity proxy (surrounding mean higher than center = valley floor).
    filled = np.where(valid, arr, float(np.nanmedian(arr)) if np.any(valid) else 0.0)
    local_mean = uniform_filter(filled, size=5, mode="nearest")
    concavity = np.clip((local_mean - filled) / 5.0, 0.0, 1.0).astype(np.float32)

    eligible = valid & (facc >= int(min_flow_cells)) & (slope <= float(max_slope_deg))
    if water_mask is not None:
        wmask = np.asarray(water_mask, dtype=bool)
        eligible &= ~wmask
    else:
        wmask = np.zeros_like(valid, dtype=bool)

    score_map = np.where(
        eligible,
        0.55 * acc_norm + 0.30 * slope_score + 0.15 * concavity,
        0.0,
    ).astype(np.float32)

    # Spatial non-maximum suppression so candidates spread across catchments.
    win = max(3, 2 * int(nms_radius_px) + 1)
    local_max = maximum_filter(score_map, size=win, mode="constant", cval=0.0)
    peaks = np.argwhere((score_map > 0.0) & (score_map == local_max))
    if peaks.size == 0:
        return [], score_map, facc, slope

    peak_scores = score_map[peaks[:, 0], peaks[:, 1]]
    order = np.argsort(-peak_scores)
    selected: list[SitingCandidate] = []
    px_ha = (float(pixel_size_m) ** 2) / 10000.0
    h, w = arr.shape

    for idx in order:
        if len(selected) >= int(top_k):
            break
        r, c = int(peaks[idx, 0]), int(peaks[idx, 1])
        # Enforce minimum Euclidean spacing against already-accepted candidates.
        if any((r - s.row) ** 2 + (c - s.col) ** 2 < nms_radius_px**2 for s in selected):
            continue
        if transform is not None:
            x, y = transform * (c + 0.5, r + 0.5)
        else:
            x, y = (c + 0.5) * float(pixel_size_m), (r + 0.5) * float(pixel_size_m)
        r0, r1 = max(0, r - 2), min(h, r + 3)
        c0, c1 = max(0, c - 2), min(w, c + 3)
        selected.append(
            SitingCandidate(
                rank=len(selected) + 1,
                row=r,
                col=c,
                x=round(float(x), 2),
                y=round(float(y), 2),
                score=round(float(score_map[r, c]), 4),
                flow_accum_cells=int(facc[r, c]),
                catchment_ha=round(float(facc[r, c]) * px_ha, 2),
                slope_deg=round(float(slope[r, c]), 2),
                elevation_m=round(float(arr[r, c]), 2),
                water_nearby=bool(np.any(wmask[r0:r1, c0:c1])),
            )
        )

    return selected, score_map, facc, slope


def candidates_to_geojson(
    candidates: list[SitingCandidate],
    crs_name: str = "EPSG:32644",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize siting candidates to a GeoJSON FeatureCollection."""
    features = []
    for c in candidates:
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [c.x, c.y]},
                "properties": {
                    "rank": c.rank,
                    "score": c.score,
                    "flow_accum_cells": c.flow_accum_cells,
                    "catchment_ha": c.catchment_ha,
                    "slope_deg": c.slope_deg,
                    "elevation_m": c.elevation_m,
                    "water_nearby": c.water_nearby,
                    "row": c.row,
                    "col": c.col,
                },
            }
        )
    fc: dict[str, Any] = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": crs_name}},
        "features": features,
    }
    if metadata:
        fc["metadata"] = metadata
    return fc
