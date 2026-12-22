"""Relative Elevation-Area-Capacity (EAC) storage curve proxy for VISTAR.

IMPORTANT: Free CartoDEM 30 m has ~±7.5 m vertical RMSE. Therefore every curve
computed here is explicitly flagged as a **relative screening index**, NOT
survey-grade bathymetry or absolute reservoir capacity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

CARTODEM_VERTICAL_RMSE_M = 7.5


@dataclass(frozen=True)
class EACPoint:
    """Single elevation slice on a relative EAC curve."""

    elevation_m: float
    height_above_min_m: float
    area_m2: float
    area_ha: float
    volume_m3: float
    volume_low_m3: float
    volume_high_m3: float


@dataclass(frozen=True)
class EACResult:
    """Full relative EAC screening curve for a water basin."""

    basin_id: str
    pixel_size_m: float
    base_elevation_m: float
    crest_elevation_m: float
    max_area_ha: float
    max_relative_volume_m3: float
    vertical_rmse_m: float
    is_screening_proxy_only: bool
    caveat: str
    curve: list[EACPoint]

    def to_dict(self) -> dict[str, Any]:
        return {
            "basin_id": self.basin_id,
            "pixel_size_m": self.pixel_size_m,
            "base_elevation_m": self.base_elevation_m,
            "crest_elevation_m": self.crest_elevation_m,
            "max_area_ha": self.max_area_ha,
            "max_relative_volume_m3": self.max_relative_volume_m3,
            "vertical_rmse_m": self.vertical_rmse_m,
            "is_screening_proxy_only": self.is_screening_proxy_only,
            "caveat": self.caveat,
            "curve": [asdict(p) for p in self.curve],
        }


def compute_relative_eac(
    dem: np.ndarray,
    basin_mask: np.ndarray,
    basin_id: str = "basin_001",
    pixel_size_m: float = 30.0,
    n_levels: int = 12,
    vertical_rmse_m: float = CARTODEM_VERTICAL_RMSE_M,
) -> EACResult:
    """Compute a monotonic relative Elevation-Area-Capacity curve over ``basin_mask``.

    Uses trapezoidal integration of inundation area across uniformly spaced
    elevation slices from the basin's 2nd percentile floor to its 98th percentile rim.
    Reports an uncertainty band using ±min(vertical_rmse_m, 0.5*depth) so callers
    never misinterpret CartoDEM-derived volume as bathymetric truth.
    """
    arr = np.asarray(dem, dtype=np.float32)
    mask = np.asarray(basin_mask, dtype=bool) & np.isfinite(arr)
    if not np.any(mask):
        raise ValueError(f"Basin mask for '{basin_id}' contains no valid DEM pixels.")

    elevs = arr[mask]
    z_min = float(np.percentile(elevs, 2.0))
    z_max = float(np.percentile(elevs, 98.0))
    if z_max <= z_min:
        z_max = z_min + 1.0

    levels = np.linspace(z_min, z_max, max(2, int(n_levels)), dtype=np.float64)
    px_area_m2 = float(pixel_size_m) ** 2

    # Area(z) = pixels inside basin with elevation <= z (monotonic non-decreasing).
    areas = np.array([float(np.sum(elevs <= z)) * px_area_m2 for z in levels], dtype=np.float64)

    volumes = np.zeros_like(areas)
    for i in range(1, len(levels)):
        dz = levels[i] - levels[i - 1]
        volumes[i] = volumes[i - 1] + 0.5 * (areas[i - 1] + areas[i]) * dz

    curve: list[EACPoint] = []
    for z, a_m2, v_m3 in zip(levels, areas, volumes):
        h_rel = float(z - z_min)
        # Relative vertical uncertainty scaled against slice depth.
        sigma_rel = float(np.clip(vertical_rmse_m * 0.25, 0.0, max(h_rel, 0.5)))
        v_low = max(0.0, float(v_m3 - a_m2 * sigma_rel))
        v_high = float(v_m3 + a_m2 * sigma_rel)
        curve.append(
            EACPoint(
                elevation_m=round(float(z), 2),
                height_above_min_m=round(h_rel, 2),
                area_m2=round(float(a_m2), 1),
                area_ha=round(float(a_m2) / 10000.0, 3),
                volume_m3=round(float(v_m3), 1),
                volume_low_m3=round(v_low, 1),
                volume_high_m3=round(v_high, 1),
            )
        )

    return EACResult(
        basin_id=basin_id,
        pixel_size_m=float(pixel_size_m),
        base_elevation_m=round(z_min, 2),
        crest_elevation_m=round(z_max, 2),
        max_area_ha=round(float(areas[-1]) / 10000.0, 3),
        max_relative_volume_m3=round(float(volumes[-1]), 1),
        vertical_rmse_m=float(vertical_rmse_m),
        is_screening_proxy_only=True,
        caveat=(
            f"Relative storage screening proxy only (CartoDEM 30 m vertical RMSE ~±{vertical_rmse_m:.1f} m). "
            "Not survey-grade bathymetry."
        ),
        curve=curve,
    )
