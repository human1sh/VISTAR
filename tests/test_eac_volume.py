"""Unit tests for relative Elevation-Area-Capacity (EAC) storage curves."""

from __future__ import annotations

import numpy as np
import pytest

from src.eval.eac_volume import CARTODEM_VERTICAL_RMSE_M, compute_relative_eac


def test_eac_monotonic_and_flagged_as_proxy() -> None:
    yy, xx = np.mgrid[0:40, 0:40].astype(np.float32)
    r = np.hypot(yy - 20.0, xx - 20.0)
    dem = 80.0 + 0.4 * r  # conical bowl
    mask = r <= 15.0

    res = compute_relative_eac(dem, mask, basin_id="test_bowl", pixel_size_m=30.0, n_levels=10)
    assert res.is_screening_proxy_only is True
    assert res.vertical_rmse_m == CARTODEM_VERTICAL_RMSE_M
    assert "screening proxy" in res.caveat.lower()
    assert len(res.curve) == 10

    areas = [p.area_m2 for p in res.curve]
    vols = [p.volume_m3 for p in res.curve]
    assert areas == sorted(areas)
    assert vols == sorted(vols)
    assert vols[-1] > 0.0
    for p in res.curve:
        assert p.volume_low_m3 <= p.volume_m3 <= p.volume_high_m3


def test_eac_empty_mask_raises() -> None:
    dem = np.zeros((10, 10), dtype=np.float32)
    mask = np.zeros((10, 10), dtype=bool)
    with pytest.raises(ValueError, match="no valid DEM pixels"):
        compute_relative_eac(dem, mask, basin_id="empty")
