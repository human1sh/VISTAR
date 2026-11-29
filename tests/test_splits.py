"""Tests for leak-free spatial block splitting."""

from __future__ import annotations

import pytest

from src.data.splits import assign_spatial_blocks, verify_spatial_disjointness


def _make_synthetic_tiles() -> list[dict]:
    tiles = []
    tid = 0
    for r in range(6):
        for c in range(6):
            boxes = []
            if (r + c) % 2 == 0:
                boxes.append({"class_id": 0, "bbox": [10.0, 10.0, 50.0, 50.0]})
            if (r + c) % 3 == 0:
                boxes.append({"class_id": 2, "bbox": [80.0, 80.0, 110.0, 110.0]})
            tiles.append(
                {
                    "tile_id": f"r{r:02d}_c{c:02d}",
                    "row_idx": r,
                    "col_idx": c,
                    "x0": c * 640,
                    "y0": r * 640,
                    "width": 640,
                    "height": 640,
                    "boxes": boxes,
                }
            )
            tid += 1
    return tiles


def test_spatial_blocks_are_disjoint_and_deterministic() -> None:
    tiles_a = _make_synthetic_tiles()
    tiles_b = _make_synthetic_tiles()

    split_a, _ = assign_spatial_blocks(tiles_a, 3840, 3840, block_rows=3, block_cols=3, seed=42)
    split_b, _ = assign_spatial_blocks(tiles_b, 3840, 3840, block_rows=3, block_cols=3, seed=42)

    assert split_a == split_b
    assert set(split_a.values()) == {"train", "val", "test"}
    verify_spatial_disjointness(tiles_a, split_a)


def test_verify_spatial_disjointness_catches_overlap() -> None:
    tiles = [
        {"tile_id": "a", "x0": 0, "y0": 0, "width": 640, "height": 640, "spatial_block": [0, 0]},
        {"tile_id": "b", "x0": 320, "y0": 0, "width": 640, "height": 640, "spatial_block": [0, 1]},
    ]
    with pytest.raises(AssertionError, match="Pixel overlap leakage"):
        verify_spatial_disjointness(tiles, {"a": "train", "b": "test"})
