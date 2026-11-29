"""Classical Spectral-Morphological Baseline for Cartosat-3 MX pond extraction.

Directly mirrors the AUTO-GASP paradigm (classical thresholding + connected-component
extraction + morphological filtering) using Cartosat-3's 4-band physics:
  - NDWI = (Green - NIR) / (Green + NIR) >= ndwi_threshold
  - NDVI = (NIR - Red) / (NIR + Red) <= ndvi_water_max (rejects wet green paddy)
  - Morphological open/close + area & solidity filtering -> `pond` candidates

Provides a transparent, zero-training baseline against which YOLOv8n is evaluated
on the exact same held-out spatial test split.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.config import resolve_path
from src.eval.metrics import BoxRecord


class SpectralMorphBaseline:
    """Unsupervised spectral-morphological pond detector on 4-band Cartosat-3 tiles."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.name_to_id = {v: int(k) for k, v in cfg["classes"].items()}
        bcfg = cfg["baseline"]
        self.ndwi_thr = float(bcfg["ndwi_threshold"])
        self.ndvi_water_max = float(bcfg.get("ndvi_water_max", 0.18))
        self.min_pond_area_px = int(bcfg["min_pond_area_px"])
        self.min_pond_solidity = float(bcfg.get("min_pond_solidity", 0.35))

    def predict_tile(
        self,
        tile_id: str,
        rgb_u8: np.ndarray,
        ndwi: np.ndarray,
        ndvi: np.ndarray,
        valid_mask: np.ndarray,
    ) -> list[BoxRecord]:
        """Extract candidate pond detections from a single tile's 4-band spectral arrays."""
        _ = rgb_u8  # kept in signature for API consistency
        H, W = ndwi.shape
        preds: list[BoxRecord] = []

        water_mask = (
            (ndwi >= self.ndwi_thr) & (ndvi <= self.ndvi_water_max) & valid_mask
        ).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_OPEN, kernel)
        water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_CLOSE, kernel)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(water_mask, connectivity=8)
        pond_cid = self.name_to_id["pond"]
        for lbl in range(1, n_labels):
            area_px = int(stats[lbl, cv2.CC_STAT_AREA])
            if area_px < self.min_pond_area_px:
                continue
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if (bw * bh) / (H * W) > 0.85:
                continue
            extent = area_px / max(bw * bh, 1)
            if extent < self.min_pond_solidity:
                continue

            comp_ndwi = float(np.mean(ndwi[labels == lbl]))
            score = float(np.clip(0.35 + (comp_ndwi - self.ndwi_thr) * 2.0, 0.25, 0.95))
            preds.append(
                BoxRecord(
                    image_id=tile_id,
                    class_id=pond_cid,
                    bbox=(float(x), float(y), float(x + bw), float(y + bh)),
                    score=round(score, 4),
                )
            )
        return preds

    def predict_split(self, tiles: list[dict[str, Any]]) -> list[BoxRecord]:
        """Run baseline inference over a list of tile manifest records."""
        all_preds: list[BoxRecord] = []
        for rec in tiles:
            img_path = resolve_path(self.cfg, rec["image_path"])
            spec_path = resolve_path(self.cfg, rec["spectral_path"])
            bgr = cv2.imread(str(img_path))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            spec = np.load(spec_path)
            preds = self.predict_tile(
                tile_id=rec["tile_id"],
                rgb_u8=rgb,
                ndwi=spec["ndwi"].astype(np.float32),
                ndvi=spec["ndvi"].astype(np.float32),
                valid_mask=spec["valid_mask"].astype(bool),
            )
            all_preds.extend(preds)
        return all_preds
