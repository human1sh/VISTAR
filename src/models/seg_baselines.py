"""Classical & ML pixel-level water segmentation baselines for VISTAR.

Includes:
  - MNDWI threshold baseline (fixed 0.0 and adaptive Otsu)
  - SAR-only dual-pol backscatter threshold baseline
  - Random Forest pixel classifier on [G, R, NIR, SWIR, HH_dB, HV_dB, m_opt]
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier


def otsu_threshold(values: np.ndarray, nbins: int = 128) -> float:
    """Compute Otsu's threshold for a 1D array of finite scalar values."""
    v = np.asarray(values, dtype=np.float32)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return 0.0
    lo, hi = float(np.min(v)), float(np.max(v))
    if hi <= lo:
        return lo
    hist, edges = np.histogram(v, bins=nbins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    weight1 = np.cumsum(hist).astype(np.float64)
    weight2 = weight1[-1] - weight1
    mean1 = np.cumsum(hist * centers) / np.maximum(weight1, 1e-12)
    mean_tot = np.sum(hist * centers) / max(weight1[-1], 1e-12)
    mean2 = (mean_tot * weight1[-1] - np.cumsum(hist * centers)) / np.maximum(weight2, 1e-12)
    between = weight1 * weight2 * (mean1 - mean2) ** 2
    idx = int(np.argmax(between))
    return float(centers[idx])


def predict_mndwi_otsu(
    mndwi: np.ndarray,
    valid_mask: np.ndarray | None = None,
    min_thresh: float = -0.10,
    max_thresh: float = 0.25,
) -> tuple[np.ndarray, float]:
    """Predict water mask using bounded Otsu thresholding on MNDWI."""
    arr = np.asarray(mndwi, dtype=np.float32)
    valid = np.isfinite(arr) if valid_mask is None else (np.asarray(valid_mask, dtype=bool) & np.isfinite(arr))
    if not np.any(valid):
        return np.zeros(arr.shape, dtype=np.uint8), 0.0
    t = float(np.clip(otsu_threshold(arr[valid]), min_thresh, max_thresh))
    pred = (valid & (arr > t)).astype(np.uint8)
    return pred, round(t, 4)


def predict_sar_threshold(
    hh_db: np.ndarray,
    hv_db: np.ndarray | None = None,
    hh_thresh_db: float = -14.5,
    hv_thresh_db: float = -20.5,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Predict open water solely from low specular SAR backscatter (dB)."""
    hh = np.asarray(hh_db, dtype=np.float32)
    valid = np.isfinite(hh) if valid_mask is None else (np.asarray(valid_mask, dtype=bool) & np.isfinite(hh))
    water = valid & (hh <= float(hh_thresh_db))
    if hv_db is not None:
        hv = np.asarray(hv_db, dtype=np.float32)
        water &= np.isfinite(hv) & (hv <= float(hv_thresh_db))
    return water.astype(np.uint8)


class RandomForestWaterBaseline:
    """Lightweight Random Forest pixel classifier for SAR+optical fusion tensors."""

    def __init__(self, n_estimators: int = 80, max_depth: int = 10, seed: int = 42) -> None:
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=seed,
            n_jobs=1,
            class_weight="balanced_subsample",
        )

    def fit(self, x_chw: np.ndarray, y_hw: np.ndarray, max_samples: int = 20000, seed: int = 42) -> "RandomForestWaterBaseline":
        c, h, w = x_chw.shape
        x = np.moveaxis(x_chw, 0, -1).reshape(h * w, c)
        y = np.asarray(y_hw, dtype=np.uint8).reshape(h * w)
        if x.shape[0] > max_samples:
            rng = np.random.default_rng(seed)
            idx = rng.choice(x.shape[0], size=max_samples, replace=False)
            x, y = x[idx], y[idx]
        self.clf.fit(x, y)
        return self

    def predict_proba_hw(self, x_chw: np.ndarray) -> np.ndarray:
        c, h, w = x_chw.shape
        x = np.moveaxis(x_chw, 0, -1).reshape(h * w, c)
        probs = self.clf.predict_proba(x)
        water_col = 1 if probs.shape[1] > 1 else 0
        return probs[:, water_col].reshape(h, w).astype(np.float32)

    def predict_hw(self, x_chw: np.ndarray, thresh: float = 0.5) -> np.ndarray:
        return (self.predict_proba_hw(x_chw) >= float(thresh)).astype(np.uint8)


def compute_seg_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    pixel_size_m: float = 24.0,
) -> dict[str, Any]:
    """Compute pixel-level IoU, F1, Precision, Recall, and false-alarm density (FA/km²)."""
    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    tp = int(np.sum(p & g))
    fp = int(np.sum(p & ~g))
    fn = int(np.sum(~p & g))
    area_km2 = max((p.size * (float(pixel_size_m) ** 2)) / 1e6, 1e-9)

    iou = tp / max(1, tp + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * tp / max(1, 2 * tp + fp + fn)
    return {
        "iou": round(float(iou), 4),
        "f1": round(float(f1), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "fa_per_km2": round(float(fp) / area_km2, 3),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }
