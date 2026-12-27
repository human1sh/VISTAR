"""Multi-class LULC, occluded water continuity, bootstrap CI, and calibration metrics."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def compute_multiclass_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 5,
    ignore_index: int = -1,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute vectorized confusion matrix, mIoU, mF1, pixel accuracy, and per-class stats."""
    k = int(num_classes)
    p_arr = np.asarray(preds, dtype=np.int64).reshape(-1)
    t_arr = np.asarray(targets, dtype=np.int64).reshape(-1)

    valid = (t_arr != int(ignore_index)) & (t_arr >= 0) & (t_arr < k) & (p_arr >= 0) & (p_arr < k)
    p_v = p_arr[valid]
    t_v = t_arr[valid]

    if t_v.size == 0:
        cm = np.zeros((k, k), dtype=np.int64)
    else:
        cm = np.bincount(t_v * k + p_v, minlength=k * k).reshape(k, k)

    names = list(class_names) if class_names is not None else [str(i) for i in range(k)]
    if len(names) != k:
        raise ValueError(f"Expected {k} class_names, got {len(names)}")

    per_class: dict[str, dict[str, float | int]] = {}
    active_ious: list[float] = []
    active_f1s: list[float] = []

    for cid in range(k):
        tp = int(cm[cid, cid])
        fp = int(cm[:, cid].sum() - tp)
        fn = int(cm[cid, :].sum() - tp)
        support = int(cm[cid, :].sum())
        union = tp + fp + fn

        iou = float(tp / union) if union > 0 else 0.0
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

        per_class[names[cid]] = {
            "iou": round(iou, 6),
            "f1": round(f1, 6),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "support": support,
        }
        if support > 0:
            active_ious.append(iou)
            active_f1s.append(f1)

    total_px = int(cm.sum())
    pixel_acc = float(np.trace(cm) / total_px) if total_px > 0 else 0.0
    miou = float(np.mean(active_ious)) if active_ious else 0.0
    mf1 = float(np.mean(active_f1s)) if active_f1s else 0.0

    return {
        "miou": round(miou, 6),
        "mf1": round(mf1, 6),
        "pixel_accuracy": round(pixel_acc, 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _binary_region_metrics(
    pred_bool: np.ndarray,
    gt_bool: np.ndarray,
    region_mask: np.ndarray,
    pixel_size_m: float,
) -> dict[str, Any]:
    n_px = int(region_mask.sum())
    if n_px == 0:
        return {
            "pixels": 0,
            "iou": None,
            "f1": None,
            "precision": None,
            "recall": None,
            "fa_per_km2": None,
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
    p = pred_bool[region_mask]
    g = gt_bool[region_mask]
    tp = int(np.sum(p & g))
    fp = int(np.sum(p & ~g))
    fn = int(np.sum(~p & g))
    area_km2 = max((n_px * (float(pixel_size_m) ** 2)) / 1e6, 1e-9)

    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "pixels": n_px,
        "iou": round(iou, 6),
        "f1": round(f1, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "fa_per_km2": round(float(fp) / area_km2, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def compute_occluded_water_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    valid_mask: np.ndarray,
    optical_mask: np.ndarray,
    pixel_size_m: float = 24.0,
) -> dict[str, Any]:
    """Score binary water continuity over full valid chips vs strictly cloud-occluded pixels."""
    p_bool = np.asarray(preds, dtype=bool)
    g_bool = np.asarray(targets, dtype=bool)
    v_bool = np.asarray(valid_mask, dtype=bool)
    occ_bool = v_bool & (np.asarray(optical_mask, dtype=np.float32) <= 0.5)

    full_res = _binary_region_metrics(p_bool, g_bool, v_bool, pixel_size_m=pixel_size_m)
    occ_res = _binary_region_metrics(p_bool, g_bool, occ_bool, pixel_size_m=pixel_size_m)
    occ_res["occluded_pixels"] = int(occ_bool.sum())
    return {
        "full_chip": full_res,
        "occluded_only": occ_res,
    }


def bootstrap_chip_ci(
    chip_scores: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Deterministic chip-level bootstrap confidence interval."""
    arr = np.asarray([float(x) for x in chip_scores if np.isfinite(x)], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_chips": 0}
    mean_val = float(arr.mean())
    if n == 1:
        return {"mean": mean_val, "std": 0.0, "ci_low": mean_val, "ci_high": mean_val, "n_chips": 1}

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = arr[idx].mean(axis=1)
    return {
        "mean": round(mean_val, 6),
        "std": round(float(boot_means.std(ddof=1)), 6),
        "ci_low": round(float(np.quantile(boot_means, alpha / 2.0)), 6),
        "ci_high": round(float(np.quantile(boot_means, 1.0 - alpha / 2.0)), 6),
        "n_chips": n,
    }


def _extract_valid_probs_and_targets(
    probs: np.ndarray,
    targets: np.ndarray,
    valid_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    p = np.asarray(probs, dtype=np.float64)
    t = np.asarray(targets, dtype=np.int64)
    if p.ndim == t.ndim + 1:
        k = p.shape[-1]
        p_flat = p.reshape(-1, k)
        t_flat = t.reshape(-1)
        v_flat = (
            np.ones_like(t_flat, dtype=bool)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=bool).reshape(-1)
        )
        keep = v_flat & (t_flat >= 0) & (t_flat < k) & np.all(np.isfinite(p_flat), axis=1)
        return p_flat[keep], t_flat[keep], False

    p_flat = p.reshape(-1)
    t_flat = t.reshape(-1)
    v_flat = (
        np.ones_like(t_flat, dtype=bool)
        if valid_mask is None
        else np.asarray(valid_mask, dtype=bool).reshape(-1)
    )
    keep = v_flat & ((t_flat == 0) | (t_flat == 1)) & np.isfinite(p_flat)
    return p_flat[keep], t_flat[keep], True


def compute_ece_and_brier(
    probs: np.ndarray,
    targets: np.ndarray,
    valid_mask: np.ndarray | None = None,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE), MCE, and Brier score for binary or multi-class probs."""
    p_v, t_v, is_binary = _extract_valid_probs_and_targets(probs, targets, valid_mask)
    n_px = int(t_v.shape[0])
    nb = max(1, int(n_bins))

    if n_px == 0:
        empty_bins = [
            {
                "bin_lo": round(i / nb, 6),
                "bin_hi": round((i + 1) / nb, 6),
                "count": 0,
                "avg_conf": 0.0,
                "avg_acc": 0.0,
            }
            for i in range(nb)
        ]
        return {"ece": 0.0, "mce": 0.0, "brier": 0.0, "n_pixels": 0, "bins": empty_bins}

    if is_binary:
        p_clip = np.clip(p_v, 0.0, 1.0)
        conf = np.where(p_clip >= 0.5, p_clip, 1.0 - p_clip)
        pred_cls = (p_clip >= 0.5).astype(np.int64)
        acc = (pred_cls == t_v).astype(np.float64)
        brier = float(np.mean((p_clip - t_v.astype(np.float64)) ** 2))
    else:
        k = p_v.shape[1]
        p_clip = np.clip(p_v, 0.0, 1.0)
        conf = p_clip.max(axis=1)
        pred_cls = p_clip.argmax(axis=1)
        acc = (pred_cls == t_v).astype(np.float64)
        one_hot = np.eye(k, dtype=np.float64)[t_v]
        brier = float(np.mean(np.sum((p_clip - one_hot) ** 2, axis=1)))

    bin_idx = np.clip((conf * nb).astype(np.int64), 0, nb - 1)
    ece = 0.0
    mce = 0.0
    bins_out: list[dict[str, Any]] = []
    for b in range(nb):
        in_bin = bin_idx == b
        cnt = int(in_bin.sum())
        lo = b / nb
        hi = (b + 1) / nb
        if cnt > 0:
            avg_conf = float(conf[in_bin].mean())
            avg_acc = float(acc[in_bin].mean())
            gap = abs(avg_acc - avg_conf)
            ece += (cnt / n_px) * gap
            mce = max(mce, gap)
        else:
            avg_conf = 0.0
            avg_acc = 0.0
        bins_out.append(
            {
                "bin_lo": round(lo, 6),
                "bin_hi": round(hi, 6),
                "count": cnt,
                "avg_conf": round(avg_conf, 6),
                "avg_acc": round(avg_acc, 6),
            }
        )

    return {
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "brier": round(float(brier), 6),
        "n_pixels": n_px,
        "bins": bins_out,
    }


def fit_temperature_scaling(
    logits: np.ndarray,
    targets: np.ndarray,
    valid_mask: np.ndarray | None = None,
    is_binary: bool = False,
) -> float:
    """Fit post-hoc temperature scalar ``T in [0.1, 10.0]`` minimizing validation NLL."""
    z = np.asarray(logits, dtype=np.float64)
    t = np.asarray(targets, dtype=np.int64)

    if is_binary:
        z_flat = z.reshape(-1)
        t_flat = t.reshape(-1)
        v_flat = (
            np.ones_like(t_flat, dtype=bool)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=bool).reshape(-1)
        )
        keep = v_flat & ((t_flat == 0) | (t_flat == 1)) & np.isfinite(z_flat)
        zv = z_flat[keep]
        tv = t_flat[keep].astype(np.float64)
        if zv.size == 0:
            return 1.0

        def _nll(temp: float) -> float:
            s = zv / temp
            return float(np.mean(np.logaddexp(0.0, s) - tv * s))

    else:
        k = z.shape[-1]
        z_flat = z.reshape(-1, k)
        t_flat = t.reshape(-1)
        v_flat = (
            np.ones_like(t_flat, dtype=bool)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=bool).reshape(-1)
        )
        keep = v_flat & (t_flat >= 0) & (t_flat < k) & np.all(np.isfinite(z_flat), axis=1)
        zv = z_flat[keep]
        tv = t_flat[keep]
        if zv.size == 0:
            return 1.0
        row_idx = np.arange(zv.shape[0])

        def _nll(temp: float) -> float:
            s = zv / temp
            lse = logsumexp(s, axis=1)
            return float(np.mean(lse - s[row_idx, tv]))

    res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def select_worst_chips(
    chip_records: list[dict[str, Any]],
    metric_key: str = "miou",
    k: int = 3,
) -> list[dict[str, Any]]:
    """Deterministically return the bottom-``k`` failure chips sorted by ``(metric, chip_id)``."""
    ordered = sorted(chip_records, key=lambda r: (float(r[metric_key]), str(r["chip_id"])))
    return ordered[: max(0, int(k))]
