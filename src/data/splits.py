"""Deterministic, leak-free spatial block splitting and YOLO dataset export."""

from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.config import resolve_path


def assign_spatial_blocks(
    tiles: list[dict[str, Any]],
    scene_height: int,
    scene_width: int,
    block_rows: int = 5,
    block_cols: int = 5,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Assign entire spatial macro-blocks to train/val/test with zero spatial overlap.

    Uses deterministic multi-start search over macro-block assignments (keeping every
    spatial block indivisible) to maximize class coverage across train/val/test while
    matching target split ratios.
    """
    block_h = scene_height / block_rows
    block_w = scene_width / block_cols

    block_to_tiles: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    block_class_counts: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
    total_class_counts: Counter[int] = Counter()

    for t in tiles:
        cx = t["x0"] + 0.5 * t["width"]
        cy = t["y0"] + 0.5 * t["height"]
        br = min(int(cy // block_h), block_rows - 1)
        bc = min(int(cx // block_w), block_cols - 1)
        t["spatial_block"] = [br, bc]
        block_to_tiles[(br, bc)].append(t)
        for box in t["boxes"]:
            cid = int(box["class_id"])
            block_class_counts[(br, bc)][cid] += 1
            total_class_counts[cid] += 1

    active_blocks = sorted(block_to_tiles.keys())
    n_blocks = len(active_blocks)
    n_val = max(1, int(round(n_blocks * val_ratio)))
    n_test = max(1, int(round(n_blocks * (1.0 - train_ratio - val_ratio))))
    n_train = max(1, n_blocks - n_val - n_test)

    rng = np.random.default_rng(seed)
    best_assignment: dict[tuple[int, int], str] | None = None
    best_score = -1e9

    # Multi-start deterministic block-level stratified search (blocks are never split!)
    for _ in range(400):
        perm = list(active_blocks)
        rng.shuffle(perm)
        cand: dict[tuple[int, int], str] = {}
        for i, b in enumerate(perm):
            if i < n_train:
                cand[b] = "train"
            elif i < n_train + n_val:
                cand[b] = "val"
            else:
                cand[b] = "test"

        split_tiles = Counter()
        split_classes: dict[str, Counter[int]] = {
            "train": Counter(),
            "val": Counter(),
            "test": Counter(),
        }
        for b, sp in cand.items():
            split_tiles[sp] += len(block_to_tiles[b])
            split_classes[sp].update(block_class_counts[b])

        total_t = max(sum(split_tiles.values()), 1)
        ratio_penalty = (
            abs(split_tiles["train"] / total_t - train_ratio)
            + abs(split_tiles["val"] / total_t - val_ratio)
            + abs(split_tiles["test"] / total_t - (1.0 - train_ratio - val_ratio))
        )

        # Reward class representation across all splits (especially test and train)
        coverage_score = 0.0
        for cid, tot in total_class_counts.items():
            if tot >= 3:
                if split_classes["train"][cid] > 0:
                    coverage_score += 2.0
                if split_classes["test"][cid] > 0:
                    coverage_score += 2.0
                if split_classes["val"][cid] > 0:
                    coverage_score += 1.0
                # Penalize heavily skewed class ratios
                tr_frac = split_classes["train"][cid] / tot
                te_frac = split_classes["test"][cid] / tot
                coverage_score -= 1.5 * abs(tr_frac - train_ratio) + 1.5 * abs(
                    te_frac - (1.0 - train_ratio - val_ratio)
                )
            elif tot >= 2:
                if split_classes["train"][cid] > 0 and (
                    split_classes["test"][cid] > 0 or split_classes["val"][cid] > 0
                ):
                    coverage_score += 1.5

        score = coverage_score - 8.0 * ratio_penalty
        if score > best_score:
            best_score = score
            best_assignment = cand

    assert best_assignment is not None
    tile_to_split: dict[str, str] = {}
    for b, sp in best_assignment.items():
        for t in block_to_tiles[b]:
            tile_to_split[t["tile_id"]] = sp

    block_summary = {
        f"({br},{bc})": {
            "split": best_assignment[(br, bc)],
            "num_tiles": len(block_to_tiles[(br, bc)]),
            "num_boxes": int(sum(block_class_counts[(br, bc)].values())),
        }
        for (br, bc) in active_blocks
    }
    return tile_to_split, block_summary


def verify_spatial_disjointness(tiles: list[dict[str, Any]], tile_to_split: dict[str, str]) -> None:
    """Assert strictly zero pixel overlap and zero shared spatial macro-blocks across splits."""
    blocks_by_split: dict[str, set[tuple[int, int]]] = defaultdict(set)
    boxes_by_split: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)

    for t in tiles:
        sp = tile_to_split[t["tile_id"]]
        blocks_by_split[sp].add(tuple(t["spatial_block"]))
        boxes_by_split[sp].append((t["x0"], t["y0"], t["x0"] + t["width"], t["y0"] + t["height"]))

    splits = list(blocks_by_split.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            shared_blocks = blocks_by_split[s1] & blocks_by_split[s2]
            if shared_blocks:
                raise AssertionError(f"Spatial block leakage between {s1} and {s2}: {shared_blocks}")
            for ax1, ay1, ax2, ay2 in boxes_by_split[s1]:
                for bx1, by1, bx2, by2 in boxes_by_split[s2]:
                    if ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1:
                        raise AssertionError(
                            f"Pixel overlap leakage between {s1} {(ax1, ay1, ax2, ay2)} "
                            f"and {s2} {(bx1, by1, bx2, by2)}"
                        )


def build_spatial_splits_and_yolo_dataset(cfg: dict[str, Any]) -> dict[str, Any]:
    """Create leak-free spatial splits, log class imbalance, and export YOLO directory layout."""
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    yolo_dir = resolve_path(cfg, cfg["paths"]["yolo_dataset_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    with open(processed_dir / "tiles_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    tiles = manifest["tiles"]
    H, W = manifest["scene_shape"]
    tile_to_split, block_summary = assign_spatial_blocks(
        tiles=tiles,
        scene_height=H,
        scene_width=W,
        block_rows=int(cfg["splits"]["block_rows"]),
        block_cols=int(cfg["splits"]["block_cols"]),
        train_ratio=float(cfg["splits"]["train_ratio"]),
        val_ratio=float(cfg["splits"]["val_ratio"]),
        seed=int(cfg["project"]["seed"]),
    )
    verify_spatial_disjointness(tiles, tile_to_split)

    # Export clean YOLO dataset structure
    if yolo_dir.exists():
        shutil.rmtree(yolo_dir)
    for sp in ("train", "val", "test"):
        (yolo_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    class_names = {int(k): v for k, v in cfg["classes"].items()}
    split_tile_counts: Counter[str] = Counter()
    split_pos_tiles: Counter[str] = Counter()
    split_class_counts: dict[str, dict[str, int]] = {
        sp: {cname: 0 for cname in class_names.values()} for sp in ("train", "val", "test")
    }

    input_mode = str(cfg.get("training", {}).get("input_mode", "rgb")).lower()
    for t in tiles:
        sp = tile_to_split[t["tile_id"]]
        t["split"] = sp
        split_tile_counts[sp] += 1
        if t["boxes"]:
            split_pos_tiles[sp] += 1

        img_key = "fcc_image_path" if (input_mode == "fcc" and "fcc_image_path" in t) else "image_path"
        src_img = resolve_path(cfg, t[img_key])
        dst_img = yolo_dir / "images" / sp / f"{t['tile_id']}.png"
        shutil.copy2(src_img, dst_img)

        tw, th = float(t["width"]), float(t["height"])
        label_lines: list[str] = []
        for box in t["boxes"]:
            cid = int(box["class_id"])
            cname = class_names[cid]
            split_class_counts[sp][cname] += 1
            x1, y1, x2, y2 = box["bbox"]
            xc = ((x1 + x2) / 2.0) / tw
            yc = ((y1 + y2) / 2.0) / th
            bw = (x2 - x1) / tw
            bh = (y2 - y1) / th
            label_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        lbl_path = yolo_dir / "labels" / sp / f"{t['tile_id']}.txt"
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write("\n".join(label_lines))

    # Write YOLO data.yaml
    data_yaml = {
        "path": str(yolo_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": class_names,
    }
    with open(yolo_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    # Save updated manifest and split report
    with open(processed_dir / "tiles_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    split_report = {
        "spatial_block_grid": [cfg["splits"]["block_rows"], cfg["splits"]["block_cols"]],
        "leakage_verified": True,
        "tiles_per_split": dict(split_tile_counts),
        "positive_tiles_per_split": dict(split_pos_tiles),
        "class_counts_per_split": split_class_counts,
        "blocks": block_summary,
    }
    with open(reports_dir / "spatial_split_report.json", "w", encoding="utf-8") as f:
        json.dump(split_report, f, indent=2)
    return split_report
