"""Cartosat-3 4-band tiling, OSM-to-pixel annotation projection, and NDWI/NDVI caching."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.windows import Window

from src.config import resolve_path
from src.data.audit import map_osm_element_to_class


@dataclass
class SceneObject:
    """Single geo-projected target in Cartosat-3 pixel coordinates."""

    osm_id: int
    class_id: int
    class_name: str
    x1: float
    y1: float
    x2: float
    y2: float
    polygon_xy: list[tuple[float, float]] | None = None


def load_scene_objects(
    cfg: dict[str, Any],
    crs_str: str,
    transform: rasterio.Affine,
    width: int,
    height: int,
    gsd_m: float,
) -> list[SceneObject]:
    """Project OSM elements into Cartosat-3 pixel boxes [x1, y1, x2, y2]."""
    osm_path = resolve_path(cfg, cfg["paths"]["osm_cache"])
    with open(osm_path, "r", encoding="utf-8") as f:
        osm = json.load(f)

    name_to_id = {v: int(k) for k, v in cfg["classes"].items()}
    to_utm = Transformer.from_crs("EPSG:4326", crs_str, always_xy=True)
    inv_t = ~transform

    min_box = float(cfg["tiling"]["min_box_px"])

    objects: list[SceneObject] = []
    for e in osm.get("elements", []):
        pts = []
        if e["type"] == "node":
            pts = [(e["lon"], e["lat"])]
        elif e["type"] == "way" and "geometry" in e:
            pts = [(p["lon"], p["lat"]) for p in e["geometry"]]
        elif e["type"] == "relation" and "members" in e:
            for m in e["members"]:
                for p in m.get("geometry", []):
                    pts.append((p["lon"], p["lat"]))
        if not pts:
            continue

        lons, lats = zip(*pts)
        xs, ys = to_utm.transform(lons, lats)
        cols, rows = inv_t * (np.asarray(xs), np.asarray(ys))
        x1, x2 = float(np.min(cols)), float(np.max(cols))
        y1, y2 = float(np.min(rows)), float(np.max(rows))

        cname, _ = map_osm_element_to_class(
            e.get("tags", {}),
            x2 - x1,
            y2 - y1,
            gsd_m,
        )
        if cname is None or cname not in name_to_id:
            continue

        # Ensure minimum dimensions
        if x2 - x1 < min_box:
            cx = 0.5 * (x1 + x2)
            x1, x2 = cx - min_box / 2.0, cx + min_box / 2.0
        if y2 - y1 < min_box:
            cy = 0.5 * (y1 + y2)
            y1, y2 = cy - min_box / 2.0, cy + min_box / 2.0

        # Keep if center lies inside raster bounds
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        if 0 <= cx < width and 0 <= cy < height:
            poly_xy = (
                [(round(float(c), 2), round(float(r), 2)) for c, r in zip(cols, rows)]
                if len(pts) >= 3
                else None
            )
            objects.append(
                SceneObject(
                    osm_id=int(e["id"]),
                    class_id=name_to_id[cname],
                    class_name=cname,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    polygon_xy=poly_xy,
                )
            )
    return objects


def estimate_osm_raster_shift(
    water_mask_ds: np.ndarray,
    objects: list[SceneObject],
    downsample: int = 4,
    max_shift_px: int = 120,
) -> tuple[float, float, float]:
    """Estimate systematic global (dx, dy) pixel offset between OSM ponds and Cartosat-3 water via 2D FFT."""
    h, w = water_mask_ds.shape
    osm_mask = np.zeros((h, w), dtype=np.float32)
    for obj in objects:
        if obj.polygon_xy and len(obj.polygon_xy) >= 3:
            pts = np.round(np.asarray(obj.polygon_xy, dtype=np.float32) / float(downsample)).astype(np.int32)
            cv2.fillPoly(osm_mask, [pts], 1.0)
        else:
            x1 = max(0, int(round(obj.x1 / downsample)))
            y1 = max(0, int(round(obj.y1 / downsample)))
            x2 = min(w, int(round(obj.x2 / downsample)))
            y2 = min(h, int(round(obj.y2 / downsample)))
            osm_mask[y1:y2, x1:x2] = 1.0

    ref = water_mask_ds.astype(np.float32)
    if float(np.sum(ref)) == 0.0 or float(np.sum(osm_mask)) == 0.0:
        return 0.0, 0.0, 1.0

    cc = np.fft.irfft2(np.fft.rfft2(ref) * np.conj(np.fft.rfft2(osm_mask)), s=(h, w))
    cc_shift = np.fft.fftshift(cc)
    cy, cx = h // 2, w // 2
    ms = min(max(1, int(max_shift_px // downsample)), cy - 1, cx - 1)
    win = cc_shift[cy - ms : cy + ms + 1, cx - ms : cx + ms + 1]
    iy, ix = np.unravel_index(int(np.argmax(win)), win.shape)
    dy_ds = int(iy - ms)
    dx_ds = int(ix - ms)
    zero_ov = max(float(cc_shift[cy, cx]), 1.0)
    best_ov = float(win[iy, ix])
    return float(dx_ds * downsample), float(dy_ds * downsample), round(best_ov / zero_ov, 3)


def apply_shift_to_objects(
    objects: list[SceneObject],
    dx: float,
    dy: float,
    width: int,
    height: int,
) -> list[SceneObject]:
    """Translate projected OSM boxes and polygons by (dx, dy) pixels to match Cartosat-3 raster."""
    shifted: list[SceneObject] = []
    for obj in objects:
        nx1, ny1, nx2, ny2 = obj.x1 + dx, obj.y1 + dy, obj.x2 + dx, obj.y2 + dy
        cx, cy = 0.5 * (nx1 + nx2), 0.5 * (ny1 + ny2)
        if not (0 <= cx < width and 0 <= cy < height):
            continue
        npoly = (
            [(round(px + dx, 2), round(py + dy, 2)) for px, py in obj.polygon_xy]
            if obj.polygon_xy is not None
            else None
        )
        shifted.append(
            SceneObject(
                osm_id=obj.osm_id,
                class_id=obj.class_id,
                class_name=obj.class_name,
                x1=nx1,
                y1=ny1,
                x2=nx2,
                y2=ny2,
                polygon_xy=npoly,
            )
        )
    return shifted


def stretch_band_to_uint8(band: np.ndarray, low: float, high: float) -> np.ndarray:
    """Linearly stretch uint16 DN values using fixed scene-wide percentile bounds."""
    scaled = (band.astype(np.float32) - low) / max(high - low, 1.0)
    return np.clip(scaled * 255.0, 0.0, 255.0).astype(np.uint8)


def build_tiles_and_annotations(cfg: dict[str, Any]) -> dict[str, Any]:
    """Tile the 4-band Cartosat-3 scene into non-overlapping 640x640 RGB PNGs + spectral indices."""
    scene_dir = resolve_path(cfg, cfg["paths"]["raw_scene_dir"])
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    tiles_img_dir = processed_dir / "tiles_rgb"
    tiles_fcc_dir = processed_dir / "tiles_fcc"
    tiles_spec_dir = processed_dir / "tiles_spectral"
    tiles_img_dir.mkdir(parents=True, exist_ok=True)
    tiles_fcc_dir.mkdir(parents=True, exist_ok=True)
    tiles_spec_dir.mkdir(parents=True, exist_ok=True)

    tile_size = int(cfg["tiling"]["tile_size"])
    stride = int(cfg["tiling"]["stride"])
    min_valid_frac = float(cfg["tiling"]["min_valid_fraction"])
    min_box_px = float(cfg["tiling"]["min_box_px"])
    max_box_frac = float(cfg["tiling"]["max_box_fraction"])
    p_low, p_high = cfg["tiling"]["rgb_percentiles"]
    bg_ratio = float(cfg["tiling"]["background_tile_ratio"])
    rng = np.random.default_rng(int(cfg["project"]["seed"]))

    srcs = [rasterio.open(scene_dir / f"BAND{i}.tif") for i in range(1, 5)]
    try:
        H, W = srcs[0].height, srcs[0].width
        crs_str = str(srcs[0].crs)
        transform = srcs[0].transform
        gsd_m = float(srcs[0].res[0])

        # Compute scene-wide 2nd-98th percentile radiometric stretch bounds per band
        stretch_bounds: dict[int, tuple[float, float]] = {}
        for i, src in enumerate(srcs, start=1):
            arr_ds = src.read(1, out_shape=(H // 16, W // 16))
            nz = arr_ds[arr_ds > 0]
            stretch_bounds[i] = (
                float(np.percentile(nz, p_low)),
                float(np.percentile(nz, p_high)),
            )

        scene_objects = load_scene_objects(cfg, crs_str, transform, W, H, gsd_m)

        # Automatic 2D FFT co-registration to remove systematic Cartosat-3 RPC offset vs OSM
        shift_dx, shift_dy, shift_gain = 0.0, 0.0, 1.0
        if cfg["tiling"].get("coregister_osm", True):
            ds = int(cfg["tiling"].get("coregister_downsample", 4))
            max_s = int(cfg["tiling"].get("coregister_max_shift_px", 120))
            dh, dw = H // ds, W // ds
            g_ds = srcs[1].read(1, out_shape=(dh, dw)).astype(np.float32)
            r_ds = srcs[2].read(1, out_shape=(dh, dw)).astype(np.float32)
            n_ds = srcs[3].read(1, out_shape=(dh, dw)).astype(np.float32)
            v_ds = (g_ds > 0) & (r_ds > 0) & (n_ds > 0)
            ndwi_ds = (g_ds - n_ds) / (g_ds + n_ds + 1e-6)
            ndvi_ds = (n_ds - r_ds) / (n_ds + r_ds + 1e-6)
            wcfg = cfg.get("water_audit", {})
            water_ds = v_ds & (ndwi_ds >= float(wcfg.get("ndwi_water_threshold", 0.26))) & (
                ndvi_ds <= float(wcfg.get("ndvi_water_max", 0.18))
            )
            shift_dx, shift_dy, shift_gain = estimate_osm_raster_shift(
                water_ds, scene_objects, downsample=ds, max_shift_px=max_s
            )
            scene_objects = apply_shift_to_objects(scene_objects, shift_dx, shift_dy, W, H)

        # Index candidate non-overlapping grid tiles
        positive_tiles: list[dict[str, Any]] = []
        background_candidates: list[dict[str, Any]] = []

        for row_idx, y0 in enumerate(range(0, H - tile_size + 1, stride)):
            for col_idx, x0 in enumerate(range(0, W - tile_size + 1, stride)):
                win = Window(x0, y0, tile_size, tile_size)
                b1 = srcs[0].read(1, window=win)
                b4 = srcs[3].read(1, window=win)
                valid_frac = float(np.mean((b1 > 0) & (b4 > 0)))
                if valid_frac < min_valid_frac:
                    continue

                # Find objects whose clipped intersection lies cleanly in this tile
                tile_boxes: list[dict[str, Any]] = []
                for obj in scene_objects:
                    ix1 = max(obj.x1, float(x0))
                    iy1 = max(obj.y1, float(y0))
                    ix2 = min(obj.x2, float(x0 + tile_size))
                    iy2 = min(obj.y2, float(y0 + tile_size))
                    iw = ix2 - ix1
                    ih = iy2 - iy1
                    if iw < min_box_px or ih < min_box_px:
                        continue
                    orig_area = max((obj.x2 - obj.x1) * (obj.y2 - obj.y1), 1.0)
                    vis_frac = (iw * ih) / orig_area
                    # Keep object if at least 35% of it is visible in this tile
                    # and it doesn't swallow the entire tile (e.g. huge lake)
                    if vis_frac < 0.35:
                        continue
                    if (iw * ih) / (tile_size * tile_size) > max_box_frac:
                        continue

                    lx1, ly1 = ix1 - x0, iy1 - y0
                    lx2, ly2 = ix2 - x0, iy2 - y0
                    box_entry: dict[str, Any] = {
                        "osm_id": obj.osm_id,
                        "class_id": obj.class_id,
                        "class_name": obj.class_name,
                        "bbox": [round(lx1, 2), round(ly1, 2), round(lx2, 2), round(ly2, 2)],
                    }
                    if obj.polygon_xy is not None:
                        box_entry["polygon"] = [
                            [round(px - x0, 2), round(py - y0, 2)] for px, py in obj.polygon_xy
                        ]
                    tile_boxes.append(box_entry)

                tile_id = f"r{row_idx:02d}_c{col_idx:02d}"
                record = {
                    "tile_id": tile_id,
                    "row_idx": row_idx,
                    "col_idx": col_idx,
                    "x0": x0,
                    "y0": y0,
                    "width": tile_size,
                    "height": tile_size,
                    "valid_fraction": round(valid_frac, 4),
                    "boxes": tile_boxes,
                }
                if tile_boxes:
                    positive_tiles.append(record)
                else:
                    background_candidates.append(record)

        # Deterministically sample hard-negative background tiles
        n_bg = min(len(background_candidates), int(round(len(positive_tiles) * bg_ratio)))
        if n_bg > 0:
            bg_indices = sorted(rng.choice(len(background_candidates), size=n_bg, replace=False))
            selected_bg = [background_candidates[i] for i in bg_indices]
        else:
            selected_bg = []

        selected_tiles = positive_tiles + selected_bg
        selected_tiles.sort(key=lambda r: (r["row_idx"], r["col_idx"]))

        # Render RGB PNGs and compact float16 NDWI/NDVI spectral cubes for selected tiles
        for rec in selected_tiles:
            win = Window(rec["x0"], rec["y0"], tile_size, tile_size)
            b1 = srcs[0].read(1, window=win)  # Blue
            b2 = srcs[1].read(1, window=win)  # Green
            b3 = srcs[2].read(1, window=win)  # Red
            b4 = srcs[3].read(1, window=win)  # NIR

            r_u8 = stretch_band_to_uint8(b3, *stretch_bounds[3])
            g_u8 = stretch_band_to_uint8(b2, *stretch_bounds[2])
            b_u8 = stretch_band_to_uint8(b1, *stretch_bounds[1])
            nir_u8 = stretch_band_to_uint8(b4, *stretch_bounds[4])
            rgb = np.stack([r_u8, g_u8, b_u8], axis=-1)
            fcc = np.stack([nir_u8, r_u8, g_u8], axis=-1)  # Standard ISRO FCC: NIR-Red-Green

            # Save PNGs (OpenCV expects BGR)
            img_path = tiles_img_dir / f"{rec['tile_id']}.png"
            fcc_path = tiles_fcc_dir / f"{rec['tile_id']}.png"
            cv2.imwrite(str(img_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(fcc_path), cv2.cvtColor(fcc, cv2.COLOR_RGB2BGR))

            # Compute normalized spectral indices for physics-based baseline & diagnostics
            g_f = b2.astype(np.float32)
            r_f = b3.astype(np.float32)
            nir_f = b4.astype(np.float32)
            ndwi = (g_f - nir_f) / (g_f + nir_f + 1e-6)
            ndvi = (nir_f - r_f) / (nir_f + r_f + 1e-6)
            # Require all 4 bands > 0 to eliminate swath-edge band-misalignment NDWI artifacts
            valid_mask = (b1 > 0) & (b2 > 0) & (b3 > 0) & (b4 > 0)
            ndwi[~valid_mask] = -1.0
            ndvi[~valid_mask] = -1.0

            spec_path = tiles_spec_dir / f"{rec['tile_id']}.npz"
            np.savez_compressed(
                spec_path,
                ndwi=ndwi.astype(np.float16),
                ndvi=ndvi.astype(np.float16),
                valid_mask=valid_mask,
            )

            rec["image_path"] = str(img_path.relative_to(resolve_path(cfg, ".")))
            rec["fcc_image_path"] = str(fcc_path.relative_to(resolve_path(cfg, ".")))
            rec["spectral_path"] = str(spec_path.relative_to(resolve_path(cfg, ".")))

        manifest = {
            "scene_shape": [H, W],
            "tile_size": tile_size,
            "stride": stride,
            "coregistration_shift_px": {"dx": shift_dx, "dy": shift_dy, "overlap_gain": shift_gain},
            "stretch_bounds": {f"BAND{k}": list(v) for k, v in stretch_bounds.items()},
            "num_positive_tiles": len(positive_tiles),
            "num_background_tiles": len(selected_bg),
            "num_total_tiles": len(selected_tiles),
            "tiles": selected_tiles,
        }
        manifest_path = processed_dir / "tiles_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return manifest
    finally:
        for src in srcs:
            src.close()
