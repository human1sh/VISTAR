# VISTAR Technical Evaluation & Methodological Ablation Report

**System:** VISTAR (*Vision-based Irrigation & Surface Water Target Analysis in Remote Sensing*)  
**Target Class:** Single-class rural water basins (`0: pond`)  
**Sensor & Product:** ISRO **Cartosat-3 MX** (`ProductID=204840441`, `30-Oct-2020`, Vizianagaram, AP; `18,767 × 18,340 px`, `1.1 m` GSD, `EPSG:32644` WGS84 / UTM 44N, 4-band 11-bit `uint16`: B1 Blue, B2 Green, B3 Red, B4 NIR)  
**Lineage:** Foundational EO transfer of `AUTO-GASP` (IIA VSP Fellow) — pairing classical coordinate-aligned segmentation/masking, 2D FFT co-registration, and honest failure diagnostics with a compact off-the-shelf `YOLOv8n` detector (`3.13M` params, `5.5 GFLOPs` at `512 px`).

---

## 1. Methodology & `AUTO-GASP` Alignment

| `AUTO-GASP` / Astronomy Discipline | VISTAR EO Implementation (`src/`) |
| :--- | :--- |
| WCS astrometric projection (`skycoord_to_pixel`) | `pyproj` `EPSG:4326 → EPSG:32644` affine projection (`src/data/audit.py`, `tiling.py`) |
| Multi-band spatial cross-correlation (IUCAA) | Automatic **2D FFT cross-correlation** (`estimate_osm_raster_shift`) removing Cartosat-3's `~56 m` RPC offset vs. OSM |
| `SExtractor` segmentation aperture (`S2.SEGM.fits`) | 4-band valid-swath masking `(b1>0)&(b2>0)&(b3>0)&(b4>0)` + exact OSM polygon rasterization (`cv2.fillPoly`) |
| Classical morphological source extraction | Zero-training `SpectralMorphBaseline` (`NDWI >= 0.26`, `NDVI <= 0.18`, `solidity >= 0.35`, `area >= 600 px`) |
| `MAIN / MODEL / RESIDUAL` diagnostic panels | Held-out test overlays, failure galleries, 2D NDWI–NDVI spectral audit, and PR/threshold calibration curves |

---

## 2. Dataset Audit, 2D FFT Co-Registration & Leak-Free Splits

- **Radiometry & Valid Swath:** `18,767 × 18,340 px`, `74.3%` valid 4-band swath, scene-wide 2nd–98th percentile 11-bit linear stretch, `SunElevation=47.33°`, `SunAzimuth=136.63°`.
- **Systematic Georeferencing Correction:** Visual QC of raw OSM overlays revealed a uniform translation offset between the un-orthorectified Cartosat-3 GeoTIFF and WGS84/OSM. Global 2D FFT cross-correlation measured **`dx = +20 px (+22.0 m East), dy = -48 px (-52.8 m North)`** (`~56 m` total, uniform to `±2 px` across NW/NE/SW/SE quadrants), increasing scene-wide water-mask overlap by **`1.32×`**.
- **Spatial Macro-Block Partitioning:** `251` non-overlapping `640 × 640` tiles (`209` positive + `42` hard-negative background) partitioned across an indivisible `5 × 5` macro-block grid: **`175` train / `39` val / `37` test (`44` held-out test ponds)**. Zero pixel/block leakage is verified by `tests/test_splits.py` (`11/11` `pytest` passing).

![Leak-Free Spatial Block Split](../figures/07_spatial_split_map.png)

---

## 3. Detection Benchmarks & Methodological Ablations (`37` Test Tiles, `44` GT Ponds)

All learned runs use the exact same off-the-shelf `YOLOv8n` architecture (`iou_nms=0.30`) to isolate the impact of **geospatial co-registration** and **EO-safe training choices** (`hsv_h=0, hsv_s=0, hsv_v=0.15, flipud=0.5, mosaic=0.4, close_mosaic=12, 35 epochs, 512 px`):

| Model / Experiment Stage | Co-Reg | Conf | Mean IoU | AP@50 | AP@50:95 | Precision | Recall | F1 | Scene F1 | TP / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spectral-Morph Baseline** *(un-aligned)* | No | 0.250 | 0.6613 | 0.0341 | 0.0143 | 0.0412 | 0.1481 | 0.0645 | 0.8788 | 8 / 186 / 46 |
| **YOLOv8n — FCC `416px` 20ep** *(un-aligned)* | No | 0.425 | 0.7108 | 0.1058 | 0.0381 | 0.3529 | 0.1111 | 0.1690 | 0.5652 | 6 / 11 / 48 |
| **Spectral-Morph Baseline** *(co-registered)* | **Yes** | 0.250 | **0.7596** | 0.2360 | 0.1137 | 0.1078 | 0.5682 | 0.1812 | 0.9254 | 25 / 207 / 19 |
| **YOLOv8n — FCC `416px` 20ep** *(co-registered)* | **Yes** | 0.250 | 0.7484 | 0.2561 | 0.1243 | 0.2778 | 0.3409 | 0.3061 | 0.8667 | 15 / 39 / 29 |
| **YOLOv8n — FCC `512px` 35ep EO-Aug (`conf=0.250`)** | **Yes** | 0.250 | 0.7397 | **0.3834** | **0.1569** | **0.4706** | 0.3636 | 0.4103 | 0.7692 | 16 / **18** / 28 |
| **YOLOv8n — FCC `512px` 35ep EO-Aug (`conf=0.075` val-cal)** | **Yes** | 0.075 | 0.6930 | **0.3834** | **0.1569** | 0.3750 | **0.6818** | **0.4839** | **0.9394** | **30** / 50 / **14** |

- **Ablation 1 (Co-Registration):** Removing the `56 m` RPC offset boosted Baseline `AP@50` **6.9×** (`0.0341 → 0.2360`) and `YOLOv8n` `AP@50` **2.4×** (`0.1058 → 0.2561`) and `AP@50:95` **3.3×** (`0.0381 → 0.1243`).
- **Ablation 2 (EO-Safe Augmentation & Resolution):** Disabling hue/saturation jitter on FCC NIR channels, enabling nadir vertical flips (`flipud=0.5`), dialing back mosaic (`0.4`, `close_mosaic=12`), and training at `512 px` for `35` epochs pushed `AP@50` to **`0.3834`** (**1.62×** over baseline), `F1` to **`0.4839`** (**2.67×** over baseline), and `Recall` to **`68.2%` (`30/44`)** while cutting false alarms **4.1×** (`207 → 50`).
- **Weak-Label Ceiling:** Visual QC (`r04_c23`) confirms multiple "FP" detections are real unmapped ponds absent from OpenStreetMap, indicating true precision exceeds weak-label precision.

![Precision-Recall & Validation Threshold Calibration](../figures/08_pr_and_threshold_curves.png)

| Held-Out Prediction Overlays | Honest Failure-Mode Diagnostic Gallery |
| :---: | :---: |
| ![Prediction Overlays](../figures/09_prediction_overlays.png) | ![Failure Gallery](../figures/10_failure_gallery.png) |

---

## 4. Co-Registered Polygon-Exact Hydrological Audit (`30-Oct-2020`, `281` Ponds)

Intersecting calibrated open-water masks (`NDWI >= 0.26` & `NDVI <= 0.18`) with **co-registered exact OSM polygon apertures** (`cv2.fillPoly`) eliminated `+1,103 ha` of spurious rectangular bounding-box farmland inflation (`1,777 ha → 673.9 ha`) and **41 false dry-pond flags** caused by the pre-registration shift:

| Basin Size Tier | Unique Ponds | Polygon Area (ha) | Active Water (ha) | Utilization (%) | Median Fill (%) | Active (`>=40%`) | Partial (`15–40%`) | Dry / Overgrown (`<15%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Small Ponds (`< 1 ha`)** | 98 | 50.89 | 34.00 | 66.8% | 72.0% | 82 (83.7%) | 8 (8.2%) | **8 (8.2%)** |
| **Large Tanks (`>= 1 ha`)** | 183 | 622.97 | 460.70 | 74.0% | 75.7% | 162 (88.5%) | 14 (7.7%) | **7 (3.8%)** |
| **District Swath Total** | **281** | **673.87** | **494.70** | **73.4%** | — | **244 (86.8%)** | **22 (7.8%)** | **15 (5.3%)** |

### NDWI Threshold Sensitivity (`0.26 ± 0.02`, `NDVI <= 0.18`)

| NDWI Cutoff | Active Open Water (ha) | Overall Utilization (%) | Active Filled (`>=40%`) | Critical Dry / Overgrown (`<15%`) |
| :---: | :---: | :---: | :---: | :---: |
| `0.24` *(lenient)* | 513.62 | 76.2% | 252 | 14 (5.0%) |
| **`0.26` *(nominal)*** | **494.70** | **73.4%** | **244** | **15 (5.3%)** |
| `0.28` *(strict)* | 474.30 | 70.4% | 235 | 17 (6.0%) |

![2D Spectral Signature Audit (NDWI vs NDVI)](../figures/12_spectral_signature_audit.png)

![Spatial Health Map of 281 Ponds](../figures/14_pond_spatial_health_map.png)

---

## 5. Apples-to-Apples ONNX Runtime CPU Deployment Benchmark

Benchmarked **end-to-end** (preprocess + forward + NMS) on `Intel Core i5-1035G1 CPU` (`imgsz=512`, `opset=17`, `5` warmup + `30` timed runs, full `37`-tile spatial test evaluation):

| Runtime / Precision | Size (MB) | E2E Mean (ms) | E2E p95 (ms) | E2E FPS | Raw Forward (ms) | Test AP@50 | AP@50 Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** (`.pt`) | 6.19 | **48.05** | 65.06 | **20.81** | — | 0.3834 | baseline |
| **ONNX Runtime FP32** | 12.10 | 53.51 | **62.71** | 18.69 | 49.75 | **0.3834** | **0.0000** |
| **ONNX Runtime INT8** *(auto-discarded)* | — | 61.56 | 66.66 | 16.24 | 57.62 | 0.3607 | -0.0227 *(> 0.02 gate)* |

![Apples-to-Apples ONNX CPU Benchmark](../figures/11_onnx_latency_benchmark.png)

---

## 6. Honest Limitations & Next Engineering Steps

1. **Single-Scene Generalization Envelope:** Training on `175` tiles from one `20 km × 20 km` post-monsoon Cartosat-3 pass restricts cross-season and cross-region transfer; multi-scene Bhuvan curation across dry/wet seasons is required for state-wide deployment.
2. **Weak-Supervision Completeness:** OpenStreetMap omits several smaller rural tanks (`r04_c23`), creating a ceiling on measured precision and motivating human-in-the-loop curation or cadastral GIS integration.
3. **Pretrained RGB Priors on FCC Imagery:** Off-the-shelf COCO-pretrained `YOLOv8n` weights still originate from natural RGB imagery; EO-pretrained backbones or custom multi-band architectures (pursued in follow-on repositories `GEOSAR` and `LUMEN`) represent the next step beyond this foundational baseline.
