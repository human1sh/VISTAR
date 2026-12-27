# VISTAR — Vision-based Irrigation & Surface Water Target Analysis in Remote Sensing

[![CI](https://github.com/human1sh/VISTAR/actions/workflows/ci.yml/badge.svg)](https://github.com/human1sh/VISTAR/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/) [![Case Study](https://img.shields.io/badge/Case%20Study-human1sh.github.io-d4953a.svg)](https://human1sh.github.io/projects/vistar/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-FP32%20%2B%20Guardrails-005ced.svg)](https://onnxruntime.ai/)
[![Tests](https://img.shields.io/badge/pytest-41%20passed-brightgreen.svg)](tests/)
[![Version](https://img.shields.io/badge/release-v2.2.0-023e8a.svg)](CITATION.cff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**VISTAR v2.2** is an end-to-end Earth Observation (EO) computer vision, multi-sensor fusion, and applied Geospatial Foundation Model (GeoFM) pipeline built on **100% free sovereign ISRO satellite data** (`ResourceSat-2A LISS-3` 24 m + `LISS-4` 5 m + `EOS-04 MRS` 18 m C-band SAR + `CartoDEM` 30 m) across **5 contrasting Indian biomes** (`1,053` chips, 5-class LULC + monsoon water), anchored to our preserved **`Cartosat-3 MX` (`1.1 m`) Reference Geometric-QA Case Study** (`56 m` RPC registration fix over Vizianagaram).

- **Plain-Language Stakeholder Report:** [outputs/reports/REPORT_SIMPLE.md](outputs/reports/REPORT_SIMPLE.md) *(for district planners, MGNREGA / Mission Amrit Sarovar teams)*
- **Technical EO & Ablation Report:** [outputs/reports/REPORT_TECHNICAL.md](outputs/reports/REPORT_TECHNICAL.md) *(for remote-sensing & applied ML reviewers)*

---

## Research Summary

| | |
|---|---|
| **Primary Pipeline (`v2.2`, Free ISRO)** | Can a wavelength-conditioned GeoFM (`DOFA + LoRA`) with multi-layer ViT taps & gated `CartoDEM` transfer zero-shot across **5 unseen Indian biomes** (`1,053` `LISS-3 + EOS-04 + CartoDEM` chips), survive **100% monsoon cloud blackout**, and transfer zero-shot onto **3-band `5.0 m` `LISS-4`** (no SWIR)? |
| **Headline `v2.2` Results** | Across 5-fold Leave-One-City-Out (`LOCO`, `≥135 km` separation, `leakage_verified=true`): **zero-shot cross-sensor `5.0 m` 3-band Bengaluru `LISS-4`** jumps to **`mIoU 0.3947` (`DOFA Probe`, `ECE 0.0764`)** and **`0.3804` (`DOFA + LoRA`, urban water `IoU 0.749`, `builtup 0.270`, `cropland 0.456`)** — where fixed-channel `U-Net`/`RF` cannot run. Under **100% monsoon cloud blackout (`m_opt == 0`)**, all neural models retain **`0.293–0.302` LULC mIoU** and **`0.344–0.358` occluded water IoU**. Symmetric modality dropout + dynamic 2/4/6-ch training cured `liss3_only` (`0.0535 → 0.2694`, `5×` gain) and lifted 9-ch `FusionUNet` to **`0.3083` 5-city LOCO mIoU (`+4.57 pts`, `0.3495` on Bengaluru beating `RF`)**. |
| **Honest `v2.2` Findings** | On clear-sky `24 m` optical bands, tabular `RandomForest` (`mIoU 0.3271`, `0.3261` at 10% labels) still edges out neural models overall (`FusionUNet 0.3083`, `DOFA + LoRA 0.2881` best calibration `ECE 0.1220`, `DOFA Probe 0.2726`), though `RF` collapses on Bengaluru water (`0.071` IoU vs `0.377–0.426` neural) and cannot execute on 3-band `5 m LISS-4`. Inverse-frequency class weighting boosted Bengaluru/Jaipur/Vizianagaram sharply while softening arid Anantapur (`0.2227` vs `0.3210` unweighted). |
| **Reference Case Study (`Cartosat-3`)** | 2D FFT cross-correlation fixes a `56 m` RPC geolocation shift (`AP@50 0.1058 → 0.3834`, `3.6×`, 95% CI `[0.2588–0.5497]`; `14/18` unmatched boxes contain `≥25%` real unmapped water, lifting adjusted precision `0.4706 → 0.8824`); `ONNX FP32` sustains `555.7 km²/min` on CPU (`281` audited ponds). |
| **Reproduce** | `pytest -q` (`41/41` offline CPU tests, zero raw data needed); `python scripts/build_v21_geofm_dataset.py --include-liss4`; Colab T4 notebook [notebooks/vistar_v21_dofa_colab_t4.ipynb](notebooks/vistar_v21_dofa_colab_t4.ipynb). |

---

## 0. Primary Pipeline (`VISTAR v2.2`): 5-City Free ISRO Multi-Sensor GeoFM (`DOFA + LoRA`) & Zero-Shot `LISS-4`

Every benchmark number below traces directly to tracked JSON artifacts ([outputs/reports/vistar_v21_dataset_qa.json](outputs/reports/vistar_v21_dataset_qa.json) and [outputs/reports/dofa_geofm_eval.json](outputs/reports/dofa_geofm_eval.json)) built from **100% free ISRO Bhoonidhi archives** (`ResourceSat-2A LISS-3` 24 m + `EOS-04 MRS` 18 m C-band SAR calibrated from `product.xml` `K_dB = 67.14` + `CartoDEM` 30 m elevation/slope) aligned to independent 10 m **ESA WorldCover 2021** 5-class macro-LULC (`Tree/Parks`, `Shrub/Grass/Barren`, `Cropland`, `Built-up`, `Water/Wetland`).

### 0a. Leak-Free 5-Biome Indian Dataset & Sensor-Physics QA (`1,053` Chips + `120` `LISS-4` Chips)
- **Strict Geographic `5-Fold LOCO` (`src/data/geofm_dataset.py`):** Non-overlapping `224×224` (`5.38 km × 5.38 km`) chips across 5 contrasting agro-climatic zones (`min_intercity_km = 135.1 km`, indivisible `3×3` intra-city UTM `train`/`val` blocks, strictly nested `10% ⊆ 50% ⊆ 100%` label subsets, 8 automated leakage assertions in `verify_loco_splits`).
- **Sensor-Physics QA Caught on Real Scenes:** Replaced per-chip percentile stretching with fixed physical scaling + train-fold-only channel z-scoring (`fit_channel_stats`), masked CartoDEM coastal voids (`-498 m` in Vizianagaram) while preserving Patna's real `-12 m` EGM96 ellipsoidal terrain, rejected `14` saturated EOS-04 urban corner-reflector chips (`> +25 dB`), and screened Bhoonidhi thumbnails to swap a `97.2%` cloud-covered Bengaluru `LISS-4` pass for clear-sky `RAF09FEB2025` (`0.03%` cloud, `5.0 m` GSD).

| Biome / City (CRS) | Chips (`224×224`) | Tree/Parks | Vacant/Shrub/Barren | Cropland | Built-Up | Water/Wetland |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Anantapur** (`EPSG:32644`, semi-arid Deccan) | `220` | `4.7%` | `30.6%` | `60.9%` | `2.1%` | `1.7%` |
| **Bengaluru** (`EPSG:32643`, Southern metro) | `189` | `31.7%` | `35.4%` | `27.6%` | `4.6%` | `0.7%` |
| **Jaipur** (`EPSG:32643`, arid Rajasthan) | `336` | `2.0%` | `21.1%` | `71.4%` | `4.7%` | `0.8%` |
| **Patna** (`EPSG:32645`, Indo-Gangetic plain) | `169` | `9.3%` | `3.9%` | `78.3%` | `4.4%` | `4.1%` |
| **Vizianagaram** (`EPSG:32644`, humid coastal) | `139` | `34.2%` | `10.4%` | `51.6%` | `2.4%` | `1.4%` |
| **Bengaluru `LISS-4`** (`5.0 m`, 3-band zero-shot) | `120` | `21.7%` | `37.8%` | `36.7%` | `2.5%` | `1.3%` |

### 0b. 5-City Zero-Shot LOCO Comparison (`v2.2`: Balanced CE+Dice, Multi-Layer ViT Taps, D4+Multi-Scale Aug, FP16 AMP)
Pure-PyTorch `DOFASegmenter` (`src/models/dofa_geofm.py`, 100% key parity with official `earthflow/DOFA` `DOFA_ViT_base_e100.pth`, `blocks [2, 5, 8, 11]` multi-layer taps, learned sigmoid-gated `CartoDEM` fusion, `18` epochs FP16 AMP on Colab T4 with symmetric modality dropout & 2/4/6-ch dynamic wavelength training):

| Model | Anantapur | Bengaluru | Jaipur | Patna | Vizianagaram | **Mean `mIoU`** | **Mean `mF1`** | **Mean `ECE`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `RandomForest` (9-ch, balanced) | `0.2550` | `0.3263` | `0.2877` | `0.3808` | `0.3856` | **`0.3271`** | **`0.4598`** | `0.1246` |
| **`FusionUNet` (9-ch, `<150K` edge)** | `0.2390` | **`0.3495`** | `0.2403` | **`0.3661`** | `0.3466` | **`0.3083`** | **`0.4398`** | `0.1418` |
| `DOFA` Frozen Probe (`3.1%` trainable) | `0.1916` | `0.3303` | `0.2458` | `0.2675` | `0.3281` | `0.2726` | `0.4016` | `0.1378` |
| **`DOFA + LoRA r=8` (`3.5%` trainable)** | `0.2227` | **`0.3384`** | **`0.2630`** | `0.2907` | `0.3256` | `0.2881` | `0.4199` | **`0.1220`** |

### 0c. Monsoon Cloud Blackout, Modality Ablation, Label Efficiency & Zero-Shot `5.0 m` `LISS-4`
- **Zero-Shot Cross-Sensor Transfer (`24 m` 4-band `LISS-3` → `5.0 m` 3-band Bengaluru `LISS-4`, NO SWIR, unseen city & unseen sensor):**
  - **`DOFA Frozen Probe`:** **`mIoU = 0.3947`** (`mF1 = 0.5323`, chip 95% CI `[0.2488, 0.2743]`, **`ECE = 0.0764`**, **`water_wetland = 0.741`**, `cropland = 0.468`, `scrub/barren = 0.405`, `builtup = 0.250`, `tree = 0.108` rescued from `0.000`).
  - **`DOFA + LoRA`:** **`mIoU = 0.3804`** (`mF1 = 0.5125`, **`water_wetland = 0.749`**, `cropland = 0.456`, `builtup = 0.270`, `tree = 0.067`) — while fixed-channel `FusionUNet` and `RandomForest` cannot execute on 3-band `LISS-4` without retraining.
- **100% Monsoon Cloud Blackout (`m_opt == 0`, strictly occluded pixels across all 5 cities):**
  - **`DOFA + LoRA`:** **`0.2926` LULC mIoU** (`101.6%` of clear sky!) & **`0.3440` occluded WorldCover water IoU** (`0.1740` MNDWI water).
  - **`FusionUNet` (edge model):** **`0.3025` LULC mIoU** & **`0.3579` occluded WorldCover water IoU** (`0.1661` MNDWI).
  - **`DOFA Frozen Probe`:** **`0.2674` LULC mIoU** & **`0.3498` occluded WorldCover water IoU** (**`0.1788` MNDWI**, #1).
- **Modality Ablation (`DOFA + LoRA` — symmetric dropout eliminated the `v2.1` `liss3_only` collapse `0.0535 → 0.2694`, `5×` gain):**
  - `liss3_only`: `0.2694` · `eos04_only`: `0.2636` · `liss3_eos04`: `0.2625` · **`liss3_eos04_dem`: `0.2881`** (`+2.56 pts` from gated `CartoDEM`).
- **Label Efficiency (`10% / 50% / 100%` chips):** `RF` `0.326 / 0.316 / 0.327` · `FusionUNet` **`0.289 / 0.293 / 0.308`** *(jumped `+12.7 pts` at `10%` via D4/multiscale aug + balanced loss!)* · `DOFA Probe` `0.229 / 0.283 / 0.273` · `DOFA + LoRA` `0.201 / 0.299 / 0.288` *(peaks at `50%` labels among all neural models!)*.

| 5-City LOCO mIoU (95% CI) & Calibration ECE | Label Efficiency & Monsoon Cloud Continuity |
| :---: | :---: |
| ![VISTAR v2.2 LOCO & Calibration](outputs/figures/22_dofa_loco_lulc.png) | ![VISTAR v2.2 Cloud & Label Ablations](outputs/figures/23_dofa_cloud_and_label_ablation.png) |

![Qualitative 24m Clear vs 100% Cloud & 5m LISS-4 Zero-Shot](outputs/figures/24_dofa_qualitative_and_liss4.png)

```bash
# 1. Run all 41 offline CPU unit tests (zero raw satellite data required)
pytest -q

# 2. Stream ESA WorldCover 10 m COGs & build the leak-free 5-city + LISS-4 chip dataset
python scripts/fetch_worldcover_cog.py --cities anantapur bengaluru vizianagaram patna jaipur
python scripts/build_v21_geofm_dataset.py --include-liss4

# 3. Run full v2.2 DOFA + LoRA LOCO benchmark on GPU (see notebooks/vistar_v21_dofa_colab_t4.ipynb)
python scripts/run_v21_geofm_benchmark.py --device cuda --dofa-preset vit_base --dofa-ckpt weights/DOFA_ViT_base_e100.pth --epochs 18 --batch-size 16
```

---

## Reference Case Study (`v1.0/v2.0`): `Cartosat-3 MX` (`1.1 m`) Geometric QA & Pond Audit

> **Note on data access:** Sub-5 m `Cartosat-3 MX` imagery is priced/restricted for non-government users on Bhoonidhi; the sections below preserve our complete `1.1 m` Vizianagaram geometric-registration (`56 m` RPC fix), ONNX CPU deployment, and 281-basin audit case study alongside the 100% free ISRO pipeline above.

---

## Motivation & Conceptual Lineage (`AUTO-GASP` → `VISTAR`)

In semi-arid rural India, public watershed programs (**MGNREGA**, **Mission Amrit Sarovar**) maintain thousands of village ponds and irrigation tanks, yet static land registries do not show which basins actually hold open water after the monsoon versus which are dry, silted, or overgrown.

Positioned as my **first end-to-end Earth Observation ML repository**, VISTAR intentionally keeps the learned detector simple (off-the-shelf `YOLOv8n`) while transferring the measurement discipline of my optical astronomy work into sovereign ISRO satellite data:

| Prior Astronomy / SciML Work | Core Discipline | How It Transfers to VISTAR |
| :--- | :--- | :--- |
| **`AUTO-GASP`** *(IIA VSP Fellow)* | WCS-aligned masking, `SExtractor` segmentation apertures, classical morphological baselines, and residual/failure QC | `EPSG:32644` projection, 4-band valid-swath masking, exact OSM polygon apertures (`cv2.fillPoly`), calibrated NDWI/NDVI morphological baseline, and GT-vs-prediction & failure galleries |
| **`create_UVIT_PSF` & IUCAA Thesis** | Optical radiometry, multi-band spatial cross-correlation, and resolution-limit awareness | Scene-wide 2nd–98th percentile 11-bit stretch, **2D FFT cross-correlation** to remove Cartosat-3's `~56 m` RPC offset vs. OSM, and EO-safe augmentations preserving NIR physics |
| **`Gray Immunity`** *(J. Biosci., 2024)* | Statistical rigor & reproducible software hygiene | Strictly disjoint `5 × 5` spatial macro-block splits (`pytest`-verified zero overlap), leak-free validation threshold calibration, and NDWI `±0.02` sensitivity error bars |

---

## 1. Sovereign Cartosat-3 MX Dataset, Co-Registration & Leak-Free Splits

- **Sensor / Scene:** `CARTOSAT-3 MX` (`ProductID=204840441`, `30-Oct-2020`, Vizianagaram, AP — `18.0818° N, 83.3651° E`)
- **Geometry & Radiometry:** `18,767 × 18,340 px`, `1.1 m` GSD (`~20 km × 20 km`), `EPSG:32644` (WGS84 / UTM 44N), 11-bit `uint16` across 4 bands (`B1` Blue, `B2` Green, `B3` Red, `B4` NIR; `74.3%` valid 4-band swath).
- **2D FFT OSM-to-Cartosat-3 Co-Registration (`src/data/tiling.py`):** Raw un-orthorectified Cartosat-3 scenes exhibit a systematic geolocation bias relative to WGS84/OSM. Automatic 2D FFT cross-correlation between OSM water polygons (`298` basins) and Cartosat-3's NDWI water mask recovered a uniform global shift of **`dx = +20 px (+22.0 m East), dy = -48 px (-52.8 m North)`** (`~56 m` total, uniform to `±2 px` across all four quadrants), boosting water-mask overlap by **`1.32×`** and snapping polygon boundaries onto physical shorelines.
- **Leak-Free Spatial Macro-Blocks (`src/data/splits.py`):** `251` non-overlapping `640 × 640` tiles (`209` positive + `42` hard-negative background) partitioned across an indivisible **`5 × 5` spatial macro-block grid** (`175` train / `39` val / `37` test with `44` held-out test ponds). Zero pixel or block overlap is enforced by `tests/test_splits.py`.

| True-Color RGB (`B3–B2–B1`) | Standard FCC (`B4–B3–B2`) | Hydro–Veg–Albedo (`[R, NDVI, NDWI]`) |
| :---: | :---: | :---: |
| ![Cartosat-3 RGB](outputs/figures/02_cartosat3_rgb.jpg) | ![Cartosat-3 FCC](outputs/figures/03_cartosat3_fcc.jpg) | ![Hydro-Veg-Albedo](outputs/figures/04_cartosat3_hydro_veg_albedo.jpg) |

![Leak-Free Spatial Split Map](outputs/figures/07_spatial_split_map.png)

---

## 2. Pond Detection Benchmarks & Diagnostic Progression (`37` Test Tiles, `44` Ponds)

Comparing our zero-training 4-band classical baseline against off-the-shelf `YOLOv8n` (`3.13M` params, `5.5 GFLOPs` at `512 px`, `iou_nms=0.30`) trained on **FCC (`NIR–Red–Green`)** tiles with **EO-safe augmentations** (`hsv_h=0, hsv_s=0, hsv_v=0.15, flipud=0.5, mosaic=0.4, close_mosaic=12, 35 epochs`):

| Model / Experiment Stage | Co-Reg | Conf | Mean IoU | AP@50 | AP@50:95 | Precision | Recall | F1 | Scene F1 | TP / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spectral-Morph Baseline** *(4-band NDWI/NDVI)* | Yes | 0.250 | **0.7596** | 0.2360 | 0.1137 | 0.1078 | 0.5682 | 0.1812 | 0.9254 | 25 / 207 / 19 |
| **YOLOv8n — FCC `416px` 20ep** *(un-aligned)* | No | 0.425 | 0.7108 | 0.1058 | 0.0381 | 0.3529 | 0.1111 | 0.1690 | 0.5652 | 6 / 11 / 48 |
| **YOLOv8n — FCC `416px` 20ep** *(co-registered)* | Yes | 0.250 | 0.7484 | 0.2561 | 0.1243 | 0.2778 | 0.3409 | 0.3061 | 0.8667 | 15 / 39 / 29 |
| **YOLOv8n — FCC `512px` 35ep EO-Aug** *(default)* | Yes | 0.250 | 0.7397 | **0.3834** | **0.1569** | **0.4706** | 0.3636 | 0.4103 | 0.7692 | 16 / **18** / 28 |
| **YOLOv8n — FCC `512px` 35ep EO-Aug** *(val-cal)* | Yes | 0.075 | 0.6930 | **0.3834** | **0.1569** | 0.3750 | **0.6818** | **0.4839** | **0.9394** | **30** / 50 / **14** |

> **Key takeaway:** Without changing model architecture, diagnosing the `56 m` RPC shift and disabling hue/saturation distortion on NIR bands raised `AP@50` **3.6×** (`0.1058 → 0.3834`, 95% tile-cluster bootstrap CI **`[0.2588–0.5497]`**), outperforming the classical spectral baseline by **1.62× on `AP@50`** and **2.67× on `F1`** while cutting false alarms **4.1×** (`207 → 50`).

### 2b. 95% Tile-Cluster Bootstrap CIs & Spectral Audit of "False Positives" (`scripts/polish_vistar_stats.py`)

Evaluating every unmatched prediction box against the 4-band open-water mask (`NDWI >= 0.26` & `NDVI <= 0.18`) confirms that most "false positives" are **real unmapped ponds missing from OpenStreetMap** — turning raw detection scores into a transparent label-noise diagnostic:

| Operating Point | `AP@50` [95% CI] | `Precision` [95% CI] | `Recall` [95% CI] | `F1` [95% CI] | FPs w/ ≥25% Real Water | Adjusted Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`conf = 0.250`** *(default)* | **0.3834** `[0.259–0.550]` | `0.4706` `[0.297–0.656]` | `0.3636` `[0.209–0.511]` | `0.4103` `[0.254–0.539]` | **14 / 18 (`77.8%`)** | **`0.8824`** |

### 2c. 4-State GIS Inventory Reconciliation (`scripts/build_inventory_reconciliation.py` → `outputs/reports/inventory_reconciliation.json`)
Reconciles `281` existing OSM pond polygons against `Cartosat-3` `NDWI/NDVI` observations plus unmatched `YOLOv8n` detections (`≥25%` real open water):

| Reconciliation State | Count | Action for Asset Manager |
| :--- | :---: | :--- |
| **Verified Active (`fill ≥ 40%`)** | **`244`** | Confirm active status in registry |
| **Partial / Seasonal Update (`15–40%`)** | **`22`** | Review shoreline/seasonal geometry |
| **Dry / Missing (`fill < 15%`)** | **`14`** | Dispatch field investigation (siltation / encroachment) |
| **Unobserved (swath edge)** | **`1`** | Queue next pass |
| **New Unmapped Asset Candidates (`conf=0.25` / `0.075`)** | **`14` / `41`** | Add verified water bodies missing from OSM |
| **`conf = 0.075`** *(val-cal)* | **0.3834** `[0.259–0.550]` | `0.3750` `[0.286–0.474]` | `0.6818` `[0.548–0.816]` | `0.4839` `[0.382–0.583]` | **41 / 50 (`82.0%`)** | **`0.8875`** |

![Bootstrap CIs & Spectral FP Audit](outputs/figures/17_vistar_bootstrap_and_fp_audit.png)

![Precision-Recall & Validation Threshold Calibration](outputs/figures/08_pr_and_threshold_curves.png)

| Held-Out Prediction Overlays | Honest Failure-Mode Gallery |
| :---: | :---: |
| ![Prediction Overlays](outputs/figures/09_prediction_overlays.png) | ![Failure Gallery](outputs/figures/10_failure_gallery.png) |

---

## 3. ONNX Runtime CPU Deployment & Accuracy Guardrail

Benchmarked **end-to-end** (preprocess + forward + NMS) on `Intel Core i5-1035G1 CPU` (`imgsz=512`, `opset=17`, `5` warmup + `30` timed runs, full `37`-tile spatial test evaluation):

| Runtime / Precision | Size (MB) | E2E Mean (ms) | E2E p95 (ms) | E2E FPS | Raw Forward (ms) | Test AP@50 | AP@50 Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** (`.pt`) | 6.19 | **48.05** | 65.06 | **20.81** | — | 0.3834 | baseline |
| **ONNX Runtime FP32** | 12.10 | 53.51 | **62.71** | 18.69 | 49.75 | **0.3834** | **0.0000** |
| **ONNX Runtime INT8** *(auto-rejected)* | — | 61.56 | 66.66 | 16.24 | 57.62 | 0.3607 | -0.0227 *(> 0.02 gate)* |

- **CPU Unit Economics (`0.4956 km²/tile` @ `1.1 m`):** `ONNX FP32` sustains **`18.69 tiles/s` (`555.7 km²/min`)** — sweeping all `251` dataset tiles in **`13.4 s`** and a full **`400 km²` Cartosat-3 swath in `43.2 s`** on a laptop CPU. Dynamic INT8 is intentionally **auto-rejected** by the `0.02` AP@50 drift guardrail (`-0.0227`).

![ONNX CPU Latency & Footprint Benchmark](outputs/figures/11_onnx_latency_benchmark.png)

---

## 4. Co-Registered Polygon-Exact Water-Asset Audit (`281` Ponds, `30-Oct-2020`)

Intersecting calibrated 4-band open-water masks (`NDWI >= 0.26` & `NDVI <= 0.18`, anchored against scene land median `NDWI = 0.126`) with **co-registered exact OSM polygon apertures (`cv2.fillPoly`)**:

| Basin Size Tier | Unique Ponds | Polygon Area (ha) | Active Water (ha) | Utilization (%) | Median Fill (%) | Active (`>=40%`) | Partial (`15–40%`) | Dry / Overgrown (`<15%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Small Ponds (`< 1 ha`)** | 98 | 50.89 | 34.00 | 66.8% | 72.0% | 82 (83.7%) | 8 (8.2%) | **8 (8.2%)** |
| **Large Tanks (`>= 1 ha`)** | 183 | 622.97 | 460.70 | 74.0% | 75.7% | 162 (88.5%) | 14 (7.7%) | **7 (3.8%)** |
| **District Swath Total** | **281** | **673.87** | **494.70** | **73.4%** | — | **244 (86.8%)** | **22 (7.8%)** | **15 (5.3%)** |

- **Physical Robustness (`NDWI = 0.26 ± 0.02`):** Perturbing the NDWI threshold across `{0.24, 0.26, 0.28}` keeps overall utilization tightly bounded at **`73.4% ± 3.0%`** (`76.2% / 73.4% / 70.4%`) and critical dry/overgrown counts at `14 / 15 / 17`.
- **95% Pond-Level Bootstrap CIs (`B = 10,000`, `n = 281`):** Overall utilization **`73.41% [69.90–76.84%]`**, active (`≥40%`) **`86.83% [82.92–90.75%]`**, dry/overgrown (`<15%`) **`5.34% [2.85–8.19%]`**.

![Spectral Signature Audit](outputs/figures/12_spectral_signature_audit.png)

![Geo-Economic Water-Asset Utilization Audit](outputs/figures/13_water_asset_audit.png)

![Spatial Health Map of 281 Ponds](outputs/figures/14_pond_spatial_health_map.png)

| Top 10 Critical (Dry / Overgrown) Ponds | Top 10 Healthiest Active Ponds (`96.6%–100%` Full) |
| :---: | :---: |
| ![Top 10 Vulnerable Ponds](outputs/figures/15_top10_vulnerable_ponds.png) | ![Top 10 Best Ponds](outputs/figures/16_top10_best_ponds.png) |

---

## 5. Repository Structure & Quickstart

```text
VISTAR/
├── .github/workflows/ci.yml      # GitHub Actions CI (pytest on Python 3.11)
├── configs/default.yaml          # Reproducible tiling, FFT co-reg, split, training & ONNX config
├── src/
│   ├── config.py                 # YAML config loader & path resolver
│   ├── data/
│   │   ├── audit.py              # Cartosat-3 4-band radiometry & OSM pond audit
│   │   ├── tiling.py             # 2D FFT co-registration, RGB/FCC tiling & NDWI/NDVI cache
│   │   └── splits.py             # Leak-free 5x5 spatial macro-block splitter & YOLO export
│   ├── models/
│   │   ├── spectral_baseline.py  # Classical 4-band NDWI/NDVI + morphology baseline
│   │   └── detector.py           # Off-the-shelf YOLOv8n trainer & predictor (EO-safe aug)
│   ├── eval/
│   │   ├── metrics.py            # IoU, AP@50, AP@50:95, F1, PR curves & val threshold sweep
│   │   └── water_audit.py        # Polygon-exact water utilization audit & NDWI sensitivity
│   ├── deploy/onnx_bench.py      # ONNX FP32/INT8 export, e2e CPU benchmark & drift guardrail
│   └── viz/diagnostics.py        # Numbered diagnostic figures (01-16)
├── tests/                        # 11 self-contained pytest unit tests
├── outputs/
│   ├── figures/                  # 16 chronological diagnostic figures (01_..16_)
│   └── reports/                  # REPORT_SIMPLE.md, REPORT_TECHNICAL.md & JSON telemetry
├── main.py                       # Unified CLI entrypoint
├── Makefile                      # Convenience targets (`make test`, `make all`, etc.)
├── pyproject.toml                # PEP 621 package & tooling config
├── CITATION.cff                  # Machine-readable citation metadata
├── requirements.txt
└── LICENSE                       # MIT License
```

```bash
pip install -r requirements.txt

# Run the entire pipeline end-to-end (requires Cartosat-3 MX GeoTIFFs in data/raw/C3-MX/)
python main.py run-all

# Run self-contained unit tests (no raw satellite data required)
pytest -q
```

## Frozen Pretrained Backbone Baseline (`scripts/eval_pretrained_baseline.py`)

To quantify why domain-specific EO physics beats naive off-the-shelf visual embeddings, we evaluated a **frozen `ResNet50` (`IMAGENET1K_V2`) + balanced linear probe** on the exact same `Cartosat-3` `train`/`test` split (`175` train / `37` test):

- **Tile-level water presence:** `ROC AUC = 0.6187` · `AP = 0.9001` *(class-imbalanced: 32/37 positive)* · `F1 = 0.8889`
- **CPU latency:** **`253.35 ms / tile`** — and zero sub-pixel geolocation correction (unlike VISTAR's `56 m` FFT fix lifting box-level `AP@50` from `0.106 → 0.383`).

---

## RPC Generalization Note & What a Hiring Team Can Reuse Tomorrow
- **56 m RPC shift note:** Measured on one un-orthorectified `Cartosat-3 MX` scene (`30-Oct-2020`, Vizianagaram, uniform to `±2 px` across all four quadrants); **do not assume the same offset magnitude** on other dates/orbits — re-estimate `(dx, dy)` per scene with the 2D FFT co-registration step in `src/data/tiling.py`.
- **Reusable Artifacts:** `outputs/models/vistar_yolov8n_fp32.onnx` (`12.1 MB`, ship FP32; INT8 discarded by guardrail), `outputs/reports/onnx_benchmark.json`, `outputs/reports/polish_stats.json`, `outputs/reports/inventory_reconciliation.json` (4-state reconciliation across `281` OSM polygons + size bins), and **`outputs/reports/liss3_multiregion_eval.json`**.

### Free-Data Multi-Region `ResourceSat-2A LISS-3` (`23.5 m`) Generalization (`scripts/eval_free_liss3_multiregion.py`)
Tests how much of the paid `1.1 m` `Cartosat-3` inventory survives on **free Dec 2026 ISRO `LISS-3 L2`** imagery (`MNDWI > 0 & NDVI < 0.2`) and scales zero-shot to a second major Indian city:
- **Vizianagaram (`2026-12-09`, Path `104`, `280/280` ref ponds covered):** **`97 / 280` (`34.6%`)** recovered — strictly monotonic by pond area: **`<0.5 ha`: `9.5%` (`4/42`)** · **`0.5–1.5 ha`: `22.9%` (`24/105`)** · **`1.5–5.0 ha`: `51.5%` (`52/101`)** · **`≥5.0 ha`: `53.1%` (`17/32`)** *(reflects both `23.5 m` vs `1.1 m` resolution loss and Oct 2020 → Dec 2026 seasonal/multi-year change)*.
- **Bengaluru (`2026-12-13`, zero-shot, `43.9M` valid px):** **`34,056.5 ha`** open water · **`7,096`** bodies `≥0.5 ha` · **`695`** lakes/reservoirs `≥5.0 ha` · `MNDWI vs. NDWI IoU = 0.2834`.

---

## 6. VISTAR v2.0 Extension — Free ISRO Hydrology, SAR+Optical Fusion & Change Tracking

All v2.0 modules live directly inside VISTAR's native `src/`, `scripts/`, `tests/`, and `outputs/` layout (no separate folders), preserving the `Cartosat-3` benchmark above while adding four new capabilities:

| Module | Script | Key Artifacts |
| :--- | :--- | :--- |
| **`src/eval/hydro_siting.py`** — D8 flow direction/accumulation & check-dam candidate ranking | `scripts/run_hydro_siting.py` | `outputs/reports/siting_sites.geojson`, [18_d8_checkdam_siting.png](outputs/figures/18_d8_checkdam_siting.png) |
| **`src/eval/eac_volume.py`** — Relative Elevation–Area–Capacity (EAC) curves (`±7.5 m` CartoDEM RMSE screening caveat) | `scripts/run_hydro_siting.py` | `outputs/reports/eac_storage_report.json`, [19_eac_storage_curves.png](outputs/figures/19_eac_storage_curves.png) |
| **`src/data/sar_opt_align.py`**, **`src/models/seg_baselines.py`**, **`src/models/fusion_seg_net.py`** — 7-ch `[G,R,NIR,SWIR,HH,HV,m_opt]` `FusionUNet` (`p=0.40` optical dropout) vs. `MNDWI/Otsu`, `SAR-only`, `Random Forest` + ONNX FP32/INT8 | `scripts/run_fusion_seg_eval.py` | `outputs/reports/fusion_seg_eval.json`, `outputs/models/vistar_fusion_unet_fp32.onnx`, [20_sar_opt_dropout_fusion.png](outputs/figures/20_sar_opt_dropout_fusion.png) |
| **`src/eval/change_tracker.py`** — Bi-temporal `T1 → T2` state machine (`permanent` / `seasonal` / `drying_early` / `newly_observed` / `uncertain`) | `scripts/run_fusion_seg_eval.py` | `outputs/reports/bitemporal_change_report.json`, [21_bitemporal_water_change.png](outputs/figures/21_bitemporal_water_change.png) |
| **`src/data/bhoonidhi.py`** — Clean public NRSC Bhoonidhi STAC query client (`BHOONIDHI_USER_ID` / `BHOONIDHI_PASSWORD` via env or local `.env`) | `scripts/fetch_isro_v2_data.py` | Fetches coincident `EOS-04 MRS`, `CartoDEM 30 m`, optional `LISS-4 MX` |

### Key v2.0 Benchmark Numbers & Honest Data-Mode Caveats
- **ONNX CPU Deployment (`vistar_fusion_unet_fp32.onnx`):** **`51.08 KB`** FP32 · **`p50 = 5.36 ms`**, **`p95 = 12.22 ms`** (`1×7×128×128` CPU) · `int8_guardrail_passed = true` *(dynamic INT8 grew to `158.3 KB` due to QDQ overhead on this compact Conv model, so FP32 is recommended)*.
- **Zero-Shot Cloud Dropout Sweep (`Bengaluru 2026-12-13 + EOS-04 MRS 2026-12-17`, `REAL_SOVEREIGN_FREE_ISRO_LISS3_PLUS_EOS04_MRS`):** Trained on **real** `Vizianagaram` `LISS-3` (`2026-12-09`) + NRSC-calibrated `EOS-04 MRS` (`2026-12-19`, `dB = 20·log10(DN) - K_dB` from `product.xml`) with `p=0.40` optical dropout:
  - **0% cloud (clear sky):** `MNDWI/Otsu` leads (`IoU 0.713 / F1 0.833`); compact `8`-chip `FusionUNet` has high recall (`0.973`) but low precision (`IoU 0.111 / F1 0.199`).
  - **50% cloud:** `MNDWI/Otsu` `0.709`, `FusionUNet` `0.204`, `SAR Threshold` `0.161`, `RF` `0.127`.
  - **100% cloud (monsoon blackout):** **`FusionUNet` wins every baseline — `IoU 0.376 / F1 0.547` (`2.3×` `SAR Threshold` `0.161 / 0.277`, `4.6×` `RF` `0.082 / 0.151`, while optical `MNDWI/Otsu` collapses to `0.000`).**
  - **Arid stress test (`Anantapur 2026-12-13 + EOS-04 MRS 2026-12-17`, zero-shot):** In sparse drought-prone terrain, all methods degrade sharply (`0%`: `MNDWI 0.080`, `RF 0.067`, `FusionUNet 0.028`, `SAR 0.005`), flagging arid-region domain shift and small-tank sparsity as an explicit limitation for future local fine-tuning.
- **D8 Siting & Relative EAC (`REAL_CARTODEM_30M_PLUS_LISS3`):** `20` ranked check-dam candidates + `4` water-basin relative EAC curves computed on **real `CartoDEM 30 m`** reprojected onto `EPSG:32644` *(caveat: `±7.5 m` vertical RMSE makes EAC a **relative screening index**, not survey bathymetry)*.
- **Bi-Temporal Change (`REAL_BITEMPORAL_LISS3`):** `101,613 / 102,400` overlapping valid pixels between `Vizianagaram P104 (2026-12-09)` and `P105 (2026-12-14)` reprojected onto `EPSG:32644` *(note: adjacent-path 5-day differences include un-normalized viewing/haze effects)*.

| D8 Check-Dam Siting Map | Relative EAC Curves (±RMSE) |
| :---: | :---: |
| ![D8 Check-Dam Siting](outputs/figures/18_d8_checkdam_siting.png) | ![Relative EAC Curves](outputs/figures/19_eac_storage_curves.png) |

| SAR + Optical Dropout Fusion | Bi-Temporal T1 → T2 Change Map |
| :---: | :---: |
| ![SAR+Optical Dropout Fusion](outputs/figures/20_sar_opt_dropout_fusion.png) | ![Bi-Temporal Change](outputs/figures/21_bitemporal_water_change.png) |

---

## 7. Three-City Free ISRO Water-Infra & Drought-Stress Audit (`scripts/run_multicity_drought_audit.py`)

Apples-to-apples **`30.7 × 30.7 km` (`943.7 km²`)** city-centered windows using **100% real free ISRO `ResourceSat-2A LISS-3 L2` + `CartoDEM 30 m`** (Dec 9–13, 2026; coastal components `>5,000 ha` excluded):

| City (Infra Tier) | LISS-3 Date | Bodies `≥0.5 ha` | Bodies / `1,000 km²` | Inland Water Area | Mean `NDVI` | Top D8 Catchment | Drought-Stress Index (`0–100`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bengaluru, KA** *(High — Urban Lake Chain)* | `2026-12-13` | **`3,768`** | **`3,992.8`** | `20,925.7 ha` (`22.2%`)* | `0.306` | `355.7 ha` | **`17.0`** |
| **Vizianagaram, AP** *(Mid — Rural Tanks)* | `2026-12-09` | **`1,386`** | **`1,468.8`** | `4,198.4 ha` (`4.45%`) | **`0.419`** | `369.6 ha` | **`68.2`** |
| **Anantapur, AP** *(Struggling — Drought-Prone)* | `2026-12-13` | **`683`** | **`723.7`** | `7,628.6 ha` (`8.08%`) | **`0.253`** | `201.8 ha` | **`90.8`** |

*\*Caveat: Optical `MNDWI > 0` can include dark urban built-up shadows in dense cores (e.g., Bengaluru), and `CartoDEM` heights are ellipsoidal (hence coastal Vizianagaram's negative median `-16.7 m`). Pairing with `EOS-04 SAR MRS` (coincident Dec 17–19, 2026 scenes identified on Bhoonidhi) eliminates urban shadow false positives.*

![3-City Free ISRO Drought & Water-Infra Comparison](outputs/figures/22_multicity_drought_comparison.png)
