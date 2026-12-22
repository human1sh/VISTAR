# VISTAR — Vision-based Irrigation & Surface Water Target Analysis in Remote Sensing

[![CI](https://github.com/human1sh/VISTAR/actions/workflows/ci.yml/badge.svg)](https://github.com/human1sh/VISTAR/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-FP32%20%2B%20Guardrails-005ced.svg)](https://onnxruntime.ai/)
[![Tests](https://img.shields.io/badge/pytest-11%20passed-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**VISTAR** is a reproducible Earth Observation (EO) computer vision and spectral-hydrology pipeline for **automated pond and irrigation-tank detection (`pond`)** and **post-monsoon water-asset utilization auditing** on **ISRO Cartosat-3 MX (`1.1 m`, 4-band)** satellite imagery over Vizianagaram, Andhra Pradesh.

- **Plain-Language Stakeholder Report:** [outputs/reports/REPORT_SIMPLE.md](outputs/reports/REPORT_SIMPLE.md) *(for district planners, MGNREGA / Mission Amrit Sarovar teams)*
- **Technical EO & Ablation Report:** [outputs/reports/REPORT_TECHNICAL.md](outputs/reports/REPORT_TECHNICAL.md) *(for remote-sensing & applied ML reviewers)*

---

## Research Summary

| | |
|---|---|
| **Question** | Can sub-metre Cartosat-3 imagery be used to audit small water assets at scale once geolocation error is removed? |
| **Approach** | 2D FFT cross-correlation co-registration (fixes a ~56 m RPC offset vs OSM), leak-free spatial splits, YOLOv8n on false-colour tiles with EO-safe augmentation, polygon-exact audit of 281 ponds. |
| **Baselines & validation** | Zero-training 4-band NDWI/NDVI baseline; off-the-shelf YOLOv8n trained without the fixes; 37 test tiles, 44 ponds. |
| **Headline result** | AP@50 0.1058 → 0.3834 (3.6×; 95% tile-bootstrap CI `[0.2588–0.5497]`) after diagnosing the 56 m shift and disabling hue/saturation augmentation; 1.62× the classical spectral baseline on AP@50. Spectral audit shows **14/18 (77.8%)** default unmatched boxes contain ≥25% real open water (unmapped ponds missing from OSM), lifting adjusted precision `0.4706 → 0.8824`. |
| **Limitations** | Small test set (44 ponds), so confidence intervals are wide. One district (Vizianagaram) and one acquisition date (30-Oct-2020). Sub-5 m `Cartosat-3 MX` imagery is priced/restricted for non-government users on Bhoonidhi (unlike open `LISS-3`/`EOS-04`). The audit's water-level logic relies on spectral indices. |
| **Open questions** | Multi-date and multi-district validation, confidence intervals, a larger labelled set. |
| **Reproduce** | See Quickstart below (unit tests run without raw data). |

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
