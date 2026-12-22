# `VISTAR v2` — Plan, Quantify & Monitor Village Tanks (100% Free ISRO Stack)

> **Positioning:** Promote this 100% free, nationwide ISRO stack (`CartoDEM 30 m` + `LISS-III`/`LISS-IV` + `EOS-04` SAR) to be **`VISTAR`’s main headline identity** (README, GitHub, CV, site). Keep the existing `Cartosat-3` (`1.1 m` `56 m` RPC fix, `YOLOv8n`, `244/22/14/1` reconciliation) cleanly inside the repo as the **High-Resolution Reference Benchmark** (size-cutoff validation chapter) — never delete it. Build the new modules under `src/v2/`, `scripts/v2_*.py`, and `outputs/v2/`.

---

## 1. Plain-English Mission
> *"Where to dig village tanks/check-dams, how much water they can hold, and which ones survive summer and monsoon clouds — on 100% free ISRO satellites."*

Closes **all 3 remaining technique gaps** in one cohesive extension of `VISTAR`:
1. **Pixel-level SAR + Optical Fusion** (`EOS-04 MRS` `HH/HV` + `LISS-III` `23.5 m` / `LISS-IV` `5.8 m`) with `0% → 100%` simulated monsoon cloud dropout.
2. **Semantic Segmentation** (compact **U-Net / lightweight `SegFormer`** vs. `MNDWI`/Otsu, SAR-only threshold, and Random Forest baselines), anchored to `VISTAR v1`’s `Cartosat-3` size-cutoff baseline (`9.5%` `<0.5 ha`, `22.9%` `0.5–1.5 ha`, `51.5%` `1.5–5.0 ha`, `53.1%` `≥5.0 ha`).
3. **Multi-Temporal Change Detection** (`T1 → T2`: `permanent` / `seasonal` / `drying_early` / `newly_observed` / `uncertain`).

Plus **Establish + Quantify** (inspired by public NRSC/ISRO hydrology workflows):
- **`D8` Flow Accumulation Siting** on free **`CartoDEM 30 m`** → ranks candidate locations for new village ponds / check-dams.
- **`EAC` Relative Storage Proxy** (Elevation–Area–Capacity curve from `CartoDEM 30 m` + water mask) → estimates relative storage volume (`m³`), explicitly caveating `±7.5 m` vertical RMSE as a **screening index, not survey bathymetry**.

---

## 2. Two-Stage Coincident Data Stack (Zero Date Mismatch)
> **Critical date rule:** `EOS-04` launched in **Feb 2022**, so never pair it with the `30-Oct-2020` `Cartosat-3` sample. Use **coincident `Sentinel-1` (`Oct 2020`)** for Stage 1 validation, then transfer to **100% free, coincident `2026` ISRO** scenes in Stage 2.

| Stage / Role | Sensor Stack | Resolution | Dates & Purpose |
|---|---|---:|---|
| **Stage 1 — High-Res Fusion Validation (Vizianagaram)** | **`Cartosat-3 MX`** + **coincident `Sentinel-1 IW` (`VV/VH`)** + **`CartoDEM 30 m`** | `1.1 m` / `~20 m` / `30 m` | **`Oct 2020`** (same week) — validates pixel-level SAR+optical fusion & `SegFormer`/`U-Net` against the `280` `Cartosat-3` pond polygons |
| **Stage 2 — Free ISRO Scale-Out (Vizianagaram `2026`, Bengaluru, etc.)** | **`EOS-04 MRS` (`HH/HV`)** + **`ResourceSat-2A LISS-III L2`** + **`LISS-IV MX`** + **`CartoDEM 30 m`** | `18–33 m` / `23.5 m` / `5.8 m` / `30 m` | **`2026` (days apart)** — 100% free nationwide deployment (`D8` siting, `EAC` relative storage, cloud-dropout fusion, `T1→T2` persistence/drying) |
| **Already On Disk** | `LISS-3` Vizianagaram Path `104` (`2026-12-09`) + Bengaluru (`2026-12-13`) | `23.5 m` | Ready in `data/raw/liss3/` |

**Geographic Split:**
- **Train / Val:** **Vizianagaram, AP** (disjoint `4×4` spatial macro-blocks; anchored to the `280` `Cartosat-3` reference polygons).
- **Zero-Shot Test:** **Bengaluru, KA** (completely unseen urban/peri-urban lake network; `LISS-3` already downloaded!).

---

## 3. Clean Non-Destructive File Map
```text
src/v2/
  ├── hydro_siting.py     # D8 flow accumulation, drainage rank, check-dam candidate scorer (CartoDEM 30 m)
  ├── eac_volume.py       # Relative Elevation-Area-Capacity (EAC) storage curve + RMSE uncertainty flag
  ├── sar_opt_align.py    # Co-register EOS-04 (HH/HV dB) + LISS-3 (G,R,NIR,SWIR) + LISS-4 refinement onto common grid
  ├── seg_baselines.py    # MNDWI/Otsu, SAR-only threshold, and Random Forest baselines
  ├── fusion_seg_net.py   # Compact 6-ch + cloud-mask U-Net / SegFormer with stochastic optical dropout (p=0.40)
  └── change_tracker.py   # Bi-temporal T1 -> T2 state machine (permanent / seasonal / drying_early / new / uncertain)
scripts/
  ├── v2_fetch_data.py    # Fetch coincident EOS-04 MRS + CartoDEM 30 m (+ optional LISS-4) via BhoonidhiClient
  ├── v2_run_siting.py    # Generate ranked check-dam siting GeoJSON + EAC table
  └── v2_eval_fusion.py   # Evaluate 0%, 25%, 50%, 75%, 100% optical dropout on held-out Bengaluru AOI + size bins
outputs/v2/
  ├── v2_fusion_eval.json # Uniform 6-key edge schema (ARCHITECTURE_CONVENTIONS.md) + per-size-bin IoU/F1
  ├── v2_siting_sites.geojson
  └── figures/            # D8 siting map, EAC curve, SAR/Optical/Dropout-Fusion & T1->T2 change panels
```

---

## 4. Evaluation Protocol & Honest Guardrails
- **Inputs (`C = 6 + 1` mask):** `[G, R, NIR, SWIR, HH_dB, HV_dB, m_opt]` aligned on a common `24 m` UTM grid (`LISS-IV` `5.8 m` used optionally for refinement evaluation).
- **Metrics:** pixel `IoU`, `F1`, `Precision`, `Recall`, `FA/km²`, **recovery by pond-area bin** (`<0.5`, `0.5–1.5`, `1.5–5.0`, `≥5.0 ha`) across `0%, 25%, 50%, 75%, 100%` optical cloud dropout.
- **Edge Deployment:** Export final segmentation model to **ONNX FP32/INT8** reporting `fp32_size_kb`, `int8_size_kb`, `p50_ms`, `p95_ms`, `peak_rss_mb`, `int8_guardrail_passed`.
- **Honest Limits:**
  - `CartoDEM 30 m` vertical RMSE prevents survey-grade tank volume claims — always label `EAC` as **relative storage proxy**.
  - Compare `Dec 2026` `LISS-3` vs. `Oct 2020` `Cartosat-3` with seasonal/6-year caveat clearly stated.
  - Reuse `VISTAR v1`’s `Cartosat-3` reference strictly for evaluation/ablation, never as a paid runtime dependency.

---

## 5. Reusable Internal Helpers & Next Step (Phase 2)
- **Reuse (read-only, keep source repo private):** Mirror the `LISS-IV` (`5 m`) + `LISS-III` (`24 m` SWIR) co-registration and spectral-feature patterns from `4_Personals/11_UDYAN/src/{ingest,spectral_features}.py` (never copy or expose client/city names from `11_UDYAN` in this public repo).
- **Reuse:** `EOS-04` STAC/download client from `3_EO_Military/8_RADAR-HSI/src/data/bhoonidhi.py`.
- Open a **fresh Phase 2 thread** referencing `@2_EO_Civil/4_VISTAR/SPEC_VISTAR_V2.md` (with one model locked per thread) to implement `src/v2/` and verify with `pytest -q`.
