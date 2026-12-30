# VISTAR v3.0 — VHR Imaging Sensor Testing, Alignment & Reconstruction

Single-purpose **Sensor-Physics + AI/ML** pipeline built strictly on **3 real ISRO Cartosat scenes**:
- **Cartosat-3 `PAN+MX`** (`204840431` / `204840441`, Vizianagaram, `30-Oct-2020`, `0.28 m` / `1.10 m`, ratio **`3.93:1`**, `Tilt=-5.88°`, `SunEl=47.33°`, `TDI=132/45`, `MTFCompensation=True`, `DEMCorrection=False`)
- **Cartosat-2E `PAN+MX`** (`205132211` / `205132611`, Bhubaneswar, `16-May-2020`, `0.60 m` / `1.60 m`, ratio **`2.67:1`**, `Tilt=-8.87°`, `SunEl=57.79°`, `TDI=24/15`, `OnBoardNUC=False`, `DEMSource=CDEM10/ASTER30`)
- **Cartosat-2E `MERGED`** (`247677521/247677522`, Kurnool Solar Park, `06-Jan-2022`, `0.60 m`, `Tilt=+3.22°`, `SunEl=37.67°`, `DEMSource=SRTM90`, `IMPROVED_MSM_REF`)

*(Legacy v2.x `BHOOMI`/GeoFM files live in `../C2_BHOOMI/`; legacy v1.x pond-audit files live in `../C1_VISTAR_v1_pond_archive/`; raw `.tif` data is gitignored.)*

## Optical Payload Calibration & Fusion Scope
- **Radiometric & MTF Forensics:** Real on-orbit sensor degradation modeling (flatness-gated `PTC`, slanted-edge `MTF@Nyquist`, step-edge ringing, isotropic Wiener `TDI` destriping) and pyramid-clean `COG` delivery bypassing `C3-PAN`'s corrupt all-zero overview `[2]`.
- **Sub-Pixel Geometric Alignment & Height Probes:** Non-integer scale- & off-nadir-invariant `PAN↔MX` boresight (`2.67:1 ↔ 3.93:1`) plus first-principles single-view shadow-length & tilt-parallax height estimation ($h = L \tan\theta_{\text{el}}$, $\Delta x = \Delta h \tan|\theta_{\text{tilt}}|$).
- **Inverse Reconstruction & Blind Quality Auditing:** Physics-conditioned 2-step unrolled Bayesian PGD pansharpening (`PAN+MX`) paired with physics-based Blind IQA (step-edge ringing/halo + MTF-downsampled spectral consistency) benchmarked directly against `QNR`.

---

## Phase A — Sensor & Data Forensics (Zero ML)

Measured directly on full-resolution level-0 windows ([`phase_a_sensor_forensics.json`](outputs/reports/phase_a_sensor_forensics.json)):

| Diagnostic | Cartosat-3 `PAN` (`0.28 m`) | Cartosat-2E `PAN` (`0.60 m`) | Cartosat-2E `MERGED` (`0.60 m`, B3 PV array) |
| :--- | :---: | :---: | :---: |
| **`C3-PAN` Overview `[2]` Trap** | **All-zero** (`mean=0.0`, `nonzero=0%` vs L0 `497.4 DN`) | — | — |
| **Slanted-edge `MTF@Nyquist` (med)** | `0.170` (`σ_PSF=1.73 px`) | `0.375` (`σ_PSF=1.78 px`) | `0.337` (`σ_PSF=1.07 px`) |
| **Step-edge Overshoot % (med / p90)** | `17.5%` / `73.7%` (`MTFComp=True`) | `54.9%` / `86.7%` | `30.8%` / `83.2%` |
| **Isotropic Wiener `TDI` Destriping** | `0.90× → 0.85×` (`drift=0.0000%`) | **`1.53× → 1.11×`** (`drift=0.0000%`) | `0.11×` *(periodic PV rows)* |
| **Flatness-Gated `PTC` (`R²` / gain)** | **`R² = +0.820`** (`g = 0.200 DN/e⁻`) | `R² = 0.327` *(urban neg. slope)* | `R² = 0.583` *(PV row neg. slope)* |
| **11-bit Saturation (`DN ≥ 2047`)** | `0.000%` (`max=918 DN`, eff. `9.13 b`) | Clips at **`2047 DN`** (`eff. 9.97 b`) | `0.000%` (`max=584 DN`, eff. `8.59 b`) |
| **Quadrant `PAN↔MX` Boresight** | **`2.00 MX px`** (`2.20 m`, `DEM=False`) | **`0.11 MX px`** (`0.18 m`, `ORTHO`) | — |
| **Band-to-Band Shift (`B1..B4` vs `B3`)** | `< 0.05 MX px` (`< 5.5 cm`) | `≤ 0.082 MX px` (`≤ 13.2 cm`) | — |
| **Shadow Height Probe (`p50` / `p90`)** | — | **`3.8 m` / `8.6 m`** (Bhubaneswar) | **`1.4 m` / `1.4 m`** (Kurnool PV rows, `n=20,112`) |
| **`ACC_REP.txt` Caveat** | `DEMCorrection=False` (unrectified) | `1.29 m` / `1.28 m` (MX) | **`0.99 mm` / `0.17 mm`** *(internal MSM self-fit, NOT external CE90)* |

- **`C3-MX` Rayleigh TOA DOS haze floors (`p0.1`, published Thuillier `ESUN`):** `B1=0.0111 > B2=0.0086 > B3=0.0059` (monotonic Blue → Green → Red scattering drop; `B4=0.0092`).
- **Kurnool PV row locator:** Automatic FFT + low-NDVI scanner locked directly onto utility solar tables at `[r=7054, c=4749]`, returning `1.39 m` (`p50=p90`) row height at `SunEl=37.67°`.

![MTF & Edge Ringing](outputs/figures/v3_01_mtf_edge_ringing.png)
![C2E Isotropic Wiener Destriping FFT](outputs/figures/v3_03_c2e_destriping_fft.png)
![Boresight, Parallax & Shadow Height](outputs/figures/v3_04_geometry_shadow_parallax.png)

---

## Phase B — Physics-Conditioned Unrolled Fusion & Zero-Shot Transfer

Compact **2-step unrolled inverse-variance PGD solver** ([`src/fusion/neural.py`](src/fusion/neural.py)) with exact center-aligned non-integer adjoint $\langle Ax, y\rangle = \langle x, A^\top y\rangle$ (`float32` verified for `2.67:1` and `3.93:1`), saturation masking ($\sigma^{-2}\to 0$ at `DN ≥ 2047`), 4-px interior border loss masking, and an **exact analytical global mean-flux lock** (`ONNX FP32`, **`21.33 ms` CPU**, max diff `1.91e-6`).

- **PAN spectral-gap mismatch ($P_{\text{HR}} = \sum w_b M_b + c_k$):** `R² = 0.856` (`C2E`) and `R² = 0.856` (`C3`) — the remaining ~14% is unmodeled bandpass gap (e.g., yellow `0.59–0.62 µm` & red-edge `0.68–0.77 µm`), **not** pure photon noise.

### In-Domain `C2E` Wald's Protocol (`2.67:1`, Bhubaneswar, 66 train / 12 disjoint val patches)

| Method | `ERGAS` ↓ | `SAM` mean / `p90` / `p99` ↓ | `Q2n` ↑ | Flux Drift ↓ | Null-Space Err % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Bicubic` | `11.234` | `5.06° / 11.24° / 23.89°` | `0.755` | `0.027%` | `73.4%` |
| `Brovey` | `10.802` | `5.06° / 11.24° / 23.89°` | `0.852` | `0.027%` | `68.9%` |
| `Gram-Schmidt` | `11.386` | `5.83° / 12.09° / 26.59°` | `0.817` | `0.029%` | `70.7%` |
| `MTF-GLP` (measured) | `9.784` | `5.71° / 12.13° / 27.67°` | `0.871` | `0.104%` | `74.9%` |
| `BDSD` | `10.751` | `4.86° / 10.83° / 23.55°` | `0.781` | `0.404%` | `76.4%` |
| `Unweighted Residual Net` | `8.021` | `4.23° / 9.11° / 19.53°` | `0.900` | `0.767%` | `86.9%` |
| **`Unrolled Bayesian PGD`** | **`7.755`** | **`3.88° / 8.18° / 17.01°`** | **`0.917`** | **`0.026%`** | `87.0%` |

### Zero-Shot `C2E → C3` Causal Ablation (`3.93:1`, Vizianagaram, 36 patches, zero C3 training)

| Stage / Method | `ERGAS` ↓ | `SAM` mean / `p90` ↓ | `Q2n` ↑ | Flux Drift ↓ |
| :--- | :---: | :---: | :---: | :---: |
| 1. `Raw DN` → Unweighted Net | `1.417`† | `1.82° / 3.47°` | `0.781` | `0.493%` |
| 2. `+ Destriped DN` → Unweighted Net | `1.415`† | `1.81° / 3.47°` | `0.781` | `0.500%` |
| 3. `+ TOA / DOS` → Unweighted Net | **`4.965`** | **`3.36° / 6.99°`** | `0.785` | `1.430%` |
| 4. `TOA / DOS` → `MTF-GLP` (classical) | `5.166` | `3.80° / 8.21°` | **`0.825`** | `0.099%` |
| 5. `TOA / DOS` → **`Unrolled Bayesian (0-shot)`** | `5.311` | `3.42° / 7.25°` | `0.780` | **`0.024%`** |

*†`ERGAS` is normalized by `mean(GT)`; removing Rayleigh additive haze lowers `mean(GT)`, so compare `Raw DN` vs `TOA/DOS` via `Q2n` and flux drift. **Honest verdict:** In-domain on `C2E`, the **Unrolled Bayesian PGD solver sweeps every single metric** (beats `MTF-GLP` and `Unweighted Net` on `ERGAS`, `SAM`, `Q2n`, and `4×–30×` lower flux drift `0.026%`). Zero-shot on `C3`, the analytical flux lock cuts drift to **`0.024%`** and beats `MTF-GLP` on `SAM` (`3.42°` vs `3.80°`), while classical `MTF-GLP` retains the edge on `Q2n` (`0.825` vs `0.780`) and `ERGAS` (`5.166` vs `5.311`).*

![Fusion Comparison & Zero-Shot Ablation](outputs/figures/v3_05_fusion_comparison_and_ablation.png)

### Kurnool Solar Park — `NRSC C2E-MERGED` vs. `MTF-GLP` (`QNR` + Blind IQA)
On the actual `512×512` PV-panel row crop (`outputs/reports/phase_b_pansharpen_eval.json`):
- **Textbook `QNR`:** NRSC `C2E-MERGED` scores **`0.956`** vs. `MTF-GLP` `0.850` (`Gram-Schmidt` `0.913`).
- **Blind IQA ringing/halo (`p90`):** NRSC `14.81%` vs. `MTF-GLP` `15.39%` (raw panel edge gradient `p90`: `NRSC=197.8`, `MTF-GLP=218.8`, `LR bicubic=83.3`). *(On an earlier farmland/tree center crop, `QNR` favored NRSC `0.773` vs `0.748` while Blind IQA flagged higher halos `12.43%` vs `11.57%` — confirming ringing sensitivity is scene-dependent.)*

![Kurnool Solar Park QNR vs Blind IQA](outputs/figures/v3_06_kurnool_solar_biqa.png)

### Downstream Showcase — Kurnool Ultra Mega Solar Park PV-Array Audit
Full-scene level-0 scan (`12.21×12.22 km`, [`run_solar_audit.py`](scripts/run_solar_audit.py), [`kurnool_solar_audit.json`](outputs/reports/kurnool_solar_audit.json)):
- **PV Footprint & Geometry:** **`~1,508 ha` (`3,725 ac`)** detected (`71/485` cells; published park `~2,400 ha`), row pitch **`6.40 m`** (`6.54 m` hero block, `SNR=458×`), orientation **`+0.0°` (due E–W)**, shadow height **`1.39 m`** (`+3.22°` tilt parallax `0.078 m`), structural gaps **`12.0%`**.
- **Resolution-Impact Proof (`84 m` transect, `~12.9` expected rows):** `LR 1.60 m` `11` rows (`85.6%`, mod. **`0.163`**) vs **`MTF-GLP 0.60 m`** `12` rows (`93.4%`, mod. **`0.360`**, `2.2×` sharper) vs **`NRSC 0.60 m`** `12` rows (`93.4%`, mod. **`0.307`**). *(Scope boundary: electrical faults/hotspots require Thermal IR or SCADA.)*

![Kurnool Solar Park Asset Audit](outputs/figures/v3_15_kurnool_solar_asset_audit.png)

---

## Quickstart & Repo Map
```bash
pytest -q                                  # 14/14 offline CPU tests (no raw .tif required)
python3 scripts/run_phase_a_forensics.py   # Phase A forensics + 4 figures + 3 COG crops
python3 scripts/run_phase_b_fusion.py      # Phase B fusion + C2E->C3 + Kurnool + ONNX
```
- `src/forensics/{radiometry,geometry}.py` — Calibration, flatness-gated `PTC`, `ESF/LSF/MTF`, isotropic Wiener `TDI` destriping, boresight, shadow height, `CE90`, pyramid-clean `COG` writer.
- `src/fusion/{classical,neural}.py` — Classical baselines, Wald, `QNR`, Blind IQA, reliability flags, exact adjoint downsampler, flux-locked 2-step unrolled Bayesian solver + `ONNX` export.
- `tests/test_{forensics,fusion}.py` — Offline synthetic CPU unit tests.
