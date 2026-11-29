# Vizianagaram Rural Pond & Water-Storage Satellite Audit (Plain-Language Report)

**Prepared with:** VISTAR (*Vision-based Irrigation & Surface Water Target Analysis in Remote Sensing*)  
**Satellite Imagery:** ISRO **Cartosat-3 MX** (`30 October 2020` — immediately post-monsoon, `1.1 m` pixel resolution)  
**Study Area:** ~400 sq. km around Vizianagaram, Andhra Pradesh  

---

## 1. Executive Summary

Public watershed programs (**MGNREGA**, **Mission Amrit Sarovar**) fund the construction and desilting of rural ponds and minor irrigation tanks across India. While land records list where tanks exist, they rarely show **which basins actually retain open water after the monsoon** and **which have dried, silted up, or been overtaken by aquatic weeds or encroachment**.

Using a single sharp 4-band satellite image from India's **Cartosat-3**, VISTAR automatically aligns map records to the satellite shorelines, audits open surface water inside the exact boundary of **281 registered ponds**, and benchmarks a lightweight laptop-ready AI pond detector.

| True-Color Satellite View | Hydrology–Vegetation View (Blue = Water, Green = Crops, Magenta = Dry/Urban) |
| :---: | :---: |
| ![Cartosat-3 True Color](../figures/02_cartosat3_rgb.jpg) | ![Cartosat-3 Hydro-Veg-Albedo](../figures/04_cartosat3_hydro_veg_albedo.jpg) |

---

## 2. District Water-Storage Health (`281` Audited Ponds)

After aligning OpenStreetMap tank boundaries to the satellite image (correcting a **56-meter** raw satellite map shift) and measuring strictly inside each pond's exact outline (`673.87 hectares` total basin area):

- **Nearly three-quarters of total capacity holds open water:** **`494.70 ha` (`73.4%`)** contained active open water right after the monsoon; **`179.17 ha` (`26.6%`)** was dry, silted, or vegetated.
- **Health breakdown across all `281` tanks:**
  - **Healthy / Well-Filled (`>= 40%` water):** **244 ponds (`86.8%`)**
  - **Partially Filled / Stressed (`15%–40%` water):** **22 ponds (`7.8%`)**
  - **Critical — Dry, Silted, or Overgrown (`< 15%` water):** **15 ponds (`5.3%`)**
- **Smaller ponds fail over 2× as often as large tanks:**
  - **Small ponds (`< 1 ha`, `98` ponds):** Median fill **`72.0%`**, **`8.2%` (`8` ponds)** critical.
  - **Large tanks (`>= 1 ha`, `183` tanks):** Median fill **`75.7%`**, **`3.8%` (`7` tanks)** critical.
- **Result stability:** Varying the water-detection cutoff by `±0.02` keeps overall utilization tightly within **`70.4%–76.2%`** (`14–17` critical tanks), confirming the findings are robust.

![Spatial Health Map of Vizianagaram Ponds](../figures/14_pond_spatial_health_map.png)

![Water Asset Utilization Summary](../figures/13_water_asset_audit.png)

---

## 3. How Cartosat-3 Separates Open Water From Green Crops

Cartosat-3 records Blue, Green, Red, and **Near-Infrared** light (invisible light strongly reflected by healthy green plants and absorbed by open water). Combining Green, Red, and Near-Infrared cleanly separates **real open water** from **flooded paddy fields and weed-choked dry beds**:

![How Satellite Colors Separate Water From Plants](../figures/12_spectral_signature_audit.png)

---

## 4. Top 10 Critical (Dry / Overgrown) Tanks for Immediate Field Inspection

Because `86.8%` of Vizianagaram's tanks are healthy post-monsoon, Revenue and Minor Irrigation teams can focus directly on these **10 largest dry or overgrown tanks** (several located on Vizianagaram's urban fringe):

| Priority | Pond Map ID | GPS Latitude (°N) | GPS Longitude (°E) | Pond Area (ha) | Water Fill (%) | Likely Ground Condition |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `740100696` | `18.10767` | `83.38501` | **2.78** | 2.1% | Urban-fringed overgrown tank; check encroachment & weeds |
| **2** | `1244288525` | `18.10676` | `83.40542` | **2.65** | 6.0% | Heavy weed/vegetation cover near housing; desilt & clear |
| **3** | `720119409` | `18.10951` | `83.37567` | **1.90** | 0.3% | Dry vegetated basin; inspect feeder drain & boundary |
| **4** | `1330126364` | `18.09925` | `83.40208` | **1.75** | 4.9% | Silted & vegetated floor; verify inflow channel |
| **5** | `1330126328` | `18.09061` | `83.41147` | **1.48** | 0.9% | Completely covered in dense green weeds/crops (`NDVI 0.37`) |
| **6** | `1330126350` | `18.12561` | `83.40593` | **1.23** | 4.5% | Urban square tank fully choked by aquatic weeds |
| **7** | `1323893498` | `18.13231` | `83.41733` | **1.22** | 6.9% | Dense vegetation mat over basin; weed clearance needed |
| **8** | `1434273625` | `18.10016` | `83.39670` | **0.76** | 0.1% | Dry overgrown plot; check cadastral encroachment |
| **9** | `740100697` | `18.10536` | `83.38368` | **0.75** | 11.9% | Peri-urban silted pond; inspect embankment & drain |
| **10** | `1330126311` | `18.09580` | `83.40800` | **0.41** | 7.1% | Small urban-edge tank overgrown with weeds |

| Top 10 Critical (Dry / Overgrown) Ponds | Top 10 Healthiest Active Ponds (`96.6%–100%` Full) |
| :---: | :---: |
| ![Top 10 Vulnerable Ponds](../figures/15_top10_vulnerable_ponds.png) | ![Top 10 Best Ponds](../figures/16_top10_best_ponds.png) |

---

## 5. Automated Pond Detection on a Standard Laptop

On completely unseen geographic zones of Vizianagaram (`37` test tiles containing `44` mapped ponds):
- **Simple color rules** caught `25` ponds (`56.8%` recall) but triggered **`207` false alarms** on wet fields and shadows (`10.8%` precision, `F1 = 0.181`).
- **Our lightweight AI model (`YOLOv8n`)** trained on infrared False-Color (`FCC`) tiles found **`30` of `44` ponds (`68.2%` recall)** while cutting false alarms **4.1×** (`207 → 50`), raising detection `F1` to **`0.484`** (**2.67×** over simple rules), flagging pond-containing tiles with **`93.9%`** accuracy, and even spotting real ponds missing from OpenStreetMap.
- **No cloud server needed:** Exported to ONNX FP32, the AI runs at **~19 tiles/second (`53.5 ms/tile`)** on a standard Intel i5 laptop with **exact zero accuracy loss**.

![Laptop Speed and Size Benchmark](../figures/11_onnx_latency_benchmark.png)

---

## 6. Recommended 3-Step Action Plan & Honest Limits

1. **Immediate (0–3 Months):** Send joint Revenue + Minor Irrigation teams to the **15 critical dry/overgrown ponds** (starting with the top 10 GPS sites above) to verify cadastral boundaries, clear aquatic weeds, and unblock feeder drains.
2. **Pre-Monsoon (3–9 Months):** Converge **MGNREGA / Mission Amrit Sarovar** desilting on the **15 critical** and **22 stressed** basins, allowing local farmers to reuse excavated nutrient-rich silt as topsoil.
3. **Ongoing (Every May & November):** Re-run this laptop-based satellite audit before and after each monsoon to verify real storage improvements.

*Note on limits:* This first version was trained on a single `20 km × 20 km` satellite snapshot (`175` training tiles); expanding to multiple districts and seasons will further improve recall, and all encroachment flags should be ground-verified against official village revenue maps.
