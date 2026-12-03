# Dataset — NIST AM-Bench 2018 (`AMB2018-02`)

This project uses the **In Situ Thermography of Single Scan Tracks on Nickel Superalloy 625 (IN625)** benchmark dataset published by the National Institute of Standards and Technology (NIST) as part of the **2018 Additive Manufacturing Benchmark Test Series (AM-Bench 2018)**.

## Source & Citation

- **Benchmark Page:** https://www.nist.gov/ambench/amb2018-02-description
- **Reference:** Heigel, J. C. (2019), *In Situ Thermography of Single Scan Tracks Performed on Nickel Super Alloy 625 for the 2018 Additive Manufacturing Benchmark Test Series (AM-Bench 2018)*, National Institute of Standards and Technology (NIST).

## Preprocessed Master Workbook (`LPBF_MASTER_MODEL_DATA_MIRRORED_WITH_HOTSPOTS.xlsx`)

After 6-stage preprocessing (pixel consolidation, hotspot detection, positional & 44° angle calibration, spatter filtering, and melt-pool symmetry mirroring), the consolidated workbook contains **202,748 useful temperature measurements** across **10 single-track experiments (`Line01`–`Line10`)** and **328 thermal frames**, organized into three Excel sheets:

| Sheet / Regime | Laser Power $P$ (W) | Scan Speed $v$ (mm/s) | Tracks | Frames | Useful Points |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`P150_V400`** | 150 | 400 | 3 (`Line03`, `Line06`, `Line09`) | 179 | 107,352 |
| **`P195_V800`** | 195 | 800 | 3 (`Line02`, `Line05`, `Line08`) | 72 | 49,922 |
| **`P195_V1200`** | 195 | 1,200 | 4 (`Line01`, `Line04`, `Line07`, `Line10`) | 77 | 45,474 |
| **Total** | — | — | **10 tracks** | **328 frames** | **202,748** |

### Workbook Schema

| Column | Description |
| :--- | :--- |
| `Experiment` | Scan track identifier (`Line01` through `Line10`) |
| `Frame_Index` / `Frame_Key` | Frame index and unique composite identifier (e.g., `Line03_F004`) |
| `X_mm` | Calibrated scan-direction coordinate in mm (`0.017` to `12.216 mm`, 33.98 μm/px) |
| `Y_mm` | Localized transverse coordinate from track centerline in mm (`-0.750` to `+0.794 mm`) |
| `Relative_Time` | Frame timestamp in seconds |
| `Laser_Power_W` | Programmed laser power (`150` or `195 W`) |
| `Scan_Speed_mm_s` | Programmed laser scan speed (`400`, `800`, or `1,200 mm/s`) |
| `hotspot_x`, `hotspot_y` | Detected frame-level laser hotspot centroid coordinates |
| `Temperature` | Measured surface temperature in °C |

## Directory Usage

Place `LPBF_MASTER_MODEL_DATA_MIRRORED_WITH_HOTSPOTS.xlsx` under `data/raw/` when running locally via `src/train_eval.py`, or upload it when prompted in Cell 1 of `notebooks/LPBF_ANN_PINN_7Input_Hotspots.ipynb` on Google Colab.
