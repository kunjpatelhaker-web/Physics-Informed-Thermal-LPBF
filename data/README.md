# Dataset — NIST AM-Bench 2018 (`AMB2018-02`)

This project uses the **In Situ Thermography of Single Scan Tracks on Nickel Superalloy 625 (IN625)** benchmark dataset published by the National Institute of Standards and Technology (NIST) as part of the **2018 Additive Manufacturing Benchmark Test Series (AM-Bench 2018)**.

## Source & Citation

- **Benchmark Page:** https://www.nist.gov/ambench/amb2018-02-description
- **Reference:** Heigel, J. C. (2019), *In Situ Thermography of Single Scan Tracks Performed on Nickel Super Alloy 625 for the 2018 Additive Manufacturing Benchmark Test Series (AM-Bench 2018)*, National Institute of Standards and Technology (NIST).

## Experimental Specifications

| Parameter | Specification |
| :--- | :--- |
| **Substrate Material** | Bare Nickel-Based Superalloy 625 (IN625), polished (180-grit) and bead-blasted |
| **Sensor** | High-Speed Short-Wave Infrared (SWIR) Camera |
| **Frame Rate** | 1,800 frames/s |
| **Spatial Resolution** | 360 × 127 pixels (pixel pitch: 34 μm × 49 μm, 44° viewing angle) |
| **Process Regimes** | Case A: 150 W, 400 mm/s (3 tracks) · Case B: 195 W, 800 mm/s (3 tracks) · Case C: 195 W, 1,200 mm/s (4 tracks) |

## Directory Usage

Place downloaded raw thermography frames under `data/raw/` (ignored by Git due to file size). Preprocessed tabular feature vectors (`[x, y, t, P, v, hx, hy, T]`) are stored under `data/processed/`.
