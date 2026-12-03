# Physics-Informed Machine Learning for Transient Thermal Prediction in LPBF

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Autograd%20%26%20PINNs-EE4C2C?logo=pytorch&logoColor=white)
![GUI](https://img.shields.io/badge/Desktop%20GUI-PySide6%20%2B%20PyQtGraph-41CD52?logo=qt&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-NIST%20AM--Bench%202018-005EA2)
![Domain](https://img.shields.io/badge/Additive%20Manufacturing-LPBF%20%7C%20IN625-2E8B57)

A hybrid **data-driven Artificial Neural Network (ANN)** and **Physics-Informed Neural Network (PINN)** framework for predicting transient surface temperature fields during **Laser Powder Bed Fusion (LPBF)** metal additive manufacturing. Trained and evaluated on **202,748** preprocessed in-situ Short-Wave Infrared (SWIR) thermography measurements across 10 single-track scans from the **NIST AM-Bench 2018 (`AMB2018-02`)** benchmark on Nickel Superalloy 625 (IN625).

<p align="center">
  <img src="assets/surface_thermal_field.png" alt="LPBF Surface Thermal Field — ANN vs PINN" width="100%">
</p>

---

## Table of Contents

- [Overview & Physical Motivation](#overview--physical-motivation)
- [Problem Formulation](#problem-formulation)
- [Dataset & Experimental Setup](#dataset--experimental-setup)
- [6-Stage Data Preprocessing & Frame-Level Split](#6-stage-data-preprocessing--frame-level-split)
- [Methodology & Model Architecture](#methodology--model-architecture)
  - [1. Baseline Data-Driven ANN (`LPBFTemperatureANN`)](#1-baseline-data-driven-ann-lpbftemperatureann)
  - [2. Physics-Informed Neural Network (PINN) Fine-Tuning](#2-physics-informed-neural-network-pinn-fine-tuning)
- [Results & Discussion](#results--discussion)
- [Interactive Desktop GUI](#interactive-desktop-gui)
- [Getting Started & Usage](#getting-started--usage)
- [Tools & Tech Stack](#tools--tech-stack)
- [Challenges, Limitations & Future Scope](#challenges-limitations--future-scope)
- [Repository Structure](#repository-structure)
- [References](#references)

---

## Overview & Physical Motivation

In **Laser Powder Bed Fusion (LPBF)**, a high-energy laser beam selectively scans and melts thin layers of metal powder along programmed toolpaths:

$$\text{Powder Layer} \longrightarrow \text{Localized Laser Heating} \longrightarrow \text{Moving Melt Pool} \longrightarrow \text{Rapid Cooling \& Solidification}$$

Because the laser acts as a localized, rapidly moving heat source, the resulting surface temperature field is strongly transient and spatially non-uniform. Accurately predicting this thermal history is critical for process control and part qualification:

- **Melt-Pool Dynamics:** Peak temperatures and local spatial gradients govern melt-pool dimensions, wetting behavior, and keyhole or lack-of-fusion regimes.
- **Cooling & Solidification:** Local cooling rates directly control solidification microstructure, dendritic spacing, and phase evolution.
- **Thermal Gradients & Residual Stress:** Steep thermal gradients induce thermal strain, residual stress accumulation, part warpage, and micro-cracking.
- **Surrogate Speed vs. Physics Consistency:** High-fidelity Finite Element / CFD thermal simulations are computationally prohibitive for real-time monitoring, whereas purely data-driven models can violate heat-transfer laws outside measured regions. Combining experimental thermography with **Physics-Informed Machine Learning (PIML)** bridges fast neural inference with physical governing equations.

---

## Problem Formulation

The objective is to learn a continuous surrogate mapping from spatiotemporal coordinates, process settings, and instantaneous heat-source position to surface temperature:

$$T = f(x, y, t, v, P, h_x, h_y)$$

| Index | Column Name | Symbol | Description | Units / Range |
| :---: | :--- | :---: | :--- | :--- |
| `0` | `X_mm` | $x$ | Spatial coordinate along scan track | `0.017` – `12.216 mm` |
| `1` | `Y_mm` | $y$ | Localized transverse coordinate from track centerline | `-0.750` – `+0.794 mm` |
| `2` | `Relative_Time` | $t$ | Elapsed scan time | seconds (`s`) |
| `3` | `Scan_Speed_mm_s` | $v$ | Programmed laser scan speed | `400`, `800`, `1,200 mm/s` |
| `4` | `Laser_Power_W` | $P$ | Programmed laser power | `150`, `195 W` |
| `5` | `hotspot_x` | $h_x$ | Detected frame-level laser hotspot $X$-centroid | mm |
| `6` | `hotspot_y` | $h_y$ | Detected frame-level laser hotspot $Y$-centroid | mm |
| **Target** | `Temperature` | $T$ | Measured surface temperature | `545.1` – `1,195.3 °C` |

---

## Dataset & Experimental Setup

This study builds on the **NIST Additive Manufacturing Benchmark Test Series (`AMB2018-02`)** dataset (*In Situ Thermography of Single Scan Tracks Performed on Nickel Super Alloy 625*).

- **Substrate:** Bare Nickel-Based Superalloy 625 (IN625) plates, polished with 180-grit paper and bead-blasted with glass and aluminum-oxide media.
- **Thermal Imaging:** High-speed **Short-Wave Infrared (SWIR)** camera operating at **1,800 frames/s** with a sensor window of **360 × 127 pixels** (calibrated pixel resolution: **33.98 μm/px** along $X$, **51.95 μm/px** along $Y$ at a **44°** oblique viewing angle).
- **Consolidated Dataset:** **202,748** valid temperature observations across **10 single-track experiments (`Line01`–`Line10`)** and **328 thermal frames**:

| Case | Regime ID | Laser Power $P$ | Scan Speed $v$ | Tracks | Frames | Useful Points |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **A** | `P150_V400` | 150 W | 400 mm/s | 3 (`Line03`, `Line06`, `Line09`) | 179 | 107,352 |
| **B** | `P195_V800` | 195 W | 800 mm/s | 3 (`Line02`, `Line05`, `Line08`) | 72 | 49,922 |
| **C** | `P195_V1200` | 195 W | 1,200 mm/s | 4 (`Line01`, `Line04`, `Line07`, `Line10`) | 77 | 45,474 |
| **Total** | **All 3 Regimes** | — | — | **10 tracks** | **328** | **202,748** |

<p align="center">
  <img src="assets/experimental_setup.png" alt="NIST AM-Bench Substrate and Fixture Setup" width="49%">
  <img src="assets/scan_tracks_fov.png" alt="IR Camera Field of View and 10 Scan Tracks" width="49%">
</p>

---

## 6-Stage Data Preprocessing & Frame-Level Split

Raw high-speed SWIR thermography contains camera perspective distortion, track-to-track offsets, sensor floor cutoffs, and molten spatter ejecta. A structured pipeline prepares physically calibrated data:

1. **Data Consolidation:** Converts raw frame matrices into pixel-level spatiotemporal vectors, strips null background readings, and checks range limits.
2. **Hotspot Feature Extraction:** Identifies the centroid $(h_x, h_y)$ of the hottest melt-pool core ($T \ge 900\text{ }^\circ\text{C}$) in each frame to track instantaneous heat-source position.
3. **Positional, Calibration & Perspective Correction:** Applies physical pixel-to-mm resolution (`0.03398 mm/px` in $X$), aligns track centerlines ($y = 0$), and compensates for the **44° camera viewing angle**. Linear regression of hot-zone motion confirms a **mean measured-to-nominal scan speed ratio of `0.9990`** across all 10 tracks.
4. **Spatter & Blob Removal:** Filters detached high-temperature spatter streaks and isolated ejecta blobs above the scan centerline.
5. **Melt-Pool Symmetry Exploitation:** Mirrors clean half-track thermal profiles across the scan centerline to restore complete symmetric melt-pool coverage.
6. **Frame-Level Partitioning, Standardization & Regime Balancing:**
   - **Whole-Frame Split (`70% / 15% / 15%`, `SEED = 42`):** Entire thermal frames (`Frame_Key`) are kept intact within each subset so pixels from the same frame never leak across splits—yielding **228 training frames (`137,670` rows)**, **45 validation frames (`30,530` rows)**, and **55 test frames (`34,548` rows)**.
   - **Leakage-Free Scaling:** `StandardScaler` is fitted strictly on training inputs (`X_train`) and training temperatures (`y_train`).
   - **Balanced Mini-Batch Sampling:** An inverse-frequency PyTorch `WeightedRandomSampler` (`batch_size = 512`) equalizes sampling across `P150_V400`, `P195_V800`, and `P195_V1200`.

<p align="center">
  <img src="assets/hotspot_detection.png" alt="Automated Laser Hotspot Centroid Detection" width="49%">
  <img src="assets/symmetry_profile.png" alt="Symmetry-Corrected Melt Pool Thermal Field" width="49%">
</p>

<p align="center">
  <img src="assets/spatter_artifacts.png" alt="Spatter and Detached Blob Artifacts Before Filtering" width="49%">
  <img src="assets/hot_zone_velocity_check.png" alt="Hot-Zone Motion Sanity Check Across Line01-Line10" width="49%">
</p>

<p align="center">
  <img src="assets/melt_pool_animation.gif" alt="Transient LPBF Melt-Pool Progression" width="65%">
</p>

---

## Methodology & Model Architecture

### 1. Baseline Data-Driven ANN (`LPBFTemperatureANN`)

A deep fully connected **Multi-Layer Perceptron (MLP)** serves as the supervised temperature surrogate and provides warm-start initialization weights for PINN fine-tuning:

- **Network Topology:** `7 → 128 → 128 → 128 → 64 → 1` (**42,369 trainable parameters**).
- **Activation Function (`Tanh`):** Smooth and infinitely differentiable ($C^\infty$), enabling exact second-order spatial derivatives ($\partial^2 T / \partial x^2$, $\partial^2 T / \partial y^2$) via `torch.autograd` during PINN training while providing zero-centered activations.
- **Optimization:** Trained with **Adam** (`lr = 1e-3`, `batch_size = 512`) minimizing normalized **MSE**, with early stopping (`patience = 50`), converging at **Epoch 127** (`best_val_loss = 0.04012`).

<p align="center">
  <img src="assets/ann_architecture.png" alt="7-128-128-128-64-1 Deep ANN Architecture" width="75%">
</p>

---

### 2. Physics-Informed Neural Network (PINN) Fine-Tuning

Starting from the best pre-trained ANN checkpoint, the PINN fine-tunes all network weights (`lr = 2e-4`) by embedding an **effective 2D transient heat-conduction PDE** into the loss function:

$$\mathcal{R}(x, y, t) = \frac{dT}{dt} - \alpha_{\text{eff}} \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} \right) - q(x, y, t) + \beta_{\text{eff}} (T - T_{\text{amb}}) = 0$$

- **Total Time Derivative Along Moving Hotspot Trajectory:** Because the network is conditioned on time-varying hotspot coordinates $(h_x(t), h_y(t))$, the physical temporal derivative accounts for hotspot motion via the chain rule (with $\dot{h}_x, \dot{h}_y$ computed from training-frame finite differences):

$$\frac{dT}{dt} = \frac{\partial T}{\partial t} + \dot{h}_x \frac{\partial T}{\partial h_x} + \dot{h}_y \frac{\partial T}{\partial h_y}$$

- **Moving Gaussian Laser Source:**

$$q(x, y, t) = A \left( \frac{P}{P_{\text{ref}}} \right) \exp\left( -2 \frac{(x - h_x)^2 + (y - h_y)^2}{r_0^2} \right)$$

- **Composite Physics-Informed Objective:** All physical derivatives are mapped from standardized network coordinates back to physical units (`mm`, `s`, `°C`) using exact `StandardScaler` chain-rule factors and normalized by `RESIDUAL_SCALE_K_S`:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \lambda_{\text{physics}} \mathcal{L}_{\text{physics}}, \qquad \mathcal{L}_{\text{physics}} = \frac{1}{M} \sum_{j=1}^{M} \left( \frac{\mathcal{R}_j}{R_{\text{scale}}} \right)^2$$

| PINN Parameter | Symbol | Value | Units |
| :--- | :---: | :---: | :--- |
| Effective thermal diffusivity | $\alpha_{\text{eff}}$ | `4.0` | $\text{mm}^2/\text{s}$ |
| Effective substrate cooling coefficient | $\beta_{\text{eff}}$ | `250.0` | $\text{s}^{-1}$ |
| Ambient temperature | $T_{\text{amb}}$ | `25.0` | $^\circ\text{C}$ |
| Effective Gaussian source radius | $r_0$ | `0.30` | $\text{mm}$ |
| Source amplitude | $A$ | `2.0 × 10⁶` | $\text{K/s}$ |
| Reference laser power | $P_{\text{ref}}$ | `195.0` | $\text{W}$ |
| Residual normalization scale | $R_{\text{scale}}$ | `1.0 × 10⁵` | $\text{K/s}$ |
| Physics penalty weight | $\lambda_{\text{physics}}$ | `0.01` | dimensionless |
| Fine-tuning batch sizes (Data / Physics) | — | `512` / `128` | points / step |

---

## Results & Discussion

### Baseline ANN Accuracy Across Process Regimes (55 Unseen Test Frames)

| Process Condition | Power / Speed | Test Points | MAE (°C) | RMSE (°C) | $R^2$ Score | Within ±10 °C | Within ±20 °C |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P150_V400`** (Case A) | 150 W / 400 mm/s | 15,538 | 16.92 | 34.54 | 0.9548 | 51.05% | 78.51% |
| **`P195_V800`** (Case B — Best) | 195 W / 800 mm/s | 10,122 | **13.03** | **21.08** | **0.9813** | **56.21%** | **82.84%** |
| **`P195_V1200`** (Case C) | 195 W / 1,200 mm/s | 8,888 | 17.51 | 27.16 | 0.9671 | 47.38% | 72.12% |
| **Overall Test Set** | **All 3 Regimes** | **34,548** | **15.93** | **29.27** | **0.9653** | **51.62%** | **78.13%** |

> **Overall ANN Tolerance Breakdown:** `28.22%` within **±5 °C** · `51.62%` within **±10 °C** · `78.13%` within **±20 °C** · `87.95%` within **±30 °C**.

<p align="center">
  <img src="assets/ann_training_curve.png" alt="ANN Training and Validation Convergence" width="49%">
  <img src="assets/pinn_training_history.png" alt="PINN Fine-Tuning Loss History" width="49%">
</p>

---

### Baseline ANN vs. Physics-Informed Fine-Tuning (PINN, $\lambda = 0.01$)

| Metric / Regime | Data-Driven ANN | PINN (2D Effective PDE, $\lambda = 0.01$) | Observation |
| :--- | :---: | :---: | :--- |
| **Overall MAE** | **15.93 °C** | 27.23 °C | +11.30 °C accuracy–physics trade-off |
| **Overall RMSE** | **29.27 °C** | 44.11 °C | Higher variance near steep hotspot peak |
| **Overall $R^2$** | **0.9653** | 0.9212 | Strong global variance capture in both models |
| **`P150_V400` MAE / $R^2$** | 16.92 °C / 0.9548 | 28.44 °C / 0.9184 | Low-power regime |
| **`P195_V800` MAE / $R^2$** | 13.03 °C / 0.9813 | 24.84 °C / 0.9365 | Best-performing regime for both models |
| **`P195_V1200` MAE / $R^2$** | 17.51 °C / 0.9671 | 27.83 °C / 0.9074 | High-speed scan regime |

<p align="center">
  <img src="assets/ann_vs_pinn_parity.png" alt="Predicted vs Experimental Temperature — ANN vs PINN" width="100%">
</p>

<p align="center">
  <img src="assets/error_distribution.png" alt="ANN vs PINN Temperature Prediction Error Distribution" width="75%">
</p>

---

### Spatial Thermal-Field & Profile Comparison (`Line05`, `P = 195 W`, `v = 800 mm/s`, `t = 5.0 ms`)

<p align="center">
  <img src="assets/measured_vs_predicted_maps.png" alt="NIST Measured vs ANN vs PINN Thermal Maps" width="100%">
</p>

<p align="center">
  <img src="assets/temperature_profile_x.png" alt="Temperature Profile Along Scan Direction X" width="80%">
</p>

#### Key Findings

- **Spatial Continuity & Melt-Pool Reconstruction:** Both the ANN (`MAE = 8.01 °C` on `Line05` at `5.0 ms`) and PINN reproduce the moving laser hotspot, steep leading-edge heating, and elongated trailing cooling wake observed in NIST thermography.
- **Physical Regularization vs. Point-Wise Error:** Enforcing the 2D heat equation lowers PDE residual error (`52.56 → 10.74`) and produces smoother spatial temperature fields and gradients.
- **Why Simplified Physics Introduces a Point-Wise Trade-Off:**
  1. The reduced 2D constant-property PDE omits latent heat of fusion/vaporization, Marangoni melt-pool convection, and temperature-dependent IN625 properties at high temperatures.
  2. In the raw preprocessed workbook, `Y_mm` is expressed in localized track coordinates (`±0.75 mm`) while `hotspot_y` retains global camera coordinates (`1.16–7.89 mm`), misaligning the analytical Gaussian heat source relative to the local $y = 0$ centerline—explicitly flagged by diagnostic checks in the code.

---

## Interactive Desktop GUI

To explore predictions interactively without re-running training, the project includes a standalone **PySide6 + PyQtGraph** desktop application ([`gui/LPBF_EPIC_GUI.py`](gui/LPBF_EPIC_GUI.py)) backed by a portable exported inference bundle ([`gui/gui_bundle/`](gui/gui_bundle/)).

<p align="center">
  <img src="assets/gui_dashboard_main.png" alt="LPBF Desktop GUI — Side-by-Side Thermal Field Viewer" width="100%">
</p>

<p align="center">
  <img src="assets/gui_dashboard_profiles.png" alt="LPBF Desktop GUI — Interactive Spatial Probe and X/Y/Time Profiles" width="100%">
</p>

### Key Capabilities

- **Self-Contained Inference Bundle:** Loads pre-trained `ANN` and `PINN` weights, exact `StandardScaler` parameters (`models.pt`), frame hotspot histories (`frames.csv`), and compressed experimental frames (`observations.csv.gz`) directly on CPU or GPU.
- **Process & Frame Playback Controls:** Snap between the three experimental power–velocity regimes (`150 W / 400 mm/s`, `195 W / 800 mm/s`, `195 W / 1,200 mm/s`), switch across tracks (`Line01`–`Line10`), scrub millisecond timestamps, or animate melt-pool motion (`Play / Pause`, step forward/backward).
- **Live Pixel-Exact Comparison:** Evaluates both neural models at the exact observed SWIR camera pixel lattice, displaying real-time frame KPIs (**Measured peak**, **ANN RMSE**, **PINN RMSE**) alongside synchronized `Measured`, `ANN`, and `PINN` thermal maps.
- **Interactive Spatial Probe & Export:** Left-clicking any point on the thermal map places a synchronized `+` probe and plots live **X profile**, **Y profile**, and **Temperature history** curves, with one-click CSV data export and high-resolution (2400 px) PNG figure export.

---

## Getting Started & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the Desktop Prediction GUI

Run directly from the terminal using the included `gui_bundle`:

```bash
python gui/LPBF_EPIC_GUI.py --device auto
```

### 3. Interactive Notebook (Google Colab / Jupyter)

Open [`notebooks/LPBF_ANN_PINN_7Input_Hotspots.ipynb`](notebooks/LPBF_ANN_PINN_7Input_Hotspots.ipynb) in Jupyter or Google Colab (GPU runtime recommended). All 35 cells—including dataset verification, hot-zone velocity checks, ANN training, PINN `autograd` fine-tuning, and full 2D field visualization—include preserved execution outputs for inspection.

### 4. Modular CLI Training Script

Place `LPBF_MASTER_MODEL_DATA_MIRRORED_WITH_HOTSPOTS.xlsx` in `data/raw/` and run:

```bash
python -m src.train_eval --workbook data/raw/LPBF_MASTER_MODEL_DATA_MIRRORED_WITH_HOTSPOTS.xlsx --output-dir outputs
```

---

## Tools & Tech Stack

| Category | Tools & Libraries | Purpose |
| :--- | :--- | :--- |
| **Language** | `Python 3` | End-to-end preprocessing, modeling, evaluation, and visualization |
| **Deep Learning & Autograd** | `PyTorch` (`torch.nn`, `torch.autograd`, `WeightedRandomSampler`) | 42,369-parameter MLP, balanced regime sampling, higher-order PDE derivatives |
| **Data Processing** | `NumPy`, `Pandas`, `OpenPyXL`, `SciPy` | Multi-sheet workbook ingestion, hotspot velocity gradients, coordinate checks |
| **Scaling & Evaluation** | `Scikit-Learn` (`StandardScaler`, `metrics`) | Leakage-free feature/target standardization, MAE / RMSE / $R^2$ evaluation |
| **Visualization** | `Matplotlib`, `PyQtGraph` | Parity plots, log-loss histories, error histograms, and real-time 2D thermal maps |
| **Desktop Interface** | `PySide6` (`Qt for Python`) | Interactive desktop viewer for frame playback, spatial probing, and CSV/PNG export |
| **Execution Environment** | `Google Colab (Tesla T4 GPU)` / `VS Code` | GPU-accelerated training and local desktop inference |

---

## Challenges, Limitations & Future Scope

- **Hotspot-Y Coordinate Registration:** Registering `hotspot_y` into the same local track coordinate frame (`y ≈ 0 mm`) as `Y_mm` will directly align the analytical Gaussian laser heat source with the melt-pool centerline during PINN residual evaluation.
- **Track-Wise Holdouts:** Extending from whole-frame holdouts (`55` unseen frames) to full **track-wise holdouts** will benchmark cross-track generalization more strictly.
- **Richer Melt-Pool Physics:** Incorporating 3D conduction, temperature-dependent thermophysical properties $k(T), c_p(T)$, latent heat of phase change, and camera saturation handling near peak temperatures.

---

## Repository Structure

```text
Physics-Informed-Thermal-LPBF/
├── assets/                                            # Plots, architecture diagrams, thermal maps & GIF
│   ├── ann_architecture.png
│   ├── ann_training_curve.png
│   ├── ann_vs_pinn_parity.png
│   ├── error_distribution.png
│   ├── experimental_setup.png
│   ├── gui_dashboard_main.png
│   ├── gui_dashboard_profiles.png
│   ├── hot_zone_velocity_check.png
│   ├── hotspot_detection.png
│   ├── measured_vs_predicted_maps.png
│   ├── melt_pool_animation.gif
│   ├── pinn_training_history.png
│   ├── scan_tracks_fov.png
│   ├── spatter_artifacts.png
│   ├── surface_thermal_field.png
│   ├── symmetry_profile.png
│   └── temperature_profile_x.png
├── data/
│   └── README.md                                      # NIST AM-Bench AMB2018-02 schema & setup notes
├── gui/                                               # Standalone PySide6 + PyQtGraph desktop application
│   ├── LPBF_EPIC_GUI.py                               # Interactive thermal-field & profile viewer
│   ├── epic_model.py                                  # Portable 7-input inference & bundle loader
│   └── gui_bundle/                                    # Saved ANN/PINN weights, scalers & frame data
│       ├── frames.csv
│       ├── metadata.json
│       ├── models.pt
│       └── observations.csv.gz
├── notebooks/
│   └── LPBF_ANN_PINN_7Input_Hotspots.ipynb            # Full Colab notebook with executed outputs & plots
├── src/
│   ├── __init__.py
│   ├── model.py                                       # LPBFTemperatureANN (7->128->128->128->64->1)
│   ├── physics.py                                     # 2D PDE residual, Gaussian source & autograd logic
│   └── train_eval.py                                  # Standalone CLI training & evaluation pipeline
├── .gitignore                                         # Excludes virtualenvs, raw workbooks, checkpoints, PPTX
├── requirements.txt                                   # Python scientific, Excel & PyTorch dependencies
└── README.md                                          # Project documentation, theory, code guide & results
```

---

## References

1. **Heigel, J. C. (2019).** *In Situ Thermography of Single Scan Tracks Performed on Nickel Super Alloy 625 for the 2018 Additive Manufacturing Benchmark Test Series (AM-Bench 2018).* National Institute of Standards and Technology (NIST). https://www.nist.gov/ambench/amb2018-02-description
2. **Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019).** *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics, 378, 686–707.
