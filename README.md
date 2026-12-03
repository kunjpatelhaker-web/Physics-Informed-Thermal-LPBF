# Physics-Informed Machine Learning for Transient Thermal Prediction in LPBF

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Autograd%20%26%20PINNs-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-NIST%20AM--Bench%202018-005EA2)
![Domain](https://img.shields.io/badge/Additive%20Manufacturing-LPBF%20%7C%20IN625-2E8B57)

A hybrid **data-driven Artificial Neural Network (ANN)** and **Physics-Informed Neural Network (PINN)** framework for predicting transient surface temperature fields during **Laser Powder Bed Fusion (LPBF)** metal additive manufacturing. Trained and evaluated on high-speed in-situ Short-Wave Infrared (SWIR) thermography from the **NIST AM-Bench 2018 (`AMB2018-02`)** single-track benchmark on Nickel Superalloy 625 (IN625).

<p align="center">
  <img src="assets/surface_thermal_field.png" alt="LPBF Surface Thermal Field — ANN vs PINN" width="100%">
</p>

---

## Table of Contents

- [Overview & Physical Motivation](#overview--physical-motivation)
- [Problem Formulation](#problem-formulation)
- [Dataset & Experimental Setup](#dataset--experimental-setup)
- [6-Stage Data Preprocessing Pipeline](#6-stage-data-preprocessing-pipeline)
- [Methodology & Model Architecture](#methodology--model-architecture)
  - [1. Baseline Data-Driven ANN](#1-baseline-data-driven-ann)
  - [2. Physics-Informed Neural Network (PINN) Fine-Tuning](#2-physics-informed-neural-network-pinn-fine-tuning)
- [Results & Discussion](#results--discussion)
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

$$T = f(x, y, t, P, v, h_x, h_y)$$

| Role | Symbol | Feature | Units / Scaling |
| :--- | :---: | :--- | :--- |
| **Input** | $x$ | Spatial $X$-coordinate along scan direction | Scaled coordinate (mm → Min-Max) |
| **Input** | $y$ | Transverse $Y$-coordinate across track | Scaled coordinate (mm → Min-Max) |
| **Input** | $t$ | Elapsed scan time | ms / scaled time |
| **Input** | $P$ | Programmed laser power | W (Watts) |
| **Input** | $v$ | Programmed laser scan speed | mm/s |
| **Input** | $h_x$ | Detected laser hotspot $X$-centroid | Scaled coordinate |
| **Input** | $h_y$ | Detected laser hotspot $Y$-centroid | Scaled coordinate |
| **Output** | $T$ | Surface temperature | °C |

---

## Dataset & Experimental Setup

This study builds on the **NIST Additive Manufacturing Benchmark Test Series (`AMB2018-02`)** dataset (*In Situ Thermography of Single Scan Tracks Performed on Nickel Super Alloy 625*).

- **Substrate:** Bare Nickel-Based Superalloy 625 (IN625) plates, polished with 180-grit paper and bead-blasted with glass and aluminum-oxide media.
- **Thermal Imaging:** High-speed **Short-Wave Infrared (SWIR)** camera operating at **1,800 frames/s** with a sensor window of **360 × 127 pixels** (pixel size: **34 μm × 49 μm**, oblique viewing angle: **44°**).
- **Process Matrix:** 10 single-track laser scans spanning three distinct power–velocity regimes:

| Case | Regime ID | Laser Power $P$ (W) | Scan Speed $v$ (mm/s) | Replications |
| :---: | :--- | :---: | :---: | :---: |
| **A** | `P150_V400` | 150 | 400 | 3 tracks |
| **B** | `P195_V800` | 195 | 800 | 3 tracks |
| **C** | `P195_V1200` | 195 | 1,200 | 4 tracks |

<p align="center">
  <img src="assets/experimental_setup.png" alt="NIST AM-Bench Substrate and Fixture Setup" width="49%">
  <img src="assets/scan_tracks_fov.png" alt="IR Camera Field of View and 10 Scan Tracks" width="49%">
</p>

---

## 6-Stage Data Preprocessing Pipeline

Raw high-speed SWIR thermography contains camera perspective distortion, track-to-track offsets, sensor floor cutoffs, and molten spatter ejecta. A structured six-stage pipeline converts raw image frames into clean, physically aligned training samples:

1. **Data Consolidation:** Converts raw frame matrices into isolated pixel-level spatiotemporal vectors, strips null/uncalibrated background pixels, and validates physical range bounds.
2. **Hotspot Feature Extraction:** Locates the centroid $(h_x, h_y)$ of the hottest melt-pool core in every frame and attaches it as a global conditioning feature representing instantaneous laser position.
3. **Positional & Perspective Correction:** Collapses multi-track $y$-offsets onto a unified local track centerline ($y = 0$), corrects horizontal scan tilt, aligns initial $x$-centroids, and rescales the $y$-axis to compensate for the **44° camera viewing angle**.
4. **Spatter & Blob Removal:** Filters detached high-temperature spatter streaks and isolated ejecta blobs appearing away from the melt-pool centerline.
5. **Melt-Pool Symmetry Exploitation:** Exploits transverse thermal symmetry of single-track scans (away from substrate edges) to mirror clean half-profiles across the centerline, restoring complete melt-pool coverage.
6. **Coordinate Normalization & Partitioning:** Applies **Min-Max scaling** to spatial coordinates so $x$ and $y$ span comparable numerical ranges (improving optimization conditioning), followed by a **70% Train / 15% Validation / 15% Test** split (`random_state = 42`, yielding **34,548** held-out test measurements).

<p align="center">
  <img src="assets/hotspot_detection.png" alt="Automated Laser Hotspot Centroid Detection" width="49%">
  <img src="assets/symmetry_profile.png" alt="Symmetry-Corrected Melt Pool Thermal Field" width="49%">
</p>

<p align="center">
  <img src="assets/spatter_artifacts.png" alt="Spatter and Detached Blob Artifacts Before Filtering" width="60%">
</p>

<p align="center">
  <img src="assets/melt_pool_animation.gif" alt="Transient LPBF Melt-Pool Progression" width="65%">
</p>

---

## Methodology & Model Architecture

### 1. Baseline Data-Driven ANN

A deep fully connected **Multi-Layer Perceptron (MLP)** serves as the baseline temperature surrogate and provides warm-start initialization weights for physics-informed training:

- **Network Topology:** `7 → 128 → 128 → 128 → 64 → 1` (4 hidden layers + linear continuous output).
- **Activation Function (`Tanh`):**
  - *Smooth & Infinitely Differentiable ($C^\infty$):* Essential for computing non-zero second-order spatial derivatives ($\partial^2 T / \partial x^2$, $\partial^2 T / \partial y^2$) via automatic differentiation during PINN fine-tuning (unlike `ReLU`, whose second derivative vanishes).
  - *Zero-Centered & Strong Gradients:* Maps activations to $(-1, 1)$ with steeper gradients than sigmoid, aiding multi-layer convergence.
- **Optimization:** Trained with the **Adam** optimizer (combining momentum and adaptive per-parameter learning rates) minimizing **Mean Squared Error (MSE)** loss, reaching optimal validation performance at **Epoch 127**.

<p align="center">
  <img src="assets/ann_architecture.png" alt="7-128-128-128-64-1 Deep ANN Architecture" width="75%">
</p>

---

### 2. Physics-Informed Neural Network (PINN) Fine-Tuning

To enforce physical consistency beyond pure point-wise interpolation, the pre-trained ANN is fine-tuned by embedding a **reduced 2D transient heat-transfer partial differential equation (PDE)** directly into the training objective:

$$\mathcal{R}(x, y, t) = \frac{\partial T}{\partial t} - \alpha_{\text{eff}} \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} \right) - q(x, y, t) + \beta_{\text{eff}} (T - T_{\text{amb}}) = 0$$

where:
- $\dfrac{\partial T}{\partial t}$ is the transient rate of temperature change,
- $\alpha_{\text{eff}} \left( \dfrac{\partial^2 T}{\partial x^2} + \dfrac{\partial^2 T}{\partial y^2} \right)$ models effective in-plane conductive thermal diffusion,
- $\beta_{\text{eff}} (T - T_{\text{amb}})$ captures simplified convective/radiative surface cooling and out-of-plane heat dissipation toward ambient temperature $T_{\text{amb}}$,
- $q(x, y, t)$ is an **effective moving Gaussian laser heat source** centered at the tracked hotspot $(h_x, h_y)$ with laser power scaling $P / P_{\text{ref}}$ and characteristic beam radius $r_0$:

$$q(x, y, t) = A \left( \frac{P}{P_{\text{ref}}} \right) \exp\left( -2 \frac{(x - h_x)^2 + (y - h_y)^2}{r_0^2} \right)$$

#### Composite Loss Function

First- and second-order spatiotemporal derivatives ($\partial T / \partial t$, $\partial^2 T / \partial x^2$, $\partial^2 T / \partial y^2$) are evaluated exactly at collocation points via **PyTorch automatic differentiation (`torch.autograd`)**. Training minimizes a weighted sum of supervised data loss and squared PDE residual loss:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \lambda_{\text{physics}} \mathcal{L}_{\text{physics}}$$

$$\mathcal{L}_{\text{data}} = \frac{1}{N} \sum_{i=1}^{N} \left( \hat{T}_i - T_i \right)^2, \qquad \mathcal{L}_{\text{physics}} = \frac{1}{M} \sum_{j=1}^{M} \mathcal{R}(x_j, y_j, t_j)^2$$

where $\lambda_{\text{physics}}$ (`0.001`–`0.01`) balances empirical data fidelity against physical heat-dissipation constraints, allowing physics penalties even in regions where ground-truth thermography is sparse or unavailable.

---

## Results & Discussion

### Baseline ANN Accuracy Across Process Regimes

| Process Condition | Power / Speed | Test Points | MAE (°C) | RMSE (°C) | $R^2$ Score | Within ±20 °C |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P150_V400`** (Case A) | 150 W / 400 mm/s | 15,538 | 16.92 | 34.54 | 0.9548 | 78.51% |
| **`P195_V800`** (Case B — Best) | 195 W / 800 mm/s | 10,122 | **13.03** | **21.08** | **0.9813** | **82.84%** |
| **`P195_V1200`** (Case C) | 195 W / 1,200 mm/s | 8,888 | 17.51 | 27.16 | 0.9671 | 72.12% |
| **Overall Test Set** | **All 3 Regimes** | **34,548** | **15.93** | **29.27** | **0.9653** | **78.13%** |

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

### Spatial Thermal-Field & Profile Comparison

<p align="center">
  <img src="assets/measured_vs_predicted_maps.png" alt="NIST Measured vs ANN vs PINN Thermal Maps" width="100%">
</p>

<p align="center">
  <img src="assets/temperature_profile_x.png" alt="Temperature Profile Along Scan Direction X" width="80%">
</p>

#### Key Findings

- **Spatial Continuity & Melt-Pool Reconstruction:** Both the ANN and PINN accurately capture the moving laser hotspot, steep leading-edge heating, and elongated trailing cooling wake observed in NIST thermography.
- **Physical Regularization vs. Point-Wise Error:** Enforcing the 2D heat equation substantially decreases PDE residual violations and yields smoother, physically consistent temperature fields and spatial gradients—useful when extrapolating beyond sensor coverage.
- **Why Simplified Physics Introduces a Point-Wise Trade-Off:** The reduced 2D constant-property PDE omits latent heat of melting/vaporization, Marangoni thermocapillary convection inside the molten pool, strongly non-linear temperature-dependent properties of IN625 at high temperatures, and slight offsets between local frame coordinates and true laser beam incidence.

---

## Tools & Tech Stack

| Category | Tools & Libraries | Purpose |
| :--- | :--- | :--- |
| **Language** | `Python 3` | End-to-end preprocessing, modeling, and visualization |
| **Deep Learning & Autograd** | `PyTorch` (`torch.nn`, `torch.autograd`, `torch.optim`) | MLP architecture, Adam optimization, higher-order spatiotemporal PDE derivatives |
| **Data Processing** | `NumPy`, `Pandas`, `SciPy` | Frame consolidation, hotspot centroid detection, geometric tilt/angle correction, spatter filtering |
| **Scaling & Evaluation** | `Scikit-Learn` | Min-Max coordinate normalization, train/val/test splitting, MAE / RMSE / $R^2$ metrics |
| **Visualization** | `Matplotlib` | Parity plots, loss histories, error histograms, 2D thermal fields, and scan animations |
| **Interactive Environment** | `Jupyter Notebook` / `Google Colab` | Iterative experimentation and GPU-accelerated training |

---

## Challenges, Limitations & Future Scope

- **Track-Wise Generalization:** Random row-level splitting (`70 / 15 / 15`) can place temporally adjacent frames from the same scan track across train and test subsets; evaluating full **track-wise or regime-wise holdouts** provides a stricter test of out-of-distribution generalization.
- **High-Temperature Sensor Saturation & Spatter:** SWIR camera saturation near peak melt-pool temperatures and stochastic spatter emission introduce irreducible measurement noise near the hotspot core.
- **Richer Melt-Pool Physics:** Extending the PDE residual to 3D conduction with temperature-dependent thermal conductivity $k(T)$, specific heat $c_p(T)$, latent heat of fusion, and explicit radiative/convective boundary conditions will narrow the gap between PDE satisfaction and point-wise accuracy.

---

## Repository Structure

```text
Physics-Informed-Thermal-LPBF/
├── assets/                          # Figures, architecture diagrams, thermal maps, and animations
│   ├── experimental_setup.png
│   ├── scan_tracks_fov.png
│   ├── hotspot_detection.png
│   ├── spatter_artifacts.png
│   ├── symmetry_profile.png
│   ├── melt_pool_animation.gif
│   ├── ann_architecture.png
│   ├── ann_training_curve.png
│   ├── pinn_training_history.png
│   ├── ann_vs_pinn_parity.png
│   ├── error_distribution.png
│   ├── surface_thermal_field.png
│   ├── measured_vs_predicted_maps.png
│   └── temperature_profile_x.png
├── data/
│   └── README.md                    # NIST AM-Bench AMB2018-02 benchmark overview & setup notes
├── .gitignore                       # Excludes virtualenvs, raw datasets, checkpoints, and slide decks
├── requirements.txt                 # Core Python scientific & PyTorch dependencies
└── README.md                        # Project documentation, theory, methodology, and results
```

---

## References

1. **Heigel, J. C. (2019).** *In Situ Thermography of Single Scan Tracks Performed on Nickel Super Alloy 625 for the 2018 Additive Manufacturing Benchmark Test Series (AM-Bench 2018).* National Institute of Standards and Technology (NIST). https://www.nist.gov/ambench/amb2018-02-description
2. **Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019).** *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics, 378, 686–707.
