"""Reduced 2D transient heat-transfer PDE residual and moving Gaussian laser source for PINN training."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .model import FEATURE_INDEX


@dataclass(frozen=True)
class PINNPhysicsConfig:
    """Effective 2D surface heat-transfer and Gaussian laser parameters for IN625."""

    alpha_eff_mm2_s: float = 4.0
    beta_eff_s: float = 250.0
    ambient_c: float = 25.0
    source_radius_mm: float = 0.30
    source_amplitude_k_s: float = 2.0e6
    reference_power_w: float = 195.0
    residual_scale_k_s: float = 1.0e5
    lambda_physics: float = 0.01


def compute_hotspot_velocities(train_df: pd.DataFrame) -> np.ndarray:
    """Estimate frame-by-frame hotspot velocities (dhx/dt, dhy/dt) per experiment using finite differences."""
    df_reset = train_df.reset_index(drop=True)
    hotspot_rates = np.empty((len(df_reset), 2), dtype=np.float32)

    for experiment, rows in df_reset.groupby("Experiment", sort=False):
        frame_centres = (
            rows[["Frame_Key", "Relative_Time", "hotspot_x", "hotspot_y"]]
            .drop_duplicates()
            .sort_values("Relative_Time")
        )
        times = frame_centres["Relative_Time"].to_numpy(dtype=np.float64)
        if len(times) < 2 or np.any(np.diff(times) <= 0):
            raise ValueError(f"{experiment}: need at least two strictly increasing frame timestamps.")

        edge_order = 2 if len(times) > 2 else 1
        rates = np.column_stack(
            [
                np.gradient(
                    frame_centres[col].to_numpy(dtype=np.float64),
                    times,
                    edge_order=edge_order,
                )
                for col in ("hotspot_x", "hotspot_y")
            ]
        )
        rate_lookup = dict(zip(frame_centres["Frame_Key"], rates))
        hotspot_rates[rows.index.to_numpy()] = np.vstack(
            [rate_lookup[key] for key in rows["Frame_Key"]]
        )

    return hotspot_rates


def gaussian_source(x_physical: torch.Tensor, cfg: PINNPhysicsConfig) -> torch.Tensor:
    """Evaluate moving Gaussian laser heat source q(x, y, t) in K/s centered at (hotspot_x, hotspot_y)."""
    x = x_physical[:, FEATURE_INDEX["X_mm"]]
    y = x_physical[:, FEATURE_INDEX["Y_mm"]]
    power = x_physical[:, FEATURE_INDEX["Laser_Power_W"]]
    hx = x_physical[:, FEATURE_INDEX["hotspot_x"]]
    hy = x_physical[:, FEATURE_INDEX["hotspot_y"]]

    distance_sq = (x - hx).square() + (y - hy).square()
    return (
        cfg.source_amplitude_k_s
        * (power / cfg.reference_power_w)
        * torch.exp(-2.0 * distance_sq / (cfg.source_radius_mm ** 2))
    )


def physics_residual(
    pinn_model: nn.Module,
    x_scaled: torch.Tensor,
    hotspot_velocity: torch.Tensor,
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    y_mean: float,
    y_std: float,
    cfg: PINNPhysicsConfig,
) -> torch.Tensor:
    """Compute normalized 2D transient heat-equation residual via PyTorch autograd."""
    x_in = x_scaled.detach().clone().requires_grad_(True)

    t_norm = pinn_model(x_in)
    t_c = t_norm * y_std + y_mean
    x_physical = x_in * x_std + x_mean

    first = torch.autograd.grad(
        outputs=t_c,
        inputs=x_in,
        grad_outputs=torch.ones_like(t_c),
        create_graph=True,
        retain_graph=True,
    )[0]

    # Total time derivative along the moving hotspot trajectory:
    # dT/dt = dT/dt_explicit + (dhx/dt)*(dT/dhx) + (dhy/dt)*(dT/dhy)
    t_t = (
        first[:, 2:3] / x_std[2]
        + (first[:, 5:6] / x_std[5]) * hotspot_velocity[:, 0:1]
        + (first[:, 6:7] / x_std[6]) * hotspot_velocity[:, 1:2]
    )

    second_x = torch.autograd.grad(
        outputs=first[:, 0:1],
        inputs=x_in,
        grad_outputs=torch.ones_like(first[:, 0:1]),
        create_graph=True,
        retain_graph=True,
    )[0][:, 0:1]

    second_y = torch.autograd.grad(
        outputs=first[:, 1:2],
        inputs=x_in,
        grad_outputs=torch.ones_like(first[:, 1:2]),
        create_graph=True,
        retain_graph=True,
    )[0][:, 1:2]

    t_xx = second_x / (x_std[0] ** 2)
    t_yy = second_y / (x_std[1] ** 2)

    source = gaussian_source(x_physical, cfg).reshape(-1, 1)
    cooling = cfg.beta_eff_s * (t_c - cfg.ambient_c)

    residual = t_t - cfg.alpha_eff_mm2_s * (t_xx + t_yy) - source + cooling
    return residual / cfg.residual_scale_k_s
