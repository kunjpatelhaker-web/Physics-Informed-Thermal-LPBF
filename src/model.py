"""Baseline 7-input Multi-Layer Perceptron (ANN) architecture and inference helpers."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

FEATURES: list[str] = [
    "X_mm",
    "Y_mm",
    "Relative_Time",
    "Scan_Speed_mm_s",
    "Laser_Power_W",
    "hotspot_x",
    "hotspot_y",
]

FEATURE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(FEATURES)}
TARGET: str = "Temperature"


class LPBFTemperatureANN(nn.Module):
    """Fully connected Tanh MLP (7 -> 128 -> 128 -> 128 -> 64 -> 1) for LPBF surface temperature."""

    def __init__(self, in_features: int = len(FEATURES)) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def predict_temperature_c(
    network: nn.Module,
    x_scaled: np.ndarray,
    y_mean: float,
    y_std: float,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    """Run batched forward pass on standardized inputs and return temperatures in degrees C."""
    network.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(x_scaled), batch_size):
            xb = torch.as_tensor(
                x_scaled[start : start + batch_size],
                dtype=torch.float32,
                device=device,
            )
            preds.append(network(xb).cpu().numpy())
    pred_norm = np.vstack(preds).ravel()
    return pred_norm * y_std + y_mean
