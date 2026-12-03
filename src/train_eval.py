"""End-to-end local training and evaluation script for the 7-input LPBF ANN and PINN models."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import random
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .model import FEATURES, TARGET, LPBFTemperatureANN, predict_temperature_c
from .physics import PINNPhysicsConfig, compute_hotspot_velocities, physics_residual

SHEETS = ["P150_V400", "P195_V800", "P195_V1200"]
X_RESOLUTION_MM = 0.03398
Y_RESOLUTION_MM = 0.05195


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_master_workbook(workbook_path: Path) -> pd.DataFrame:
    frames = []
    for sheet in SHEETS:
        temp_df = pd.read_excel(workbook_path, sheet_name=sheet)
        temp_df["Condition"] = sheet
        frames.append(temp_df)
    df = pd.concat(frames, ignore_index=True)

    if "Frame_Index" in df.columns:
        df["Frame_Key"] = (
            df["Experiment"].astype(str)
            + "_F"
            + df["Frame_Index"].astype(int).astype(str).str.zfill(3)
        )

    if "X_Pixel" in df.columns and "Y_Pixel" in df.columns:
        df["X_mm"] = df["X_Pixel"] * X_RESOLUTION_MM
    elif df["X_mm"].max() > 15.0:
        df["X_mm"] = df["X_mm"] * (X_RESOLUTION_MM / Y_RESOLUTION_MM)

    return df


def split_by_frame(
    df: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_frames, val_frames, test_frames = [], [], []

    for experiment in sorted(df["Experiment"].unique()):
        exp_frames = df.loc[df["Experiment"] == experiment, "Frame_Key"].unique().copy()
        rng.shuffle(exp_frames)
        n = len(exp_frames)
        n_train = max(1, int(0.70 * n))
        n_val = max(1, int(0.15 * n))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        train_frames.extend(exp_frames[:n_train])
        val_frames.extend(exp_frames[n_train : n_train + n_val])
        test_frames.extend(exp_frames[n_train + n_val :])

    return (
        df[df["Frame_Key"].isin(train_frames)].copy(),
        df[df["Frame_Key"].isin(val_frames)].copy(),
        df[df["Frame_Key"].isin(test_frames)].copy(),
    )


def evaluate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    abs_err = np.abs(predicted - actual)
    return {
        "MAE_C": float(mean_absolute_error(actual, predicted)),
        "RMSE_C": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "Within_20C_Pct": float(np.mean(abs_err <= 20.0) * 100.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate LPBF ANN and PINN models.")
    parser.add_argument(
        "--workbook",
        type=Path,
        required=True,
        help="Path to LPBF_MASTER_MODEL_DATA_MIRRORED_WITH_HOTSPOTS.xlsx",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to save model checkpoints",
    )
    parser.add_argument("--ann-epochs", type=int, default=1500)
    parser.add_argument("--pinn-epochs", type=int, default=120)
    parser.add_argument("--lambda-physics", type=float, default=0.01)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {device}")

    df = load_master_workbook(args.workbook)
    train_df, val_df, test_df = split_by_frame(df, seed=42)
    print(f"Loaded {len(df):,} rows | Train={len(train_df):,} | Val={len(val_df):,} | Test={len(test_df):,}")

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    x_train = x_scaler.fit_transform(train_df[FEATURES].to_numpy(dtype=np.float32))
    y_train = y_scaler.fit_transform(train_df[[TARGET]].to_numpy(dtype=np.float32))
    x_val = x_scaler.transform(val_df[FEATURES].to_numpy(dtype=np.float32))
    y_val = y_scaler.transform(val_df[[TARGET]].to_numpy(dtype=np.float32))
    x_test = x_scaler.transform(test_df[FEATURES].to_numpy(dtype=np.float32))
    y_test_true = test_df[TARGET].to_numpy(dtype=np.float32)

    cond_counts = train_df["Condition"].value_counts()
    sample_weights = torch.tensor(
        train_df["Condition"].map({c: 1.0 / n for c, n in cond_counts.items()}).to_numpy(),
        dtype=torch.double,
    )
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = DataLoader(
        TensorDataset(torch.tensor(x_train), torch.tensor(y_train)),
        batch_size=512,
        sampler=sampler,
    )

    ann_model = LPBFTemperatureANN().to(device)
    optimizer = torch.optim.Adam(ann_model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    x_val_t = torch.tensor(x_val, device=device)
    y_val_t = torch.tensor(y_val, device=device)
    best_val, best_state, patience_ctr = float("inf"), None, 0

    for epoch in range(1, args.ann_epochs + 1):
        ann_model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(ann_model(xb), yb)
            loss.backward()
            optimizer.step()

        ann_model.eval()
        with torch.no_grad():
            val_loss = criterion(ann_model(x_val_t), y_val_t).item()

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(ann_model.state_dict())
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= 50:
                print(f"ANN early stopping at epoch {epoch}")
                break

    ann_model.load_state_dict(best_state)
    torch.save({"model_state_dict": best_state}, args.output_dir / "best_ann.pth")

    y_mean = float(y_scaler.mean_[0])
    y_std = float(y_scaler.scale_[0])
    ann_preds = predict_temperature_c(ann_model, x_test, y_mean, y_std, device)
    print("Baseline ANN Test Metrics:", evaluate_metrics(y_test_true, ann_preds))

    # PINN fine-tuning
    pinn_cfg = PINNPhysicsConfig(lambda_physics=args.lambda_physics)
    pinn_model = copy.deepcopy(ann_model).to(device)
    optimizer_pinn = torch.optim.Adam(pinn_model.parameters(), lr=2e-4)

    x_train_t = torch.tensor(x_train, device=device)
    y_train_t = torch.tensor(y_train, device=device)
    x_mean_t = torch.tensor(x_scaler.mean_, dtype=torch.float32, device=device)
    x_std_t = torch.tensor(x_scaler.scale_, dtype=torch.float32, device=device)
    hotspot_rates_t = torch.tensor(compute_hotspot_velocities(train_df), device=device)

    rng = np.random.default_rng(42)
    best_pinn_val, best_pinn_state, no_improve = float("inf"), copy.deepcopy(pinn_model.state_dict()), 0

    for epoch in range(1, args.pinn_epochs + 1):
        pinn_model.train()
        for _ in range(35):
            d_idx = rng.integers(0, len(x_train_t), size=512)
            p_idx = rng.integers(0, len(x_train_t), size=128)
            optimizer_pinn.zero_grad()
            loss_data = criterion(pinn_model(x_train_t[d_idx]), y_train_t[d_idx])
            res = physics_residual(
                pinn_model,
                x_train_t[p_idx],
                hotspot_rates_t[p_idx],
                x_mean_t,
                x_std_t,
                y_mean,
                y_std,
                pinn_cfg,
            )
            loss_phys = torch.mean(res.square())
            (loss_data + pinn_cfg.lambda_physics * loss_phys).backward()
            optimizer_pinn.step()

        pinn_model.eval()
        with torch.no_grad():
            val_loss = criterion(pinn_model(x_val_t), y_val_t).item()
        if val_loss < best_pinn_val - 1e-6:
            best_pinn_val = val_loss
            best_pinn_state = copy.deepcopy(pinn_model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 30:
                print(f"PINN early stopping at epoch {epoch}")
                break

    pinn_model.load_state_dict(best_pinn_state)
    pinn_preds = predict_temperature_c(pinn_model, x_test, y_mean, y_std, device)
    print("PINN Test Metrics:", evaluate_metrics(y_test_true, pinn_preds))


if __name__ == "__main__":
    main()
