"""Shared seven-input EPIC network, portable export and inference contract."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

FEATURES = ["X_mm", "Y_mm", "Relative_Time", "Scan_Speed_mm_s",
            "Laser_Power_W", "hotspot_x", "hotspot_y"]
CONDITIONS = {"P150_V400": (150., 400.), "P195_V800": (195., 800.),
              "P195_V1200": (195., 1200.)}
FRAME_COLUMNS = ["Experiment", "Condition", "Frame_Key", "Frame_Index", "Relative_Time",
                 "Laser_Power_W", "Scan_Speed_mm_s", "hotspot_x", "hotspot_y", "Split"]
FORMAT = "lpbf_epic_7input_v1"


class LPBFTemperatureANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(7, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, x):
        return self.network(x)


def select_device(request="auto"):
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    if request == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable. Install a CUDA-enabled PyTorch build or use --device cpu.")
    return torch.device(request)


def predict_scaled(model, scaled, ymean, yscale, device, batch=8192):
    result = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(scaled), batch):
            xb = torch.as_tensor(scaled[start:start+batch], dtype=torch.float32, device=device)
            result.append(model(xb).cpu().numpy().ravel())
    return np.concatenate(result) * float(_scalar(yscale)) + float(_scalar(ymean)) if result else np.empty(0)


def _scalar(value):
    return np.asarray(value).reshape(-1)[0]


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def export_bundle(folder, ann, pinn, x_scaler, y_scaler, data, metadata=None):
    """Export network weights AND exact scalers, frame hotspots and observations."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if data.empty or not {"train", "validation", "test"}.issubset(set(data.Split)):
        raise ValueError("Export needs nonempty train/validation/test rows and a Split column.")
    frames = data[FRAME_COLUMNS].drop_duplicates().sort_values(["Experiment", "Relative_Time"])
    if frames.duplicated(["Experiment", "Relative_Time"]).any():
        raise ValueError("Ambiguous frame metadata at the same track time.")
    frames.to_csv(folder / "frames.csv", index=False)
    cols = list(dict.fromkeys(FRAME_COLUMNS + FEATURES + ["Temperature"]))
    data[cols].to_csv(folder / "observations.csv.gz", index=False, compression="gzip")
    meta = {
        "format": FORMAT, "features": FEATURES, "target": "Temperature", "target_unit": "degC",
        "input_units": ["mm", "mm (supplied local Y)", "s", "mm/s", "W", "mm", "mm"],
        "architecture": [7, 128, 128, 128, 64, 1], "activation": "Tanh",
        "conditions": [{"name": c, "power_W": p, "speed_mm_s": v} for c, (p, v) in CONDITIONS.items()],
        "feature_ranges": {c: [float(data[c].min()), float(data[c].max())] for c in FEATURES},
        "temperature_range_C": [float(data.Temperature.min()), float(data.Temperature.max())],
        "hotspots": "Recorded frame hot-zone proxies. Interpolated within ONE track only; no extrapolation.",
        "limitations": [
            "Hotspots derived from thermal observations are required inference inputs; this is a hotspot-conditioned model.",
            "Random frame holdout within known tracks does not demonstrate unseen-track or unseen-condition generalization.",
            "Effective 2D PDE constants are provisional. Brightness temperature is not established as true material temperature.",
            "Spatial masks show pixel proximity, not validated prediction accuracy.",
            "X/hotspot_x and local Y/hotspot_y must share coordinates. No hotspot coordinate conversion is guessed."],
        "training": metadata or {},
    }
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    payload = {"format": FORMAT, "features": FEATURES,
               "xmean": np.asarray(x_scaler.mean_).tolist(), "xscale": np.asarray(x_scaler.scale_).tolist(),
               "ymean": float(y_scaler.mean_[0]), "yscale": float(y_scaler.scale_[0]),
               "models": {"ANN": cpu_state(ann), "PINN": cpu_state(pinn)}}
    temporary = folder / "models.pt.tmp"
    torch.save(payload, temporary)
    temporary.replace(folder / "models.pt")
    return folder


class Predictor:
    def __init__(self, folder, device="auto"):
        self.folder = Path(folder)
        self.device = select_device(device)
        # Export contains tensors and primitive containers only: no arbitrary pickle objects.
        raw = torch.load(self.folder / "models.pt", map_location="cpu", weights_only=True)
        self.meta = json.loads((self.folder / "metadata.json").read_text(encoding="utf-8"))
        if raw.get("format") != FORMAT or raw.get("features") != FEATURES or self.meta.get("features") != FEATURES:
            raise ValueError("Incompatible export. Select the NEW EPIC gui_bundle folder, not the old IN718 checkpoint.")
        self.xmean = np.asarray(raw["xmean"], dtype=np.float32).reshape(1, 7)
        self.xscale = np.asarray(raw["xscale"], dtype=np.float32).reshape(1, 7)
        self.ymean, self.yscale = float(raw["ymean"]), float(raw["yscale"])
        if (not np.isfinite(self.xmean).all() or not np.isfinite(self.xscale).all()
                or (self.xscale <= 0).any() or not np.isfinite([self.ymean, self.yscale]).all() or self.yscale <= 0):
            raise ValueError("Invalid exported scaler.")
        self.models = {}
        for name in ("ANN", "PINN"):
            net = LPBFTemperatureANN().to(self.device)
            net.load_state_dict(raw["models"][name], strict=True)
            self.models[name] = net.eval()

    def predict(self, values, model="PINN"):
        if isinstance(values, pd.DataFrame):
            values = values[FEATURES].to_numpy()
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 7 or not np.isfinite(values).all():
            raise ValueError("Inference requires finite Nx7 inputs in EPIC feature order.")
        return predict_scaled(self.models[model], (values-self.xmean)/self.xscale,
                              self.ymean, self.yscale, self.device)


def field_inputs(coords, time_s, speed, power, hx, hy):
    """Accept scalar or per-row time/hotspots; always build x,y,t,v,P,hx,hy."""
    coords = np.asarray(coords, dtype=np.float32)
    n = len(coords)
    return np.column_stack([coords, *[np.broadcast_to(a, (n,)) for a in (time_s, speed, power, hx, hy)]]).astype(np.float32)


class Observations:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.frames = pd.read_csv(self.folder / "frames.csv")
        self.points = pd.read_csv(self.folder / "observations.csv.gz")
        self.cache = {}

    def tracks(self, condition):
        return sorted(self.frames.loc[self.frames.Condition == condition, "Experiment"].astype(str).unique())

    def track(self, name):
        if name not in self.cache:
            rows = self.frames[self.frames.Experiment.astype(str) == name].sort_values("Relative_Time")
            if rows.empty or rows.Condition.nunique() != 1 or rows.Relative_Time.duplicated().any():
                raise ValueError(f"Invalid track: {name}")
            self.cache[name] = rows.reset_index(drop=True)
        return self.cache[name]

    def hotspots(self, name, times):
        rows = self.track(name)
        t = np.asarray(times, dtype=float).reshape(-1)
        known = rows.Relative_Time.to_numpy()
        if not np.isfinite(t).all() or (t < known[0]-1e-12).any() or (t > known[-1]+1e-12).any():
            raise ValueError("Time outside this track's recorded hotspot history.")
        return np.column_stack([np.interp(t, known, rows[c]) for c in ("hotspot_x", "hotspot_y")])

    def frame(self, name, key):
        return self.points[(self.points.Experiment.astype(str) == name) & (self.points.Frame_Key == key)]

    def bounds(self, name):
        rows = self.points[self.points.Experiment.astype(str) == name]
        out = []
        for col in ("X_mm", "Y_mm"):
            lo, hi = float(rows[col].min()), float(rows[col].max())
            if lo == hi:
                lo -= .025; hi += .025
            out.append((lo, hi))
        return out
