from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ML.Model1.baseline.linear_baseline import build_linear_baseline, validate_baseline
from ML.Model1.data.dataset import RouteSample
from ML.Model1.data.model_features import (
    get_window_axis_angle,
    local_xy_to_latlon,
    sample_to_numpy,
    transform_dataframe_to_local,
)
from ML.Model1.data.normalization import denormalize_target, normalize_input
@dataclass(frozen=True)
class LoadedModel:
    model: torch.nn.Module
    device: torch.device
    checkpoint_path: Path
    metadata: dict[str, object]


@dataclass(frozen=True)
class SampleArrays:
    before_normalized: np.ndarray
    after_normalized: np.ndarray
    ground_truth_local: np.ndarray
    baseline_local: np.ndarray
    baseline_global: pd.DataFrame
    origin_point: pd.Series
    axis_angle: float


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Запрошен CUDA, но torch.cuda.is_available() == False")
    return device


def load_model(checkpoint_path: Path, requested_device: str = "auto") -> LoadedModel:
    # Compatibility helper for the historical v1 evaluator.  The final v3
    # pipeline constructs its own architecture and does not call this branch.
    from ML.Model1.model.model import RouteReconstructionGRU

    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint не найден: {checkpoint_path}")
    device = resolve_device(requested_device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    required = {"model_state_dict", "input_size", "hidden_size", "output_size"}
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"В checkpoint отсутствуют поля: {sorted(missing)}")
    model = RouteReconstructionGRU(
        input_size=int(checkpoint["input_size"]),
        hidden_size=int(checkpoint["hidden_size"]),
        output_size=int(checkpoint["output_size"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    metadata = {
        key: checkpoint.get(key)
        for key in ("input_size", "hidden_size", "output_size", "epoch", "val_loss")
    }
    return LoadedModel(model, device, checkpoint_path, metadata)


def prepare_sample_arrays(sample: RouteSample) -> SampleArrays:
    """Готовит вход только из BEFORE/AFTER; GAP остаётся лишь Ground Truth."""
    before, after, ground_truth, _ = sample_to_numpy(sample)
    baseline_global = build_linear_baseline(sample)
    validate_baseline(sample, baseline_global)
    origin = sample.before.iloc[0]
    axis_angle = get_window_axis_angle(origin, sample.after.iloc[-1])
    baseline_frame = transform_dataframe_to_local(baseline_global, origin, axis_angle)
    baseline_local = baseline_frame[["x_local", "y_local", "z_local"]].to_numpy(
        dtype=np.float32
    )
    return SampleArrays(
        normalize_input(before),
        normalize_input(after),
        ground_truth,
        baseline_local,
        baseline_global,
        origin,
        axis_angle,
    )


def predict_batch(
    loaded: LoadedModel,
    before: np.ndarray,
    after: np.ndarray,
    gap_sizes: np.ndarray,
) -> tuple[np.ndarray, float]:
    before_tensor = torch.from_numpy(before).to(loaded.device)
    after_tensor = torch.from_numpy(after).to(loaded.device)
    gap_tensor = torch.as_tensor(gap_sizes, dtype=torch.long, device=loaded.device)
    if loaded.device.type == "cuda":
        torch.cuda.synchronize(loaded.device)
    started = time.perf_counter()
    with torch.no_grad():
        prediction_normalized = loaded.model(before_tensor, after_tensor, gap_tensor)
    if loaded.device.type == "cuda":
        torch.cuda.synchronize(loaded.device)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    prediction = denormalize_target(prediction_normalized.detach().cpu().numpy())
    return prediction, elapsed_ms


def error_vectors(prediction: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if prediction.shape != truth.shape or prediction.ndim != 2 or prediction.shape[1] != 3:
        raise ValueError(f"Несовместимые XYZ shapes: prediction={prediction.shape}, truth={truth.shape}")
    xy = np.hypot(prediction[:, 0] - truth[:, 0], prediction[:, 1] - truth[:, 1])
    z = np.abs(prediction[:, 2] - truth[:, 2])
    if not np.isfinite(xy).all() or not np.isfinite(z).all():
        raise ValueError("Метрики содержат NaN/inf")
    return xy, z


def summarize_errors(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mae": float(values.mean()),
        "median": float(np.median(values)),
        "rmse": float(np.sqrt(np.mean(values**2))),
        "max": float(values.max()),
        "p95": float(np.percentile(values, 95)),
    }


def local_prediction_to_global(
    local_xyz: np.ndarray,
    origin_point: pd.Series,
    axis_angle: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat, lon = local_xy_to_latlon(
        local_xyz[:, 0],
        local_xyz[:, 1],
        float(origin_point["lat"]),
        float(origin_point["lon"]),
        axis_angle,
    )
    z = local_xyz[:, 2].astype(np.float64) + float(origin_point["z"])
    return lat, lon, z
