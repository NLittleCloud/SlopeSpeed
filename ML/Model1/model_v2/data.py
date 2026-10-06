from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "ML" / "Model1" / "data"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

from batching import collate_route_batch
from torch_data import RouteReconstructionDataset

from ML.Model1.baseline.linear_baseline import build_linear_baseline, validate_baseline
from ML.Model1.data.model_features import (
    get_window_axis_angle,
    transform_dataframe_to_local,
)
from ML.Model1.data.normalization import normalize_target


def build_baseline_local_normalized(sample) -> np.ndarray:
    """Строит тот же baseline, что evaluation, и переводит его в target normalization."""
    baseline = build_linear_baseline(sample)
    validate_baseline(sample, baseline)
    origin = sample.before.iloc[0]
    angle = get_window_axis_angle(origin, sample.after.iloc[-1])
    baseline_local = transform_dataframe_to_local(baseline, origin, angle)
    baseline_xyz = baseline_local[["x_local", "y_local", "z_local"]].to_numpy(
        dtype=np.float32
    )
    return normalize_target(baseline_xyz)


class ResidualRouteDataset(Dataset):
    """Добавляет baseline_norm к неизменённому RouteReconstructionDataset."""

    def __init__(self, split: str) -> None:
        if split not in {"train", "val"}:
            raise ValueError("Model v2 использует только split train или val")
        self.base_dataset = RouteReconstructionDataset(split=split)
        self.loader = self.base_dataset.loader
        self.windows = self.base_dataset.windows

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> dict[str, object]:
        item = self.base_dataset[index]
        sample = self.loader.get_sample(str(item["sample_id"]))
        baseline = torch.from_numpy(build_baseline_local_normalized(sample)).float()
        return {**item, "baseline": baseline}


def collate_residual_batch(batch: list[dict[str, object]]) -> dict[str, object]:
    """Переиспользует старую mask/collate и дополняет её padded baseline."""
    result = collate_route_batch(batch)
    batch_size, max_gap = result["target"].shape[:2]
    baseline = torch.zeros(batch_size, max_gap, 3, dtype=torch.float32)
    for index, item in enumerate(batch):
        gap_size = int(item["gap_size"])
        baseline[index, :gap_size] = item["baseline"]
    result["baseline"] = baseline
    return result
