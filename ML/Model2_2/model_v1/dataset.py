"""PyTorch dataset for point-wise DEM-residual road-slope forecasting."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ML.Model2_2.model_v1 import path_config as config

POINT_COLUMNS = [
    "district_id",
    "global_road_id",
    "road_id",
    "point_id",
    "distance_m",
    "z",
    "dz",
    "slope_pct",
    "z_dem",
    "dem_dz",
    "dem_slope_30m",
    "dem_slope_100m",
    "txdot_slope_30m",
    "txdot_slope_100m",
]


def load_normalization(path=config.NORMALIZATION_PATH) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Normalization file not found: {path}")
    statistics = json.loads(path.read_text(encoding="utf-8"))
    if statistics.get("source_split") != "train":
        raise ValueError("Normalization must be calculated from train only")
    return statistics


def _normalize(array: np.ndarray, section: dict, *, preserve_last=False):
    mean = np.asarray(section["mean"], dtype=np.float32)
    std = np.asarray(section["std"], dtype=np.float32)
    output = (array - mean) / std
    if preserve_last:
        output[:, -1] = array[:, -1]
    return output.astype(np.float32)


def build_window_arrays(window: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build portable inputs and real-world targets from one 150-point window."""
    if len(window) != config.WINDOW_SIZE:
        raise ValueError(f"Expected {config.WINDOW_SIZE} points, got {len(window)}")
    past = window.iloc[: config.PAST_CONTEXT_POINTS]
    future = window.iloc[config.PAST_CONTEXT_POINTS :]

    past_z = past["z"].to_numpy(np.float64)
    past_sequence = np.column_stack(
        [
            past_z - past_z[-1],
            past["dz"].to_numpy(np.float64),
            past["slope_pct"].to_numpy(np.float64),
        ]
    ).astype(np.float32)

    origin_distance = float(past["distance_m"].iloc[-1])
    future_distance = future["distance_m"].to_numpy(np.float64)
    horizon = float(future_distance[-1] - origin_distance)
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("Future horizon distance must be positive")
    relative_position = (future_distance - origin_distance) / horizon
    dem_origin = float(past["z_dem"].iloc[-1])
    future_dem_sequence = np.column_stack(
        [
            future["z_dem"].to_numpy(np.float64) - dem_origin,
            future["dem_dz"].to_numpy(np.float64),
            future["dem_slope_30m"].to_numpy(np.float64),
            future["dem_slope_100m"].to_numpy(np.float64),
            relative_position,
        ]
    ).astype(np.float32)

    target_point = future["slope_pct"].to_numpy(np.float32).reshape(-1, 1)
    target_30m = future["txdot_slope_30m"].to_numpy(np.float32).reshape(-1, 1)
    target_100m = future["txdot_slope_100m"].to_numpy(np.float32).reshape(-1, 1)
    dem_30m = future["dem_slope_30m"].to_numpy(np.float32).reshape(-1, 1)
    dem_100m = future["dem_slope_100m"].to_numpy(np.float32).reshape(-1, 1)
    arrays = {
        "past_sequence": past_sequence,
        "future_dem_sequence": future_dem_sequence,
        "target_slope_point": target_point,
        "target_slope_30m": target_30m,
        "target_slope_100m": target_100m,
        "target_residual_slope_30m": target_30m - dem_30m,
        "target_residual_slope_100m": target_100m - dem_100m,
    }
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Window contains NaN/inf in model arrays")
    return arrays


class Model2V1Dataset(Dataset):
    """Return normalized inputs while retaining real slope targets for reporting."""

    def __init__(self, split="train", normalize=True, return_real_targets=True):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        self.split = split
        self.normalize = normalize
        self.return_real_targets = return_real_targets
        self.windows = pd.read_parquet(config.WINDOWS_PATH)
        self.windows = self.windows.loc[
            self.windows["split"].astype(str) == split
        ].reset_index(drop=True)
        self.points = pd.read_parquet(
            config.ENRICHED_POINTS_PATH, columns=POINT_COLUMNS
        ).sort_values(["global_road_id", "point_id"], kind="stable")
        self.road_groups = {
            str(road_id): road.set_index("point_id", drop=False)
            for road_id, road in self.points.groupby(
                "global_road_id", sort=False, observed=True
            )
        }
        self.statistics = load_normalization() if normalize else None

    def __len__(self):
        return len(self.windows)

    def window_frame(self, metadata) -> pd.DataFrame:
        road_id = str(metadata.global_road_id)
        if road_id not in self.road_groups:
            raise KeyError(f"Road missing from enriched points: {road_id}")
        expected = np.arange(
            int(metadata.start_point_id),
            int(metadata.future_end_point_id) + 1,
            dtype=np.int64,
        )
        road = self.road_groups[road_id]
        missing = np.setdiff1d(expected, road.index.to_numpy(np.int64))
        if len(missing):
            raise RuntimeError(
                f"Window {metadata.window_id}: missing point_id values {missing[:5]}"
            )
        return road.loc[expected].reset_index(drop=True)

    def __getitem__(self, index):
        metadata = self.windows.iloc[index]
        arrays = build_window_arrays(self.window_frame(metadata))
        real_residual_30m = arrays["target_residual_slope_30m"].copy()
        real_residual_100m = arrays["target_residual_slope_100m"].copy()
        if self.statistics is not None:
            arrays["past_sequence"] = _normalize(
                arrays["past_sequence"], self.statistics["past_sequence"]
            )
            arrays["future_dem_sequence"] = _normalize(
                arrays["future_dem_sequence"],
                self.statistics["future_dem_sequence"],
                preserve_last=True,
            )
            residual = np.column_stack(
                [real_residual_30m[:, 0], real_residual_100m[:, 0]]
            )
            residual = _normalize(residual, self.statistics["residual_targets"])
            arrays["target_residual_slope_30m"] = residual[:, :1]
            arrays["target_residual_slope_100m"] = residual[:, 1:2]

        result = {
            name: torch.from_numpy(value.astype(np.float32, copy=False))
            for name, value in arrays.items()
        }
        if self.return_real_targets:
            result["target_residual_slope_30m_real"] = torch.from_numpy(
                real_residual_30m
            )
            result["target_residual_slope_100m_real"] = torch.from_numpy(
                real_residual_100m
            )
        result["metadata"] = {
            "window_id": str(metadata.window_id),
            "district": str(metadata.district_id),
            "road_id": int(metadata.road_id),
            "global_road_id": str(metadata.global_road_id),
            "split": str(metadata.split),
            "prediction_origin_distance_m": float(
                metadata.prediction_origin_distance_m
            ),
        }
        return result
