from __future__ import annotations
import numpy as np
import pandas as pd
from ML.Model2.model_v1.data.normalization import (
    FUTURE_FEATURES,
    PAST_FEATURES,
    normalize_arrays,
)
from ML.Model2.path_config import DEV_POINTS, DEV_WINDOWS, ELP_POINTS, ELP_WINDOWS

POINT_COLUMNS = [
    "global_road_id",
    "point_id",
    "distance_m",
    "x",
    "y",
    "z",
    "dz",
    "slope_pct",
    "heading_sin",
    "heading_cos",
    "curvature",
]
_POINT_CACHE = {}


def _points(path):
    key = str(path.resolve())
    if key not in _POINT_CACHE:
        _POINT_CACHE[key] = (
            pd.read_parquet(path, columns=POINT_COLUMNS)
            .sort_values(["global_road_id", "point_id"], kind="stable")
            .reset_index(drop=True)
        )
    return _POINT_CACHE[key]


class SlopeForecastDataset:
    def __init__(self, split="train", normalize=True):
        if split not in {"train", "val", "test", "elp_test"}:
            raise ValueError(f"Неизвестный split: {split}")
        self.split = split
        self.normalize = normalize
        windows_path = ELP_WINDOWS if split == "elp_test" else DEV_WINDOWS
        self.windows = pd.read_parquet(windows_path)
        self.windows = self.windows.loc[self.windows.split == split].reset_index(
            drop=True
        )
        self.points = _points(ELP_POINTS if split == "elp_test" else DEV_POINTS)
        ids = self.points.global_road_id.astype(str)
        changes = ids.ne(ids.shift()).fillna(True).to_numpy()
        starts = np.flatnonzero(changes)
        ends = np.r_[starts[1:], len(ids)]
        self.road_slices = {
            str(ids.iloc[s]): (int(s), int(e)) for s, e in zip(starts, ends)
        }

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        meta = self.windows.iloc[index]
        road_id = str(meta.global_road_id)
        start, end = self.road_slices[road_id]
        road = self.points.iloc[start:end]
        first = int(meta.window_start_point_id)
        last = int(meta.window_end_point_id)
        window = road.loc[road.point_id.between(first, last)].sort_values("point_id")
        if len(window) != 120 or np.any(
            np.diff(window.point_id.to_numpy(np.int64)) != 1
        ):
            raise RuntimeError(f"Некорректное окно {meta.sample_id}")
        past = window.iloc[:50]
        future = window.iloc[50:]
        z = past.z.to_numpy(float)
        past_array = np.column_stack(
            [
                z - z[-1],
                past.dz,
                past.slope_pct,
                past.heading_sin,
                past.heading_cos,
                past.curvature,
            ]
        ).astype(np.float32)
        relative = np.arange(1, 71, dtype=np.float32) / 70.0
        future_array = np.column_stack(
            [future.heading_sin, future.heading_cos, future.curvature, relative]
        ).astype(np.float32)
        target = future.slope_pct.to_numpy(np.float32).reshape(70, 1)
        assert PAST_FEATURES == [
            "z_rel",
            "dz",
            "slope_pct",
            "heading_sin",
            "heading_cos",
            "curvature",
        ]
        assert FUTURE_FEATURES == [
            "heading_sin",
            "heading_cos",
            "curvature",
            "relative_position",
        ]
        if not all(np.isfinite(x).all() for x in (past_array, future_array, target)):
            raise RuntimeError(f"NaN/inf: {meta.sample_id}")
        if self.normalize:
            past_array, future_array, target = normalize_arrays(
                past_array, future_array, target
            )
        return {
            "past": past_array,
            "future": future_array,
            "target": target,
            "sample_id": str(meta.sample_id),
            "global_road_id": road_id,
            "district_id": str(meta.district_id),
            "split": str(meta.split),
        }
