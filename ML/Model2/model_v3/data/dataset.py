"""Dataset for Model2 v3 regression and uphill classification targets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ML.Model2.model_v3.data.control_normalization import (
    normalize_control_target,
)
from ML.Model2.model_v3.data.normalization import normalize_arrays
from ML.Model2.path_config import DEV_POINTS, DEV_WINDOWS, ELP_POINTS, ELP_WINDOWS

PAST_CONTEXT = 50
FUTURE_HORIZON = 70
SEGMENT_POINTS = 10
NUM_SEGMENTS = 7
UPHILL_CLASS_THRESHOLD = 3.0

POINT_COLUMNS = [
    "global_road_id",
    "point_id",
    "z",
    "dz",
    "slope_pct",
    "heading_sin",
    "heading_cos",
    "curvature",
]
FUTURE_INPUT_SOURCE_COLUMNS = (
    "heading_sin",
    "heading_cos",
    "curvature",
)
FORBIDDEN_FUTURE_INPUT_COLUMNS = (
    "z",
    "dz",
    "slope_pct",
    "x",
    "y",
    "lat",
    "lon",
)

_POINT_CACHE: dict[str, pd.DataFrame] = {}


def _load_points(path):
    key = str(path.resolve())
    if key not in _POINT_CACHE:
        _POINT_CACHE[key] = (
            pd.read_parquet(path, columns=POINT_COLUMNS)
            .sort_values(["global_road_id", "point_id"], kind="stable")
            .reset_index(drop=True)
        )
    return _POINT_CACHE[key]


def _build_road_slices(points):
    road_ids = points["global_road_id"].astype(str)
    changes = road_ids.ne(road_ids.shift()).fillna(True).to_numpy()
    starts = np.flatnonzero(changes)
    ends = np.r_[starts[1:], len(road_ids)]
    return {
        str(road_ids.iloc[start]): (int(start), int(end))
        for start, end in zip(starts, ends)
    }


def _linear_trend(values):
    values = np.asarray(values, dtype=np.float64)
    x = np.arange(values.size, dtype=np.float64)
    x -= x.mean()
    return float(np.dot(x, values - values.mean()) / np.dot(x, x))


def build_past_sequence(past, feature_mode="full"):
    z = past["z"].to_numpy(np.float64)
    full = np.column_stack(
        [
            z - z[-1],
            past["dz"],
            past["slope_pct"],
            past["heading_sin"],
            past["heading_cos"],
            past["curvature"],
        ]
    ).astype(np.float32)
    if feature_mode == "full":
        return full
    if feature_mode in {"slope_only", "control_tcn"}:
        return full[:, :3]
    raise ValueError(f"Неизвестный feature_mode: {feature_mode}")


def build_past_stats(past):
    slope = past["slope_pct"].to_numpy(np.float64)
    return np.asarray(
        [
            slope[-1],
            slope[-5:].mean(),
            slope[-10:].mean(),
            slope[-20:].mean(),
            slope.mean(),
            slope.std(ddof=0),
            slope.min(),
            slope.max(),
            _linear_trend(slope[-20:]),
            float(past["dz"].iloc[-1]),
        ],
        dtype=np.float32,
    )


def _wrapped_heading_change(start_sin, start_cos, end_sin, end_cos):
    start = np.arctan2(start_sin, start_cos)
    end = np.arctan2(end_sin, end_cos)
    delta = np.arctan2(np.sin(end - start), np.cos(end - start))
    return float(abs(delta))


def build_future_segments(future):
    heading_sin = (
        future["heading_sin"].to_numpy(np.float64).reshape(NUM_SEGMENTS, SEGMENT_POINTS)
    )
    heading_cos = (
        future["heading_cos"].to_numpy(np.float64).reshape(NUM_SEGMENTS, SEGMENT_POINTS)
    )
    curvature = (
        future["curvature"].to_numpy(np.float64).reshape(NUM_SEGMENTS, SEGMENT_POINTS)
    )
    rows = []
    for segment in range(NUM_SEGMENTS):
        rows.append(
            [
                heading_sin[segment].mean(),
                heading_cos[segment].mean(),
                curvature[segment].mean(),
                np.abs(curvature[segment]).max(),
                _wrapped_heading_change(
                    heading_sin[segment, 0],
                    heading_cos[segment, 0],
                    heading_sin[segment, -1],
                    heading_cos[segment, -1],
                ),
                (segment + 1) / NUM_SEGMENTS,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def build_target_slope(future):
    slopes = (
        future["slope_pct"].to_numpy(np.float64).reshape(NUM_SEGMENTS, SEGMENT_POINTS)
    )
    return slopes.mean(axis=1, keepdims=True).astype(np.float32)


def build_control_targets(future):
    """Return 100 m mean grade and maximum smoothed ~30 m uphill grade."""
    slopes = (
        future["slope_pct"].to_numpy(np.float64).reshape(NUM_SEGMENTS, SEGMENT_POINTS)
    )
    mean_slope = slopes.mean(axis=1, keepdims=True)
    rolling_three = np.lib.stride_tricks.sliding_window_view(
        slopes, window_shape=3, axis=1
    ).mean(axis=-1)
    max_30m_uphill = rolling_three.max(axis=1, keepdims=True)
    return mean_slope.astype(np.float32), max_30m_uphill.astype(np.float32)


class SlopeMultitaskForecastDataset:
    def __init__(self, split="train", normalize=True, feature_mode="full"):
        if split not in {"train", "val", "test", "elp_test"}:
            raise ValueError(f"Неизвестный split: {split}")
        self.split = split
        self.normalize = normalize
        if feature_mode not in {"full", "slope_only", "control_tcn"}:
            raise ValueError(f"Неизвестный feature_mode: {feature_mode}")
        self.feature_mode = feature_mode
        windows_path = ELP_WINDOWS if split == "elp_test" else DEV_WINDOWS
        points_path = ELP_POINTS if split == "elp_test" else DEV_POINTS
        self.windows = pd.read_parquet(windows_path)
        self.windows = self.windows.loc[
            self.windows["split"].astype(str) == split
        ].reset_index(drop=True)
        self.points = _load_points(points_path)
        self.road_slices = _build_road_slices(self.points)

    def __len__(self):
        return len(self.windows)

    def _window_points(self, metadata):
        road_id = str(metadata.global_road_id)
        if road_id not in self.road_slices:
            raise KeyError(f"Дорога отсутствует в source points: {road_id}")
        start, end = self.road_slices[road_id]
        road = self.points.iloc[start:end]
        window = road.loc[
            road["point_id"].between(
                int(metadata.window_start_point_id),
                int(metadata.window_end_point_id),
            )
        ].sort_values("point_id", kind="stable")
        point_ids = window["point_id"].to_numpy(np.int64)
        if len(window) != PAST_CONTEXT + FUTURE_HORIZON:
            raise RuntimeError(
                f"Окно {metadata.sample_id}: ожидалось 120 точек, получено {len(window)}"
            )
        if np.any(np.diff(point_ids) != 1):
            raise RuntimeError(f"Окно {metadata.sample_id}: point_id не непрерывны")
        return window

    def __getitem__(self, index):
        metadata = self.windows.iloc[index]
        window = self._window_points(metadata)
        past = window.iloc[:PAST_CONTEXT]
        future = window.iloc[PAST_CONTEXT:]

        past_sequence = build_past_sequence(past, self.feature_mode)
        past_stats = build_past_stats(past)
        if self.feature_mode == "control_tcn":
            # Shape-compatible placeholder only. The control model never receives
            # future geometry; future slope is used exclusively to form targets.
            future_segments = np.zeros((NUM_SEGMENTS, 6), dtype=np.float32)
            target_slope_real, target_severity_real = build_control_targets(future)
            target_uphill = (target_severity_real >= UPHILL_CLASS_THRESHOLD).astype(
                np.float32
            )
        else:
            future_segments = build_future_segments(future)
            target_slope_real = build_target_slope(future)
            target_severity_real = None
            target_uphill = (target_slope_real >= UPHILL_CLASS_THRESHOLD).astype(
                np.float32
            )

        arrays = (past_sequence, past_stats, future_segments, target_slope_real)
        if not all(np.isfinite(array).all() for array in arrays):
            raise RuntimeError(f"NaN/inf в окне {metadata.sample_id}")
        if (
            target_severity_real is not None
            and not np.isfinite(target_severity_real).all()
        ):
            raise RuntimeError(f"NaN/inf в control target {metadata.sample_id}")
        if self.normalize:
            past_sequence, past_stats, future_segments, target_slope = normalize_arrays(
                *arrays,
                feature_mode=self.feature_mode,
            )
            target_severity = (
                normalize_control_target(target_severity_real).astype(np.float32)
                if target_severity_real is not None
                else None
            )
        else:
            target_slope = target_slope_real
            target_severity = target_severity_real

        result = {
            "past_sequence": past_sequence,
            "past_stats": past_stats,
            "target_uphill": target_uphill,
            "sample_id": str(metadata.sample_id),
            "global_road_id": str(metadata.global_road_id),
            "district_id": str(metadata.district_id),
            "split": str(metadata.split),
        }
        if self.feature_mode == "control_tcn":
            result["target_mean_slope"] = target_slope
            result["target_uphill_severity"] = target_severity
        else:
            result["future_segments"] = future_segments
            result["target_slope"] = target_slope
        return result
