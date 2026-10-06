"""Independent normalization storage and transforms for Model2 v3."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

NORMALIZATION_PATH = Path(__file__).resolve().parent / "normalization_v3.json"

PAST_SEQUENCE_FEATURES = [
    "z_rel",
    "dz",
    "slope_pct",
    "heading_sin",
    "heading_cos",
    "curvature",
]
PAST_SEQUENCE_SLOPE_ONLY_FEATURES = ["z_rel", "dz", "slope_pct"]
PAST_STATS_FEATURES = [
    "current_slope",
    "mean_slope_last_5",
    "mean_slope_last_10",
    "mean_slope_last_20",
    "mean_slope_last_50",
    "std_slope_last_50",
    "min_slope_last_50",
    "max_slope_last_50",
    "slope_trend_last_20",
    "current_dz",
]
FUTURE_SEGMENT_FEATURES = [
    "mean_heading_sin",
    "mean_heading_cos",
    "mean_curvature",
    "max_abs_curvature",
    "heading_change_rad",
    "relative_position",
]
TARGET_FEATURE = "mean_segment_slope_pct"

PAST_SEQUENCE_NORMALIZED = (0, 1, 2, 5)
PAST_SEQUENCE_SLOPE_ONLY_NORMALIZED = (0, 1, 2)
PAST_STATS_NORMALIZED = tuple(range(10))
FUTURE_SEGMENTS_NORMALIZED = (2, 3, 4)


def load_statistics(path: Path = NORMALIZATION_PATH) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            "Сначала запустите compute_normalization_v3.py: " f"{path}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_columns(array, indexes, names, section):
    result = array.copy()
    for index in indexes:
        values = section[names[index]]
        result[..., index] = (result[..., index] - values["mean"]) / values["std"]
    return result


def normalize_arrays(
    past_sequence,
    past_stats,
    future_segments,
    target_slope,
    statistics=None,
    feature_mode="full",
):
    statistics = statistics or load_statistics()
    if feature_mode == "full":
        past_names = PAST_SEQUENCE_FEATURES
        past_indexes = PAST_SEQUENCE_NORMALIZED
    elif feature_mode in {"slope_only", "control_tcn"}:
        past_names = PAST_SEQUENCE_SLOPE_ONLY_FEATURES
        past_indexes = PAST_SEQUENCE_SLOPE_ONLY_NORMALIZED
    else:
        raise ValueError(f"Неизвестный feature_mode: {feature_mode}")
    past_sequence = _normalize_columns(
        past_sequence,
        past_indexes,
        past_names,
        statistics["past_sequence"],
    )
    past_stats = _normalize_columns(
        past_stats,
        PAST_STATS_NORMALIZED,
        PAST_STATS_FEATURES,
        statistics["past_stats"],
    )
    if feature_mode != "control_tcn":
        future_segments = _normalize_columns(
            future_segments,
            FUTURE_SEGMENTS_NORMALIZED,
            FUTURE_SEGMENT_FEATURES,
            statistics["future_segments"],
        )
    target_statistics = statistics["target"][TARGET_FEATURE]
    target_slope = (
        target_slope.copy() - target_statistics["mean"]
    ) / target_statistics["std"]
    return tuple(
        array.astype(np.float32)
        for array in (
            past_sequence,
            past_stats,
            future_segments,
            target_slope,
        )
    )


def denormalize_target(target, statistics=None):
    statistics = statistics or load_statistics()
    target_statistics = statistics["target"][TARGET_FEATURE]
    return target * target_statistics["std"] + target_statistics["mean"]
