"""Canonical window loading and deterministic route-geometry reconstruction."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .contracts import EvaluationWindow
from . import paths

EARTH_RADIUS_M = 6_371_000.0
FLOAT_TOLERANCE = 1e-12


def reconstruct_geometry(road: pd.DataFrame) -> pd.DataFrame:
    """Exact migrated formula for reconstructing route geometry."""
    result = road.sort_values("point_id", kind="stable").copy()
    lat = np.radians(result["lat"].to_numpy(np.float64))
    lon = np.radians(result["lon"].to_numpy(np.float64))
    delta_lat = np.diff(lat)
    delta_lon = np.diff(lon)
    average_lat = (lat[:-1] + lat[1:]) / 2.0
    dx = EARTH_RADIUS_M * np.cos(average_lat) * delta_lon
    dy = EARTH_RADIUS_M * delta_lat
    distances = np.hypot(dx, dy)
    if np.any(~np.isfinite(distances) | (distances <= FLOAT_TOLERANCE)):
        raise ValueError("Road contains invalid consecutive lat/lon distance")

    heading = np.full(len(result), np.nan, dtype=np.float64)
    heading[1:] = np.arctan2(dx, dy)
    curvature = np.full(len(result), np.nan, dtype=np.float64)
    if len(result) >= 3:
        delta_heading = np.arctan2(
            np.sin(heading[2:] - heading[1:-1]),
            np.cos(heading[2:] - heading[1:-1]),
        )
        curvature[2:] = delta_heading / distances[1:]
    result["heading"] = heading
    result["heading_sin"] = np.sin(heading)
    result["heading_cos"] = np.cos(heading)
    result["curvature"] = curvature
    return result


@lru_cache(maxsize=1)
def _internal_windows() -> pd.DataFrame:
    return pd.read_parquet(paths.MODEL2_2_WINDOWS)


@lru_cache(maxsize=1)
def _old_windows() -> pd.DataFrame:
    return pd.read_parquet(paths.OLD_WINDOWS)


def _read_road(path, global_road_id: str, columns: list[str]) -> pd.DataFrame:
    road = pd.read_parquet(
        path,
        columns=columns,
        filters=[("global_road_id", "==", str(global_road_id))],
    )
    if road.empty:
        raise KeyError(f"Road not found: {global_road_id}")
    return road.sort_values("point_id", kind="stable").reset_index(drop=True)


def build_common_window(
    road_points: pd.DataFrame,
    *,
    window_id: str,
    dataset_name: str,
    district_id: str,
    global_road_id: str,
    road_id: int,
    segment_id: int,
    past_start_point_id: int,
    future_end_point_id: int,
    prediction_origin_distance_m: float,
) -> EvaluationWindow:
    road = reconstruct_geometry(road_points)
    selected = road.loc[
        road["point_id"].between(past_start_point_id, future_end_point_id)
    ].sort_values("point_id", kind="stable")
    expected = np.arange(past_start_point_id, future_end_point_id + 1)
    if not np.array_equal(selected["point_id"].to_numpy(np.int64), expected):
        raise RuntimeError(f"{window_id}: non-contiguous point_id range")
    if len(selected) not in {120, 150}:
        raise RuntimeError(f"{window_id}: unsupported window length {len(selected)}")
    window = EvaluationWindow(
        window_id=str(window_id),
        dataset_name=str(dataset_name),
        district_id=str(district_id),
        global_road_id=str(global_road_id),
        road_id=int(road_id),
        segment_id=int(segment_id),
        prediction_origin_distance_m=float(prediction_origin_distance_m),
        past_points=selected.iloc[:50].reset_index(drop=True),
        future_points=selected.iloc[50:].reset_index(drop=True),
        metadata={"common_origin": True},
    )
    window.validate(future_points=len(selected) - 50)
    return window


def load_internal_window(window_id: str) -> EvaluationWindow:
    rows = _internal_windows().loc[
        _internal_windows()["window_id"].astype(str).eq(str(window_id))
    ]
    if len(rows) != 1:
        raise KeyError(f"Expected one internal window {window_id}, found {len(rows)}")
    meta = rows.iloc[0]
    columns = [
        "global_road_id", "road_id", "point_id", "distance_m", "lat", "lon",
        "z", "dz", "slope_pct", "z_dem", "dem_dz", "dem_slope_30m",
        "dem_slope_100m", "txdot_slope_30m", "txdot_slope_100m",
    ]
    road = _read_road(paths.ENRICHED_POINTS, str(meta.global_road_id), columns)
    return build_common_window(
        road,
        window_id=str(meta.window_id),
        dataset_name="model2_2_internal_test",
        district_id=str(meta.district_id),
        global_road_id=str(meta.global_road_id),
        road_id=int(meta.road_id),
        segment_id=int(meta.segment_id),
        past_start_point_id=int(meta.past_start_point_id),
        future_end_point_id=int(meta.future_end_point_id),
        prediction_origin_distance_m=float(meta.prediction_origin_distance_m),
    )


def load_old_model2_window(sample_id: str) -> EvaluationWindow:
    rows = _old_windows().loc[_old_windows()["sample_id"].astype(str).eq(str(sample_id))]
    if len(rows) != 1:
        raise KeyError(f"Expected one old Model2 window {sample_id}, found {len(rows)}")
    meta = rows.iloc[0]
    columns = [
        "global_road_id", "road_id", "point_id", "distance_m", "lat", "lon",
        "z", "dz", "slope_pct", "heading", "heading_sin", "heading_cos", "curvature",
    ]
    road = _read_road(paths.OLD_POINTS, str(meta.global_road_id), columns)
    return build_common_window(
        road,
        window_id=str(meta.sample_id),
        dataset_name="old_model2_internal",
        district_id=str(meta.district_id),
        global_road_id=str(meta.global_road_id),
        road_id=int(str(meta.global_road_id).rsplit("_", 1)[-1]),
        segment_id=int(meta.segment_id),
        past_start_point_id=int(meta.past_start_point_id),
        future_end_point_id=int(meta.future_end_point_id),
        prediction_origin_distance_m=float(road.loc[road.point_id.eq(meta.past_end_point_id), "distance_m"].iloc[0]),
    )
