"""Small shared contracts; native model representations remain explicit."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd


Representation = Literal["point", "segment", "dem_point"]


@dataclass(frozen=True)
class EvaluationWindow:
    window_id: str
    dataset_name: str
    district_id: str
    global_road_id: str
    road_id: int
    segment_id: int
    prediction_origin_distance_m: float
    past_points: pd.DataFrame
    future_points: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self, *, future_points: int | None = None) -> None:
        if len(self.past_points) != 50:
            raise ValueError(f"{self.window_id}: expected 50 past points")
        if future_points is not None and len(self.future_points) < future_points:
            raise ValueError(
                f"{self.window_id}: needs {future_points} future points, "
                f"has {len(self.future_points)}"
            )
        for frame in (self.past_points, self.future_points):
            required = {"point_id", "distance_m", "lat", "lon", "z", "dz", "slope_pct"}
            missing = required.difference(frame.columns)
            if missing:
                raise ValueError(f"{self.window_id}: missing columns {sorted(missing)}")
            if not frame["point_id"].is_monotonic_increasing:
                raise ValueError(f"{self.window_id}: point_id is not ordered")

    @property
    def ground_truth_raw_slope(self) -> np.ndarray:
        return self.future_points["slope_pct"].to_numpy(np.float64, copy=True)

    @property
    def ground_truth_slope_30m(self) -> np.ndarray | None:
        if "txdot_slope_30m" not in self.future_points:
            return None
        return self.future_points["txdot_slope_30m"].to_numpy(np.float64, copy=True)


@dataclass(frozen=True)
class PredictionResult:
    method_name: str
    representation: Representation
    prediction: np.ndarray
    distances_m: np.ndarray
    horizon_m: float
    metadata: dict[str, Any]
    auxiliary_outputs: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        prediction = np.asarray(self.prediction, dtype=np.float64)
        distances = np.asarray(self.distances_m, dtype=np.float64)
        if prediction.ndim != 1 or distances.ndim != 1:
            raise ValueError("Prediction and distances must be one-dimensional")
        if len(prediction) != len(distances):
            raise ValueError("Prediction and distance lengths differ")
        if not np.isfinite(prediction).all() or not np.isfinite(distances).all():
            raise ValueError("PredictionResult contains NaN/inf")
        if self.representation not in {"point", "segment", "dem_point"}:
            raise ValueError(f"Unknown representation: {self.representation}")
