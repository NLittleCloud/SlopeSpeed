import numpy as np

from .base import BasePredictor
from ..contracts import EvaluationWindow, PredictionResult


class COP30Predictor(BasePredictor):
    method_name = "COP30 DEM-only"
    representation = "dem_point"

    def predict(self, window: EvaluationWindow) -> PredictionResult:
        window.validate(future_points=100)
        required = {"dem_slope_30m", "dem_slope_100m"}
        if not required.issubset(window.future_points.columns):
            raise ValueError("COP30 predictor requires DEM-enriched future points")
        future = window.future_points.iloc[:100]
        prediction = future["dem_slope_30m"].to_numpy(np.float64, copy=True)
        distances = self.relative_distances(window, 100)
        return PredictionResult(
            self.method_name, self.representation, prediction, distances,
            float(distances[-1]), {"window_id": window.window_id},
            {"dem_slope_100m": future["dem_slope_100m"].to_numpy(np.float64, copy=True)},
        )
