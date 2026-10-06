import numpy as np
import torch

from ML.Model2_2.model_v1.baseline import dem_prediction
from ML.Model2_2.model_v1.dataset import build_window_arrays, load_normalization, _normalize
from ML.Model2_2.model_v1.model import build_model, count_parameters
from ML.Model2_2.model_v1.train import residual_to_real
from .base import BasePredictor
from ..contracts import EvaluationWindow, PredictionResult
from ..paths import MODEL2_2_V1_CHECKPOINT


class Model2_2V1Predictor(BasePredictor):
    method_name = "Model2_2 v1"
    representation = "point"

    def __init__(self, device=None):
        super().__init__(device)
        self.checkpoint = torch.load(MODEL2_2_V1_CHECKPOINT, map_location=self.device, weights_only=True)
        self.model = build_model().to(self.device)
        self.model.load_state_dict(self.checkpoint["model_state"]); self.model.eval()
        self.statistics = load_normalization(); self.parameter_count = count_parameters(self.model)

    def predict(self, window: EvaluationWindow) -> PredictionResult:
        window.validate(future_points=100)
        frame = pd_concat(window.past_points, window.future_points.iloc[:100])
        arrays = build_window_arrays(frame)
        # Only normalized past profile and future DEM arrays reach the model.
        past = _normalize(arrays["past_sequence"], self.statistics["past_sequence"])
        future = _normalize(arrays["future_dem_sequence"], self.statistics["future_dem_sequence"], preserve_last=True)
        past_tensor = torch.from_numpy(past).unsqueeze(0).to(self.device)
        future_tensor = torch.from_numpy(future).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            normalized_residual = self.model(past_tensor, future_tensor)
            dem = dem_prediction(future_tensor, self.statistics)
            residual = residual_to_real(normalized_residual, self.statistics)
            prediction = dem + residual
        prediction = prediction[0, :, 0].cpu().numpy().astype(np.float64)
        dem_values = dem[0, :, 0].cpu().numpy().astype(np.float64)
        residual_values = residual[0, :, 0].cpu().numpy().astype(np.float64)
        distances = self.relative_distances(window, 100)
        return PredictionResult(
            self.method_name, self.representation, prediction, distances, float(distances[-1]),
            {"window_id": window.window_id, "target_semantics": "centered physical-scale txdot_slope_30m"},
            {"dem_slope_30m": dem_values, "predicted_residual_slope_30m": residual_values},
        )


def pd_concat(past, future):
    import pandas as pd
    return pd.concat([past, future], ignore_index=True)
