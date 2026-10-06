import numpy as np
import torch

from ML.Model2.model_v1.data.normalization import load_statistics, normalize_arrays
from ML.Model2.model_v1.model import SlopeForecastGRU
from .base import BasePredictor
from ..contracts import EvaluationWindow, PredictionResult
from ..paths import MODEL2_V1_CHECKPOINT


class Model2V1Predictor(BasePredictor):
    method_name = "Model2 v1"
    representation = "point"

    def __init__(self, device=None):
        super().__init__(device)
        self.checkpoint = torch.load(MODEL2_V1_CHECKPOINT, map_location=self.device, weights_only=True)
        self.model = SlopeForecastGRU(
            self.checkpoint.get("past_input_size", 6), self.checkpoint.get("future_input_size", 4),
            self.checkpoint.get("past_hidden_size", 128), self.checkpoint.get("future_hidden_size", 64),
            self.checkpoint.get("dropout", 0.10),
        ).to(self.device)
        self.model.load_state_dict(self.checkpoint["model_state_dict"]); self.model.eval()
        self.statistics = load_statistics()
        self.parameter_count = sum(p.numel() for p in self.model.parameters())

    def predict(self, window: EvaluationWindow) -> PredictionResult:
        window.validate(future_points=70)
        past, future = window.past_points, window.future_points.iloc[:70]
        geometry = ["heading_sin", "heading_cos", "curvature"]
        if not all(column in past and column in future for column in geometry):
            raise ValueError("Model2 v1 requires canonical heading/curvature")
        past_z = past.z.to_numpy(float)
        past_array = np.column_stack([past_z - past_z[-1], past.dz, past.slope_pct, past.heading_sin, past.heading_cos, past.curvature]).astype(np.float32)
        relative = np.arange(1, 71, dtype=np.float32) / 70.0
        future_array = np.column_stack([future.heading_sin, future.heading_cos, future.curvature, relative]).astype(np.float32)
        dummy = np.zeros((70, 1), dtype=np.float32)
        past_array, future_array, _ = normalize_arrays(past_array, future_array, dummy, self.statistics)
        if not np.isfinite(past_array).all() or not np.isfinite(future_array).all():
            raise ValueError(f"{window.window_id}: non-finite Model2 v1 input")
        with torch.inference_mode():
            output = self.model(torch.from_numpy(past_array).unsqueeze(0).to(self.device), torch.from_numpy(future_array).unsqueeze(0).to(self.device))[0, :, 0]
        stats = self.statistics["target"]["slope_pct"]
        prediction = (output * stats["std"] + stats["mean"]).cpu().numpy().astype(np.float64)
        distances = self.relative_distances(window, 70)
        return PredictionResult(self.method_name, self.representation, prediction, distances, float(distances[-1]), {"window_id": window.window_id, "target_semantics": "raw slope_pct"})
