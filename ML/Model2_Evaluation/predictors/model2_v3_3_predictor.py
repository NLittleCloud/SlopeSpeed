import numpy as np
import torch

from ML.Model2.model_v3.configs import v3_3_control_tcn as config
from ML.Model2.model_v3.data.control_normalization import load_control_statistics
from ML.Model2.model_v3.data.dataset import build_future_segments, build_past_sequence, build_past_stats, build_target_slope
from ML.Model2.model_v3.data.normalization import load_statistics, normalize_arrays
from ML.Model2.model_v3.train import build_model
from .base import BasePredictor
from ..contracts import EvaluationWindow, PredictionResult
from ..paths import MODEL2_V33_CHECKPOINT


class Model2V33Predictor(BasePredictor):
    method_name = "Model2 v3.3"
    representation = "segment"

    def __init__(self, device=None):
        super().__init__(device)
        self.checkpoint = torch.load(MODEL2_V33_CHECKPOINT, map_location=self.device, weights_only=True)
        self.model = build_model(config).to(self.device)
        self.model.load_state_dict(self.checkpoint["model_state_dict"]); self.model.eval()
        self.statistics = load_statistics(); self.control_statistics = load_control_statistics()
        self.parameter_count = sum(p.numel() for p in self.model.parameters())

    def predict(self, window: EvaluationWindow) -> PredictionResult:
        window.validate(future_points=70)
        past, future = window.past_points, window.future_points.iloc[:70]
        past_sequence = build_past_sequence(past, feature_mode="control_tcn")
        past_stats = build_past_stats(past)
        future_segments = build_future_segments(future)
        dummy_target = build_target_slope(future)
        past_sequence, past_stats, future_segments, _ = normalize_arrays(
            past_sequence, past_stats, future_segments, dummy_target,
            self.statistics, feature_mode="control_tcn",
        )
        if not np.isfinite(past_sequence).all() or not np.isfinite(past_stats).all():
            raise ValueError(f"{window.window_id}: non-finite Model2 v3.3 input")
        with torch.inference_mode():
            output = self.model(
                torch.from_numpy(past_sequence).unsqueeze(0).to(self.device),
                torch.from_numpy(past_stats).unsqueeze(0).to(self.device),
            )
        target_stats = self.statistics["target"]["mean_segment_slope_pct"]
        severity_stats = self.control_statistics["uphill_severity_target"]
        mean = (output["mean_slope"][0, :, 0] * target_stats["std"] + target_stats["mean"]).cpu().numpy().astype(np.float64)
        severity = (output["uphill_severity"][0, :, 0] * severity_stats["std"] + severity_stats["mean"]).cpu().numpy().astype(np.float64)
        logits = output["uphill_logits"][0, :, 0].cpu().numpy().astype(np.float64)
        probability = torch.sigmoid(output["uphill_logits"])[0, :, 0].cpu().numpy().astype(np.float64)
        relative = self.relative_distances(window, 70).reshape(7, 10)
        centers = relative.mean(axis=1)
        return PredictionResult(
            self.method_name, self.representation, mean, centers, float(relative[-1, -1]),
            {"window_id": window.window_id, "target_semantics": "mean of 10 raw slope_pct points"},
            {"uphill_severity": severity, "uphill_logits": logits, "uphill_probability": probability},
        )
