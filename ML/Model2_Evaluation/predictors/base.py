from __future__ import annotations

from abc import ABC, abstractmethod
import torch

from ..contracts import EvaluationWindow, PredictionResult


class BasePredictor(ABC):
    method_name: str
    representation: str

    def __init__(self, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    @abstractmethod
    def predict(self, window: EvaluationWindow) -> PredictionResult:
        raise NotImplementedError

    @staticmethod
    def relative_distances(window: EvaluationWindow, count: int):
        return window.future_points.iloc[:count]["distance_m"].to_numpy(float) - window.prediction_origin_distance_m
