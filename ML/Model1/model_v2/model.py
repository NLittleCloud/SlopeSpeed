from __future__ import annotations

import torch
from torch import nn


class RouteReconstructionResidualGRU(nn.Module):
    """Предсказывает residual в нормализованном target-пространстве.

    Возвращаемое значение не является полным маршрутом. Итог строится явно:
    ``prediction_norm = baseline_norm + residual_prediction``.
    """

    def __init__(
        self,
        input_size: int = 8,
        hidden_size: int = 128,
        output_size: int = 3,
        predict_z_residual: bool = True,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.predict_z_residual = predict_z_residual

        self.before_encoder = nn.GRU(input_size, hidden_size, batch_first=True)
        self.after_encoder = nn.GRU(input_size, hidden_size, batch_first=True)
        self.context_layer = nn.Linear(hidden_size * 2 + 1, hidden_size)
        self.point_predictor = nn.Sequential(
            nn.Linear(hidden_size + output_size + 1, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(
        self,
        before: torch.Tensor,
        after: torch.Tensor,
        baseline: torch.Tensor,
        gap_sizes: torch.Tensor,
    ) -> torch.Tensor:
        """Возвращает residual `(B, max_gap, 3)` без autoregressive loop."""
        if before.ndim != 3 or after.ndim != 3 or baseline.ndim != 3:
            raise ValueError("before, after и baseline должны быть трёхмерными")
        if baseline.size(-1) != self.output_size:
            raise ValueError(
                "Последняя размерность baseline не совпадает с output_size"
            )
        if gap_sizes.ndim != 1 or gap_sizes.size(0) != before.size(0):
            raise ValueError("gap_sizes должен иметь shape (batch,)")

        _, hidden_before = self.before_encoder(before)
        _, hidden_after = self.after_encoder(torch.flip(after, dims=[1]))
        normalized_gap = (gap_sizes.to(before.dtype) / 150.0).unsqueeze(1)
        context = torch.tanh(
            self.context_layer(
                torch.cat([hidden_before[-1], hidden_after[-1], normalized_gap], dim=1)
            )
        )

        max_gap = baseline.size(1)
        positions = torch.arange(
            1, max_gap + 1, device=baseline.device, dtype=baseline.dtype
        ).unsqueeze(0)
        positions = positions / (gap_sizes.to(baseline.dtype).unsqueeze(1) + 1.0)
        positions = positions.clamp(max=1.0).unsqueeze(-1)
        repeated_context = context.unsqueeze(1).expand(-1, max_gap, -1)
        residual = self.point_predictor(
            torch.cat([repeated_context, baseline, positions], dim=-1)
        )
        if not self.predict_z_residual:
            residual = torch.cat(
                [residual[..., :2], torch.zeros_like(residual[..., 2:3])], dim=-1
            )
        return residual
