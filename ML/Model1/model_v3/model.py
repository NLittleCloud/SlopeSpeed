from __future__ import annotations

import torch
from torch import nn

from ML.Model1.model_v3.geometry_weights import boundary_weights, complexity_components


class RouteReconstructionWeightedResidualGRU(nn.Module):

    def __init__(self, input_size=8, hidden_size=128, output_size=2):
        super().__init__()
        self.before_encoder = nn.GRU(input_size, hidden_size, batch_first=True)
        self.after_encoder = nn.GRU(input_size, hidden_size, batch_first=True)
        self.context_layer = nn.Linear(hidden_size * 2 + 1, hidden_size)
        self.point_predictor = nn.Sequential(
            nn.Linear(hidden_size + 4, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, before, after, baseline, gap_sizes, return_raw=False):
        _, hb = self.before_encoder(before)
        _, ha = self.after_encoder(torch.flip(after, dims=[1]))
        g = (gap_sizes.to(before.dtype) / 150).unsqueeze(1)
        context_input = torch.cat([hb[-1], ha[-1], g], dim=1)
        ctx = torch.tanh(self.context_layer(context_input))
        n = baseline.size(1)
        i = torch.arange(
            1,
            n + 1,
            device=before.device,
            dtype=before.dtype,
        ).unsqueeze(0)
        t = i / (gap_sizes.to(before.dtype).unsqueeze(1) + 1)
        t = t.clamp(max=1).unsqueeze(-1)
        point_input = torch.cat(
            [ctx.unsqueeze(1).expand(-1, n, -1), baseline, t],
            dim=-1,
        )
        raw = self.point_predictor(point_input)
        bw = boundary_weights(gap_sizes, n, before.dtype)
        components = complexity_components(before, after, gap_sizes)
        cw = components["complexity_weight"].view(-1, 1, 1)
        final = raw * bw * cw
        return (raw, final) if return_raw else final
