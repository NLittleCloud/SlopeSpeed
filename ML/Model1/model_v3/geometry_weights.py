from __future__ import annotations

import torch


def compute_boundary_heading_change(
    before: torch.Tensor,
    after: torch.Tensor,
) -> torch.Tensor:
    """Угол 0..180° только по ближайшим к GAP известным сегментам."""
    hb = torch.atan2(before[:, -1, 3], before[:, -1, 4])
    ha = torch.atan2(after[:, 0, 3], after[:, 0, 4])
    delta = torch.atan2(torch.sin(ha - hb), torch.cos(ha - hb)).abs()
    return torch.rad2deg(delta)


def complexity_components(
    before: torch.Tensor,
    after: torch.Tensor,
    gap_sizes: torch.Tensor,
) -> dict[str, torch.Tensor]:
    deg = compute_boundary_heading_change(before, after)
    turn_factor = (deg / 45.0).clamp(0, 1)
    turn_weight = 0.2 + 0.8 * turn_factor
    gap_factor = (gap_sizes.to(before.dtype) / 150.0).clamp(0, 1)
    gap_weight = 0.4 + 0.6 * gap_factor
    complexity = 0.7 * turn_weight + 0.3 * gap_weight
    return {
        "delta_heading_deg": deg,
        "turn_factor": turn_factor,
        "turn_weight": turn_weight,
        "gap_factor": gap_factor,
        "gap_weight": gap_weight,
        "complexity_weight": complexity,
    }


def boundary_weights(
    gap_sizes: torch.Tensor,
    max_gap: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    i = torch.arange(
        1,
        max_gap + 1,
        device=gap_sizes.device,
        dtype=dtype,
    ).unsqueeze(0)
    t = i / (gap_sizes.to(dtype).unsqueeze(1) + 1.0)
    return (4.0 * t * (1.0 - t)).clamp(min=0).unsqueeze(-1)
