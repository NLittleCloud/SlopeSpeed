"""Baselines producing the same seven segment targets as Model2 v2."""

from __future__ import annotations

import torch

NUM_SEGMENTS = 7
SEGMENT_POINTS = 10
FUTURE_HORIZON = NUM_SEGMENTS * SEGMENT_POINTS


def _as_sequence(values):
    if values.ndim == 2:
        values = values.unsqueeze(-1)
    if values.ndim != 3 or values.size(-1) != 1:
        raise ValueError("Ожидается tensor формы (B, T) или (B, T, 1)")
    return values


def _aggregate_future_points(values):
    values = _as_sequence(values)
    if values.size(1) != FUTURE_HORIZON:
        raise ValueError(f"Ожидалось {FUTURE_HORIZON} будущих точек")
    return values.reshape(-1, NUM_SEGMENTS, SEGMENT_POINTS, 1).mean(dim=2)


def last_slope_baseline(past_slope):
    past_slope = _as_sequence(past_slope)
    return past_slope[:, -1:, :].expand(-1, NUM_SEGMENTS, -1)


def mean_last5_baseline(past_slope):
    past_slope = _as_sequence(past_slope)
    mean = past_slope[:, -5:, :].mean(dim=1, keepdim=True)
    return mean.expand(-1, NUM_SEGMENTS, -1)


def linear_slope_trend_baseline(past_slope, fit_points=20):
    past_slope = _as_sequence(past_slope)
    y = past_slope[:, -fit_points:, 0]
    x = torch.arange(fit_points, device=y.device, dtype=y.dtype)
    x_centered = x - x.mean()
    slope = torch.sum((y - y.mean(dim=1, keepdim=True)) * x_centered, dim=1)
    slope = slope / torch.sum(x_centered.square())
    intercept = y.mean(dim=1) - slope * x.mean()
    future_x = torch.arange(
        fit_points,
        fit_points + FUTURE_HORIZON,
        device=y.device,
        dtype=y.dtype,
    )
    prediction = slope[:, None] * future_x + intercept[:, None]
    return _aggregate_future_points(prediction)


def _linear_coefficients(past_z, step_m):
    past_z = _as_sequence(past_z)[:, :, 0]
    count = past_z.size(1)
    distance = torch.arange(count, device=past_z.device, dtype=past_z.dtype) * step_m
    distance = distance - distance[-1]
    centered = distance - distance.mean()
    coefficient = torch.sum(
        (past_z - past_z.mean(dim=1, keepdim=True)) * centered, dim=1
    ) / torch.sum(centered.square())
    return coefficient


def linear_z_extrapolation_baseline(past_z, step_m=10.0):
    dz_dd = _linear_coefficients(past_z, step_m)
    slope_pct = dz_dd * 100.0
    return slope_pct[:, None, None].expand(-1, NUM_SEGMENTS, -1)


def quadratic_z_extrapolation_baseline(past_z, step_m=10.0, ridge=1e-8):
    past_z = _as_sequence(past_z)[:, :, 0]
    batch_size, count = past_z.shape
    distance = torch.arange(count, device=past_z.device, dtype=past_z.dtype) * step_m
    distance = distance - distance[-1]
    scale = max(float(abs(distance[0])), step_m)
    u = distance / scale
    design = torch.stack([u.square(), u, torch.ones_like(u)], dim=1)
    gram = design.T @ design
    regularizer = ridge * torch.eye(3, device=past_z.device, dtype=past_z.dtype)
    coefficients = torch.linalg.solve(
        gram + regularizer,
        design.T @ past_z.T,
    ).T

    future_distance = (
        torch.arange(
            1,
            FUTURE_HORIZON + 1,
            device=past_z.device,
            dtype=past_z.dtype,
        )
        * step_m
    )
    future_u = future_distance / scale
    derivative = (2.0 * coefficients[:, 0:1] * future_u + coefficients[:, 1:2]) / scale
    slope_points = derivative * 100.0

    linear_fallback = _linear_coefficients(past_z.unsqueeze(-1), step_m) * 100.0
    invalid = ~torch.isfinite(slope_points).all(dim=1)
    if invalid.any():
        slope_points[invalid] = linear_fallback[invalid, None]
    if slope_points.shape != (batch_size, FUTURE_HORIZON):
        raise RuntimeError("Некорректная форма quadratic baseline")
    return _aggregate_future_points(slope_points)
