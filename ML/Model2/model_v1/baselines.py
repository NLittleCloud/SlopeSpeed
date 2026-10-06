import torch


def persistence_baseline(past_slope, future_horizon=70):
    return past_slope[:, -1:, :].expand(-1, future_horizon, -1)


def mean_last_five_baseline(past_slope, future_horizon=70):
    return (
        past_slope[:, -5:, :].mean(dim=1, keepdim=True).expand(-1, future_horizon, -1)
    )
