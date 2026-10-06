"""Representation-aware reusable metrics."""

from __future__ import annotations

import math
import numpy as np


def regression_metrics(target, prediction):
    target = np.asarray(target, dtype=np.float64).ravel()
    prediction = np.asarray(prediction, dtype=np.float64).ravel()
    error = prediction - target
    absolute = np.abs(error)
    correlation = (
        float(np.corrcoef(target, prediction)[0, 1])
        if len(target) > 1 and np.std(target) > 0 and np.std(prediction) > 0
        else math.nan
    )
    return {
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "median_ae": float(np.median(absolute)),
        "p95_ae": float(np.percentile(absolute, 95)),
        "bias": float(error.mean()),
        "correlation": correlation,
    }


def hill_detection_metrics(target, prediction, threshold=3.0, mode="uphill"):
    target = np.asarray(target)
    prediction = np.asarray(prediction)
    if mode == "uphill":
        truth, predicted = target >= threshold, prediction >= threshold
    elif mode == "downhill":
        truth, predicted = target <= -threshold, prediction <= -threshold
    elif mode == "absolute":
        truth, predicted = np.abs(target) >= threshold, np.abs(prediction) >= threshold
    else:
        raise ValueError(mode)
    tp = int(np.sum(truth & predicted)); fp = int(np.sum(~truth & predicted))
    tn = int(np.sum(~truth & ~predicted)); fn = int(np.sum(truth & ~predicted))
    precision = tp / (tp + fp) if tp + fp else math.nan
    recall = tp / (tp + fn) if tp + fn else math.nan
    f1 = 2 * precision * recall / (precision + recall) if np.isfinite(precision) and np.isfinite(recall) and precision + recall else math.nan
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "accuracy": (tp + tn) / len(truth.ravel())}


def error_distribution(target, prediction):
    error = np.abs(np.asarray(prediction) - np.asarray(target)).ravel()
    edges = [0, 0.25, 0.5, 1, 2, 3, 5, np.inf]
    labels = ["0-0.25", "0.25-0.5", "0.5-1", "1-2", "2-3", "3-5", ">5"]
    counts, _ = np.histogram(error, bins=edges)
    return [{"bin": label, "count": int(count), "percent": 100 * int(count) / len(error)} for label, count in zip(labels, counts)]


def metrics_by_horizon(target, prediction, group_points=10):
    target = np.asarray(target)
    prediction = np.asarray(prediction)
    if target.shape != prediction.shape or target.shape[-1] % group_points:
        raise ValueError("Incompatible horizon arrays")
    return [regression_metrics(target[..., i:i + group_points], prediction[..., i:i + group_points]) for i in range(0, target.shape[-1], group_points)]


def aggregate_points_to_segments(values, segment_points=10):
    """Canonical v3 target rule: reshape 70 points to 7×10 and mean."""
    values = np.asarray(values, dtype=np.float64)
    if values.shape[-1] != 70 or segment_points != 10:
        raise ValueError("Canonical Model2 segment aggregation requires 70 points and groups of 10")
    return values.reshape(*values.shape[:-1], 7, 10).mean(axis=-1)
