"""Analyze v3.3 targets and save train-subset severity normalization."""

from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ML.Model2.model_v3.configs import v3_3_control_tcn as config
from ML.Model2.model_v3.data.control_normalization import (
    CONTROL_NORMALIZATION_PATH,
)
from ML.Model2.model_v3.data.torch_data import (
    TorchSlopeMultitaskForecastDataset,
)

THRESHOLDS = (2.0, 3.0, 4.0, 5.0, 6.0)


def fixed_train_subset():
    dataset = TorchSlopeMultitaskForecastDataset(
        split="train",
        normalize=False,
        feature_mode="control_tcn",
    )
    generator = torch.Generator().manual_seed(config.TRAIN_SUBSET_SEED)
    count = min(config.TRAIN_SAMPLES, len(dataset))
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    return Subset(dataset, indices)


def collect_targets(dataset):
    mean_parts = []
    severity_parts = []
    loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0)
    for batch in loader:
        mean_parts.append(batch["target_mean_slope"].numpy().reshape(-1))
        severity_parts.append(batch["target_uphill_severity"].numpy().reshape(-1))
    return np.concatenate(mean_parts), np.concatenate(severity_parts)


def describe(values):
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "min": float(values.min()),
        "p1": float(np.percentile(values, 1)),
        "p5": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
    }


def threshold_counts(values):
    return {
        str(int(threshold)): {
            "count": int(np.sum(values >= threshold)),
            "percent": float(np.mean(values >= threshold) * 100.0),
        }
        for threshold in THRESHOLDS
    }


def build_report(mean_slope, severity, windows):
    hidden_mask = (mean_slope < 3.0) & (severity >= 3.0)
    severity_description = describe(severity)
    if severity_description["std"] <= 0:
        raise RuntimeError("Нулевая std нового control target")
    return {
        "experiment_name": config.EXPERIMENT_NAME,
        "source_split": "train",
        "train_subset_windows": windows,
        "train_subset_seed": config.TRAIN_SUBSET_SEED,
        "segment_targets": int(mean_slope.size),
        "uphill_severity_target": {
            "mean": severity_description["mean"],
            "std": severity_description["std"],
            "count": severity_description["count"],
        },
        "mean_slope_distribution": describe(mean_slope),
        "max_30m_uphill_slope_distribution": severity_description,
        "mean_slope_thresholds": threshold_counts(mean_slope),
        "max_30m_uphill_slope_thresholds": threshold_counts(severity),
        "hidden_significant_hills": {
            "criterion": "mean_slope < 3 and max_30m_uphill_slope >= 3",
            "count": int(hidden_mask.sum()),
            "percent_of_all_segments": float(hidden_mask.mean() * 100.0),
            "percent_of_severity_positive_segments": float(
                hidden_mask.sum() / max(np.sum(severity >= 3.0), 1) * 100.0
            ),
        },
    }


def print_report(report):
    print("TRAIN subset windows:", report["train_subset_windows"])
    print("Segment targets:", report["segment_targets"])
    for name in (
        "mean_slope_distribution",
        "max_30m_uphill_slope_distribution",
    ):
        values = report[name]
        print(f"\n{name}")
        print(
            "min={min:.6f} p5={p5:.6f} median={median:.6f} "
            "mean={mean:.6f} p95={p95:.6f} max={max:.6f} std={std:.6f}".format(**values)
        )
    print("\nThreshold counts")
    print("threshold | mean_slope | max_30m_uphill_slope")
    for threshold in THRESHOLDS:
        key = str(int(threshold))
        mean_count = report["mean_slope_thresholds"][key]["count"]
        severity_count = report["max_30m_uphill_slope_thresholds"][key]["count"]
        print(f">= {threshold:.0f}% | {mean_count} | {severity_count}")
    hidden = report["hidden_significant_hills"]
    print(
        "\nHidden by old mean<3 criterion:",
        hidden["count"],
        f"({hidden['percent_of_all_segments']:.3f}% of all segments, "
        f"{hidden['percent_of_severity_positive_segments']:.3f}% of severity positives)",
    )


def main():
    dataset = fixed_train_subset()
    mean_slope, severity = collect_targets(dataset)
    report = build_report(mean_slope, severity, len(dataset))
    CONTROL_NORMALIZATION_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print_report(report)
    print("\nSaved:", CONTROL_NORMALIZATION_PATH)


if __name__ == "__main__":
    main()
