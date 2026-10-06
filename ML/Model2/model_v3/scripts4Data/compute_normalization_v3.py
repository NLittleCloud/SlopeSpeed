"""Compute independent Model2 v3 statistics from TRAIN windows only."""

from __future__ import annotations

import json

import numpy as np

from ML.Model2.model_v3.data.dataset import SlopeMultitaskForecastDataset
from ML.Model2.model_v3.data.normalization import (
    FUTURE_SEGMENT_FEATURES,
    FUTURE_SEGMENTS_NORMALIZED,
    NORMALIZATION_PATH,
    PAST_SEQUENCE_FEATURES,
    PAST_SEQUENCE_NORMALIZED,
    PAST_STATS_FEATURES,
    PAST_STATS_NORMALIZED,
    TARGET_FEATURE,
)

EPSILON = 1e-8


class RunningMoments:
    def __init__(self):
        self.count = 0
        self.total = 0.0
        self.total_square = 0.0

    def update(self, values):
        values = np.asarray(values, dtype=np.float64).ravel()
        self.count += values.size
        self.total += float(values.sum())
        self.total_square += float(np.square(values).sum())

    def result(self):
        if self.count == 0:
            raise RuntimeError("Нельзя вычислить статистику по пустому набору")
        mean = self.total / self.count
        variance = max(self.total_square / self.count - mean * mean, 0.0)
        return {
            "mean": mean,
            "std": max(float(np.sqrt(variance)), EPSILON),
            "count": self.count,
        }


def _accumulators(names, indexes):
    return {names[index]: RunningMoments() for index in indexes}


def compute_statistics():
    dataset = SlopeMultitaskForecastDataset(split="train", normalize=False)
    past_sequence = _accumulators(PAST_SEQUENCE_FEATURES, PAST_SEQUENCE_NORMALIZED)
    past_stats = _accumulators(PAST_STATS_FEATURES, PAST_STATS_NORMALIZED)
    future_segments = _accumulators(FUTURE_SEGMENT_FEATURES, FUTURE_SEGMENTS_NORMALIZED)
    target = RunningMoments()

    for index in range(len(dataset)):
        item = dataset[index]
        for feature_index in PAST_SEQUENCE_NORMALIZED:
            name = PAST_SEQUENCE_FEATURES[feature_index]
            past_sequence[name].update(item["past_sequence"][:, feature_index])
        for feature_index in PAST_STATS_NORMALIZED:
            name = PAST_STATS_FEATURES[feature_index]
            past_stats[name].update(item["past_stats"][feature_index])
        for feature_index in FUTURE_SEGMENTS_NORMALIZED:
            name = FUTURE_SEGMENT_FEATURES[feature_index]
            future_segments[name].update(item["future_segments"][:, feature_index])
        target.update(item["target_slope"])
        if (index + 1) % 1000 == 0:
            print(f"Обработано TRAIN windows: {index + 1}/{len(dataset)}")

    return {
        "model_version": "Model2_v3",
        "source_split": "train",
        "train_windows": len(dataset),
        "past_sequence": {
            name: moments.result() for name, moments in past_sequence.items()
        },
        "past_stats": {name: moments.result() for name, moments in past_stats.items()},
        "future_segments": {
            name: moments.result() for name, moments in future_segments.items()
        },
        "target": {TARGET_FEATURE: target.result()},
        "classification_target": {
            "name": "slope>=3pct",
            "normalized": False,
        },
    }


def main():
    statistics = compute_statistics()
    NORMALIZATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    NORMALIZATION_PATH.write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Сохранено: {NORMALIZATION_PATH}")


if __name__ == "__main__":
    main()
