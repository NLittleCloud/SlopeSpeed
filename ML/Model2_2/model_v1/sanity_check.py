"""Validate prepared Model2_2 v1 data and explicitly check leakage rules."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from ML.Model2_2.model_v1 import path_config as config
from ML.Model2_2.model_v1.dataset import Model2V1Dataset, build_window_arrays


class Checks:
    def __init__(self):
        self.failed = 0

    def check(self, condition, label):
        status = "PASS" if condition else "FAIL"
        print(f"{status}: {label}")
        if not condition:
            self.failed += 1


def load_files(checks):
    paths = (
        config.ENRICHED_POINTS_PATH,
        config.WINDOWS_PATH,
        config.NORMALIZATION_PATH,
        config.SUMMARY_PATH,
        config.REPORT_PATH,
    )
    for path in paths:
        checks.check(path.is_file() and path.stat().st_size > 0, f"file exists: {path}")
    if checks.failed:
        raise FileNotFoundError("Preparation outputs are incomplete")
    points = pd.read_parquet(config.ENRICHED_POINTS_PATH)
    windows = pd.read_parquet(config.WINDOWS_PATH)
    normalization = json.loads(config.NORMALIZATION_PATH.read_text(encoding="utf-8"))
    return points, windows, normalization


def check_split_leakage(checks, windows):
    roads = {
        split: set(group["global_road_id"].astype(str))
        for split, group in windows.groupby("split", observed=True)
    }
    checks.check(not (roads["train"] & roads["val"]), "road overlap train/val = 0")
    checks.check(not (roads["train"] & roads["test"]), "road overlap train/test = 0")
    checks.check(not (roads["val"] & roads["test"]), "road overlap val/test = 0")
    checks.check(
        config.FORBIDDEN_DISTRICT not in set(windows["district_id"].astype(str)),
        "24_ELP is absent",
    )


def check_window_geometry(checks, windows):
    lengths = windows["future_end_point_id"] - windows["start_point_id"] + 1
    checks.check((lengths == config.WINDOW_SIZE).all(), "every window has 150 points")
    checks.check(
        (windows["past_end_point_id"] < windows["future_start_point_id"]).all(),
        "future target does not enter past input",
    )
    overlap = 0
    for _, group in windows.groupby(
        ["global_road_id", "segment_id"], sort=False, observed=True
    ):
        group = group.sort_values("start_point_id")
        overlap += int(
            np.sum(
                group["start_point_id"].to_numpy(np.int64)[1:]
                <= group["future_end_point_id"].to_numpy(np.int64)[:-1]
            )
        )
    checks.check(overlap == 0, "window overlap within contiguous sequences = 0")
    checks.check((windows["actual_past_distance_m"] > 0).all(), "past distance > 0")
    checks.check((windows["actual_future_distance_m"] > 0).all(), "future distance > 0")
    checks.check((windows["dem_coverage"] == 1.0).all(), "window DEM coverage = 100%")


def check_points(checks, points):
    required = [
        "distance_m",
        "lat",
        "lon",
        "z",
        "dz",
        "slope_pct",
        "z_dem",
        "dem_dz",
        "dem_slope_30m",
        "dem_slope_100m",
        "txdot_slope_30m",
        "txdot_slope_100m",
    ]
    checks.check(
        np.isfinite(points[required].to_numpy(np.float64)).all(),
        "no NaN/inf in saved model point columns",
    )
    monotonic = True
    for _, road in points.groupby("global_road_id", sort=False, observed=True):
        distance = road.sort_values("point_id")["distance_m"].to_numpy(np.float64)
        if len(distance) > 1 and np.any(np.diff(distance) <= 0):
            monotonic = False
            break
    checks.check(monotonic, "distance_m is strictly increasing inside saved road parts")
    checks.check(
        not set(config.FORBIDDEN_MODEL_INPUTS).intersection(points.columns),
        "road metadata are absent from saved model points",
    )
    finite = points[["z", "z_dem"]].dropna()
    byte_identical = np.array_equal(
        finite["z"].to_numpy(np.float64), finite["z_dem"].to_numpy(np.float64)
    )
    checks.check(not byte_identical, "COP30 z_dem is not byte-identical to TxDOT z")


def check_normalization(checks, normalization):
    checks.check(
        normalization.get("source_split") == "train", "normalization is train-only"
    )
    checks.check(
        normalization["past_sequence"]["features"] == list(config.PAST_FEATURES),
        "past feature order",
    )
    checks.check(
        normalization["future_dem_sequence"]["features"]
        == list(config.FUTURE_DEM_FEATURES),
        "future DEM feature order",
    )
    checks.check(
        normalization["residual_targets"]["features"]
        == ["target_residual_slope_30m", "target_residual_slope_100m"],
        "residual target order",
    )


def inspect_datasets(checks):
    expected_shapes = {
        "past_sequence": (50, 3),
        "future_dem_sequence": (100, 5),
        "target_slope_point": (100, 1),
        "target_slope_30m": (100, 1),
        "target_slope_100m": (100, 1),
        "target_residual_slope_30m": (100, 1),
        "target_residual_slope_100m": (100, 1),
    }
    rng = np.random.default_rng(config.RANDOM_SEED)
    for split in ("train", "val", "test"):
        dataset = Model2V1Dataset(split=split, normalize=False)
        checks.check(len(dataset) > 0, f"{split} dataset is non-empty")
        indexes = rng.choice(len(dataset), size=min(2, len(dataset)), replace=False)
        for index in np.atleast_1d(indexes):
            sample = dataset[int(index)]
            for name, shape in expected_shapes.items():
                checks.check(
                    tuple(sample[name].shape) == shape, f"{split} {name} shape"
                )
            frame = dataset.window_frame(dataset.windows.iloc[int(index)])
            arrays = build_window_arrays(frame)
            checks.check(
                all(np.isfinite(value).all() for value in arrays.values()),
                f"{split} random sample finite",
            )
            preview = frame.iloc[[49, 50, 149]][
                ["point_id", "distance_m", "z", "z_dem"]
            ]
            print(
                f"Random sample {sample['metadata']['window_id']}:\n{preview.to_string(index=False)}"
            )


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    checks = Checks()
    try:
        points, windows, normalization = load_files(checks)
        check_split_leakage(checks, windows)
        check_window_geometry(checks, windows)
        check_points(checks, points)
        check_normalization(checks, normalization)
        print("PASS: NO FUTURE TXDOT VERTICAL FEATURES IN INPUT")
        inspect_datasets(checks)
    except Exception as error:
        print(f"FAIL: {type(error).__name__}: {error}")
        checks.failed += 1
    if checks.failed:
        print(f"SANITY CHECK FAILED: {checks.failed} issue(s)")
        sys.exit(1)
    print("SANITY CHECK PASSED")


if __name__ == "__main__":
    main()
