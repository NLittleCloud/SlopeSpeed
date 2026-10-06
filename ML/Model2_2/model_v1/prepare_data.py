"""Prepare non-overlapping point-wise Model2_2 v1 windows with a COP30 prior."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ML.DEM_Benchmark.copernicus_tiles import (
    add_remote_sizes,
    discover_for_road_bounds,
    load_public_tile_names,
    tile_name_for_point,
)
from ML.DEM_Benchmark.dem_sampler import RasterTileIndex
from ML.DEM_Benchmark.download_dem import download_tile, valid_geotiff
from ML.Model2_2.model_v1 import path_config as config
from ML.Model2_2.model_v1.dataset import build_window_arrays

SOURCE_COLUMNS = [
    "district_id",
    "global_road_id",
    "road_id",
    "point_id",
    "distance_m",
    "lat",
    "lon",
    "z",
    "dz",
    "slope_pct",
]
ENRICHED_COLUMNS = SOURCE_COLUMNS + [
    "z_dem",
    "dem_dz",
    "dem_slope_30m",
    "dem_slope_100m",
    "txdot_slope_30m",
    "txdot_slope_100m",
]
WINDOW_COLUMNS = [
    "window_id",
    "district_id",
    "global_road_id",
    "road_id",
    "split",
    "segment_id",
    "start_point_id",
    "past_start_idx",
    "past_end_idx",
    "future_start_idx",
    "future_end_idx",
    "past_start_point_id",
    "past_end_point_id",
    "future_start_point_id",
    "future_end_point_id",
    "start_distance_m",
    "prediction_origin_distance_m",
    "future_end_distance_m",
    "actual_past_distance_m",
    "actual_future_distance_m",
    "dem_coverage",
]


def validate_source_schema(path, required):
    if not path.is_file():
        raise FileNotFoundError(path)
    parquet = pq.ParquetFile(path)
    missing = sorted(set(required) - set(parquet.schema_arrow.names))
    if missing:
        raise ValueError(f"{path} lacks required columns: {missing}")
    return parquet


def load_sources():
    source_metadata = validate_source_schema(config.SOURCE_POINTS, SOURCE_COLUMNS)
    validate_source_schema(
        config.ROAD_SPLIT_PATH, ["global_road_id", "district_id", "split"]
    )
    points = pd.read_parquet(
        config.SOURCE_POINTS,
        columns=SOURCE_COLUMNS,
        filters=[("district_id", "in", list(config.DEVELOPMENT_DISTRICTS))],
    )
    split = pd.read_parquet(
        config.ROAD_SPLIT_PATH,
        columns=["global_road_id", "district_id", "split"],
    )
    if split["global_road_id"].duplicated().any():
        raise ValueError("Frozen road split contains duplicate global_road_id")
    if config.FORBIDDEN_DISTRICT in set(split["district_id"].astype(str)):
        raise ValueError(
            f"Forbidden district present in split: {config.FORBIDDEN_DISTRICT}"
        )
    if not set(split["split"].astype(str)).issubset({"train", "val", "test"}):
        raise ValueError("Frozen split contains an unexpected split label")

    points = points.merge(
        split.rename(columns={"district_id": "split_district_id"}),
        on="global_road_id",
        how="left",
        validate="many_to_one",
    )
    if points["split"].isna().any():
        missing = points.loc[points["split"].isna(), "global_road_id"].unique()
        raise ValueError(f"Roads missing from frozen split: {missing[:5].tolist()}")
    mismatch = (
        points["district_id"].astype(str).ne(points["split_district_id"].astype(str))
    )
    if mismatch.any():
        raise ValueError("district_id differs between points and frozen split")
    points = points.drop(columns="split_district_id").sort_values(
        ["global_road_id", "point_id"], kind="stable"
    )
    points = points.reset_index(drop=True)
    points["_source_row"] = np.arange(len(points), dtype=np.int64)
    return points, split, source_metadata


def assign_valid_segments(points):
    finite_columns = ["distance_m", "lat", "lon", "z", "dz", "slope_pct"]
    finite = np.isfinite(points[finite_columns].to_numpy(np.float64)).all(axis=1)
    same_road = points["global_road_id"].eq(points["global_road_id"].shift())
    point_contiguous = points["point_id"].diff().eq(1)
    distance_increases = points["distance_m"].diff().gt(0)
    previous_valid = pd.Series(finite).shift(fill_value=False).to_numpy(bool)
    continues = (
        finite & previous_valid & same_road.to_numpy() & point_contiguous.to_numpy()
    )
    continues &= distance_increases.to_numpy()
    continues = np.asarray(continues, dtype=bool)
    starts = finite & np.logical_not(continues)
    segment_numbers = np.cumsum(starts, dtype=np.int64)
    points = points.copy()
    points["_valid"] = finite
    points["_segment_id"] = np.where(finite, segment_numbers, -1)
    return points


def build_candidate_windows(points):
    valid = points.loc[points["_valid"]]
    rows = []
    counters = defaultdict(int)
    for segment_id, segment in valid.groupby("_segment_id", sort=False, observed=True):
        count = len(segment)
        if count < config.WINDOW_SIZE:
            continue
        first_source_row = int(segment["_source_row"].iloc[0])
        split = str(segment["split"].iloc[0])
        stride = {
            "train": config.TRAIN_STRIDE,
            "val": config.VAL_STRIDE,
            "test": config.TEST_STRIDE,
        }[split]
        number = 1 + (count - config.WINDOW_SIZE) // stride
        for index in range(number):
            source_start = first_source_row + index * stride
            source_end = source_start + config.WINDOW_SIZE - 1
            frame = points.iloc[source_start : source_end + 1]
            if len(frame) != config.WINDOW_SIZE or not frame["_valid"].all():
                raise RuntimeError("Internal contiguous-window indexing failure")
            counters[split] += 1
            past_end = config.PAST_CONTEXT_POINTS - 1
            future_start = config.PAST_CONTEXT_POINTS
            future_end = config.WINDOW_SIZE - 1
            rows.append(
                {
                    "window_id": f"model2_2_v1_{split}_{counters[split]:08d}",
                    "district_id": str(frame["district_id"].iloc[0]),
                    "global_road_id": str(frame["global_road_id"].iloc[0]),
                    "road_id": int(frame["road_id"].iloc[0]),
                    "split": split,
                    "segment_id": int(segment_id),
                    "source_start_row": source_start,
                    "source_end_row": source_end,
                    "start_point_id": int(frame["point_id"].iloc[0]),
                    "past_start_idx": 0,
                    "past_end_idx": past_end,
                    "future_start_idx": future_start,
                    "future_end_idx": future_end,
                    "past_start_point_id": int(frame["point_id"].iloc[0]),
                    "past_end_point_id": int(frame["point_id"].iloc[past_end]),
                    "future_start_point_id": int(frame["point_id"].iloc[future_start]),
                    "future_end_point_id": int(frame["point_id"].iloc[future_end]),
                    "start_distance_m": float(frame["distance_m"].iloc[0]),
                    "prediction_origin_distance_m": float(
                        frame["distance_m"].iloc[past_end]
                    ),
                    "future_end_distance_m": float(
                        frame["distance_m"].iloc[future_end]
                    ),
                    "actual_past_distance_m": float(
                        frame["distance_m"].iloc[past_end] - frame["distance_m"].iloc[0]
                    ),
                    "actual_future_distance_m": float(
                        frame["distance_m"].iloc[future_end]
                        - frame["distance_m"].iloc[future_start]
                    ),
                    "dem_coverage": np.nan,
                }
            )
    return pd.DataFrame(rows)


def candidate_point_mask(length, windows):
    changes = np.zeros(length + 1, dtype=np.int32)
    starts = windows["source_start_row"].to_numpy(np.int64)
    ends = windows["source_end_row"].to_numpy(np.int64) + 1
    np.add.at(changes, starts, 1)
    np.add.at(changes, ends, -1)
    return np.cumsum(changes[:-1]) > 0


def discover_tiles(candidate_points, *, cache_index=False):
    road_bounds = (
        candidate_points.groupby("global_road_id", observed=True, sort=False)
        .agg(
            south=("lat", "min"),
            north=("lat", "max"),
            west=("lon", "min"),
            east=("lon", "max"),
        )
        .reset_index()
    )
    available = load_public_tile_names(cache_result=cache_index)
    tiles, missing = discover_for_road_bounds(road_bounds, available)
    add_remote_sizes(tiles)
    cached = [
        tile for tile in tiles if valid_geotiff(config.COP30_CACHE_DIR / tile["file"])
    ]
    remaining = [tile for tile in tiles if tile not in cached]
    tile_ids = np.asarray(
        [
            tile_name_for_point(lat, lon)
            for lat, lon in zip(candidate_points["lat"], candidate_points["lon"])
        ],
        dtype=object,
    )
    published = {tile["tile_id"] for tile in tiles}
    expected_coverage = float(np.isin(tile_ids, list(published)).mean() * 100.0)
    return {
        "tiles": tiles,
        "missing_tiles": missing,
        "cached_tiles": cached,
        "remaining_tiles": remaining,
        "estimated_download_bytes": int(
            sum(tile.get("size_bytes") or 0 for tile in remaining)
        ),
        "known_remote_sizes": int(
            sum(tile.get("size_bytes") is not None for tile in remaining)
        ),
        "expected_coverage_pct": expected_coverage,
    }


def describe_distribution(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p5": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def build_plan(points, split, source_metadata, *, cache_index=False):
    points = assign_valid_segments(points)
    windows = build_candidate_windows(points)
    if windows.empty:
        raise RuntimeError("No valid 150-point candidate windows")
    mask = candidate_point_mask(len(points), windows)
    candidate_points = points.loc[mask].copy()
    tile_plan = discover_tiles(candidate_points, cache_index=cache_index)
    counts = (
        windows["split"].value_counts().reindex(["train", "val", "test"], fill_value=0)
    )
    road_counts = (
        split.groupby("split", observed=True)["global_road_id"]
        .nunique()
        .reindex(["train", "val", "test"], fill_value=0)
    )
    estimated_rows = len(windows) * config.WINDOW_SIZE
    estimated_uncompressed = estimated_rows * len(ENRICHED_COLUMNS) * 8
    return {
        "points": points,
        "windows": windows,
        "candidate_points": candidate_points,
        "tile_plan": tile_plan,
        "report": {
            "source": str(config.SOURCE_POINTS),
            "source_rows": int(source_metadata.metadata.num_rows),
            "source_size_bytes": config.SOURCE_POINTS.stat().st_size,
            "source_mtime": datetime.fromtimestamp(
                config.SOURCE_POINTS.stat().st_mtime, timezone.utc
            ).isoformat(),
            "split_source": str(config.ROAD_SPLIT_PATH),
            "districts": sorted(points["district_id"].astype(str).unique().tolist()),
            "roads": int(points["global_road_id"].nunique()),
            "points": len(points),
            "roads_per_split": {key: int(value) for key, value in road_counts.items()},
            "potential_windows_per_split": {
                key: int(value) for key, value in counts.items()
            },
            "candidate_window_points": int(mask.sum()),
            "past_distance_m": describe_distribution(windows["actual_past_distance_m"]),
            "future_distance_m": describe_distribution(
                windows["actual_future_distance_m"]
            ),
            "estimated_enriched_uncompressed_bytes": int(estimated_uncompressed),
        },
    }


def print_plan(plan):
    report = plan["report"]
    tiles = plan["tile_plan"]
    print("Source:", report["source"])
    print("Frozen split:", report["split_source"])
    print("Districts:", ", ".join(report["districts"]))
    print("Roads:", f"{report['roads']:,}")
    print("Points:", f"{report['points']:,}")
    print("Roads per split:", report["roads_per_split"])
    print("Potential windows per split:", report["potential_windows_per_split"])
    print("Past distance m:", report["past_distance_m"])
    print("Future distance m:", report["future_distance_m"])
    print("Required COP30 tiles:", len(tiles["tiles"]))
    print("Cached tiles:", len(tiles["cached_tiles"]))
    print("Tiles to download:", len(tiles["remaining_tiles"]))
    print("Missing public tiles:", len(tiles["missing_tiles"]))
    if tiles["missing_tiles"]:
        print(
            "Missing tile names:",
            ", ".join(tile["tile_id"] for tile in tiles["missing_tiles"]),
        )
    print("Expected DEM coverage %:", f"{tiles['expected_coverage_pct']:.3f}")
    qualifier = (
        ""
        if tiles["known_remote_sizes"] == len(tiles["remaining_tiles"])
        else "at least "
    )
    print(
        "Estimated download:",
        f"{qualifier}{tiles['estimated_download_bytes'] / 1024**2:.1f} MiB",
    )
    print(
        "Estimated enriched data (uncompressed):",
        f"{report['estimated_enriched_uncompressed_bytes'] / 1024**2:.1f} MiB",
    )


def distance_aware_slope(distance, elevation, scale_m):
    """Centered physical-scale slope with one-sided treatment at boundaries."""
    distance = np.asarray(distance, dtype=np.float64)
    elevation = np.asarray(elevation, dtype=np.float64)
    left = np.maximum(distance - scale_m / 2.0, distance[0])
    right = np.minimum(distance + scale_m / 2.0, distance[-1])
    left_z = np.interp(left, distance, elevation)
    right_z = np.interp(right, distance, elevation)
    span = right - left
    result = np.full(len(distance), np.nan, dtype=np.float64)
    valid = span > 0
    result[valid] = 100.0 * (right_z[valid] - left_z[valid]) / span[valid]
    return result


def enrich_points(candidate_points, tile_plan):
    paths = [
        config.COP30_CACHE_DIR / tile["file"]
        for tile in tile_plan["tiles"]
        if valid_geotiff(config.COP30_CACHE_DIR / tile["file"])
    ]
    index = RasterTileIndex(paths)
    result = candidate_points.copy().reset_index(drop=True)
    result["z_dem"] = index.sample(
        result["lon"].to_numpy(np.float64),
        result["lat"].to_numpy(np.float64),
        method=config.DEM_SAMPLE_METHOD,
    )
    for column in (
        "dem_dz",
        "dem_slope_30m",
        "dem_slope_100m",
        "txdot_slope_30m",
        "txdot_slope_100m",
    ):
        result[column] = np.nan

    segments = result.groupby("_segment_id", sort=False, observed=True)
    for number, (_, segment) in enumerate(segments, start=1):
        if number == 1 or number % 1000 == 0:
            print(f"Enriching valid segment {number:,}")
        indexes = segment.index.to_numpy(np.int64)
        distance = segment["distance_m"].to_numpy(np.float64)
        dem = segment["z_dem"].to_numpy(np.float64)
        txdot = segment["z"].to_numpy(np.float64)
        if np.isfinite(dem).all():
            dem_dz = np.empty(len(dem), dtype=np.float64)
            dem_dz[1:] = np.diff(dem)
            dem_dz[0] = dem[1] - dem[0] if len(dem) > 1 else 0.0
            result.loc[indexes, "dem_dz"] = dem_dz
            result.loc[indexes, "dem_slope_30m"] = distance_aware_slope(
                distance, dem, config.TARGET_SCALE_M
            )
            result.loc[indexes, "dem_slope_100m"] = distance_aware_slope(
                distance, dem, config.AUX_TARGET_SCALE_M
            )
        result.loc[indexes, "txdot_slope_30m"] = distance_aware_slope(
            distance, txdot, config.TARGET_SCALE_M
        )
        result.loc[indexes, "txdot_slope_100m"] = distance_aware_slope(
            distance, txdot, config.AUX_TARGET_SCALE_M
        )
    return result


def filter_dem_valid_windows(enriched, windows):
    lookup = enriched.set_index("_source_row", drop=False)
    required = [
        "z_dem",
        "dem_dz",
        "dem_slope_30m",
        "dem_slope_100m",
        "txdot_slope_30m",
        "txdot_slope_100m",
    ]
    accepted = []
    excluded = defaultdict(int)
    for row in windows.itertuples(index=False):
        source_rows = np.arange(row.source_start_row, row.source_end_row + 1)
        if not np.isin(source_rows, lookup.index).all():
            excluded["missing_candidate_points"] += 1
            continue
        frame = lookup.loc[source_rows]
        future = frame.iloc[config.PAST_CONTEXT_POINTS :]
        coverage = float(future["z_dem"].notna().mean())
        if coverage < 1.0:
            excluded["dem_missing"] += 1
            continue
        if not np.isfinite(frame[required].to_numpy(np.float64)).all():
            excluded["derived_feature_invalid"] += 1
            continue
        data = row._asdict()
        data["dem_coverage"] = coverage
        accepted.append(data)
    return pd.DataFrame(accepted), dict(excluded)


class RunningStats:
    def __init__(self, width):
        self.count = 0
        self.total = np.zeros(width, dtype=np.float64)
        self.total_squared = np.zeros(width, dtype=np.float64)

    def update(self, values):
        values = np.asarray(values, dtype=np.float64).reshape(-1, len(self.total))
        self.count += len(values)
        self.total += values.sum(axis=0)
        self.total_squared += np.square(values).sum(axis=0)

    def result(self):
        mean = self.total / self.count
        variance = np.maximum(self.total_squared / self.count - np.square(mean), 0.0)
        std = np.sqrt(variance)
        std[std < 1e-8] = 1.0
        return {"count": self.count, "mean": mean.tolist(), "std": std.tolist()}


def frame_for_window(lookup, row):
    point_ids = np.arange(row.start_point_id, row.future_end_point_id + 1)
    return lookup[str(row.global_road_id)].loc[point_ids].reset_index(drop=True)


def calculate_normalization(enriched, windows):
    road_lookup = {
        str(road_id): road.set_index("point_id", drop=False)
        for road_id, road in enriched.groupby(
            "global_road_id", sort=False, observed=True
        )
    }
    past = RunningStats(len(config.PAST_FEATURES))
    future = RunningStats(len(config.FUTURE_DEM_FEATURES))
    residual = RunningStats(2)
    train_windows = windows.loc[windows["split"].eq("train")]
    for number, row in enumerate(train_windows.itertuples(index=False), start=1):
        if number == 1 or number % 5000 == 0:
            print(f"Normalization window {number:,}/{len(train_windows):,}")
        arrays = build_window_arrays(frame_for_window(road_lookup, row))
        past.update(arrays["past_sequence"])
        future.update(arrays["future_dem_sequence"])
        residual.update(
            np.column_stack(
                [
                    arrays["target_residual_slope_30m"][:, 0],
                    arrays["target_residual_slope_100m"][:, 0],
                ]
            )
        )
    statistics = {
        "source_split": "train",
        "past_sequence": {"features": list(config.PAST_FEATURES), **past.result()},
        "future_dem_sequence": {
            "features": list(config.FUTURE_DEM_FEATURES),
            **future.result(),
            "relative_position_normalized": False,
        },
        "residual_targets": {
            "features": [
                "target_residual_slope_30m",
                "target_residual_slope_100m",
            ],
            **residual.result(),
        },
        "target_definitions": {
            "primary": "target_slope_30m - dem_slope_30m",
            "auxiliary": "target_slope_100m - dem_slope_100m",
            "reporting_units": "slope percentage points",
        },
    }
    # relative_position remains in physical 0..1 form.
    statistics["future_dem_sequence"]["mean"][-1] = 0.0
    statistics["future_dem_sequence"]["std"][-1] = 1.0
    return statistics


def regression_metrics(target, prediction):
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if not len(target):
        return {
            "count": 0,
            "mae": None,
            "rmse": None,
            "median_ae": None,
            "p95_ae": None,
            "correlation": None,
        }
    error = prediction - target
    absolute = np.abs(error)
    correlation = (
        float(np.corrcoef(target, prediction)[0, 1])
        if len(target) > 1 and np.std(target) > 0 and np.std(prediction) > 0
        else None
    )
    return {
        "count": len(target),
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "median_ae": float(np.median(absolute)),
        "p95_ae": float(np.percentile(absolute, 95)),
        "correlation": correlation,
    }


def binary_metrics(target, prediction):
    target = np.asarray(target, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    tp = int(np.sum(target & prediction))
    fp = int(np.sum(~target & prediction))
    fn = int(np.sum(target & ~prediction))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        ),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def calculate_baseline(enriched, windows):
    road_lookup = {
        str(road_id): road.set_index("point_id", drop=False)
        for road_id, road in enriched.groupby(
            "global_road_id", sort=False, observed=True
        )
    }
    collected = defaultdict(lambda: defaultdict(list))
    for number, row in enumerate(windows.itertuples(index=False), start=1):
        if number == 1 or number % 5000 == 0:
            print(f"Baseline window {number:,}/{len(windows):,}")
        frame = frame_for_window(road_lookup, row)
        arrays = build_window_arrays(frame)
        future = frame.iloc[config.PAST_CONTEXT_POINTS :]
        distance = future["distance_m"].to_numpy(np.float64) - float(
            frame["distance_m"].iloc[config.PAST_CONTEXT_POINTS - 1]
        )
        bucket = collected[str(row.split)]
        bucket["target"].append(arrays["target_slope_30m"][:, 0])
        bucket["prediction"].append(future["dem_slope_30m"].to_numpy(np.float64))
        bucket["distance"].append(distance)

    horizons = [(0, 100), (100, 300), (300, 500), (500, 700), (700, 1000)]
    output = {}
    for split, values in collected.items():
        target = np.concatenate(values["target"])
        prediction = np.concatenate(values["prediction"])
        distance = np.concatenate(values["distance"])
        output[split] = {
            "overall": regression_metrics(target, prediction),
            "by_horizon": {},
            "hill_detection": {},
        }
        for low, high in horizons:
            mask = (distance > low) & (distance <= high)
            output[split]["by_horizon"][f"{low}-{high}m"] = regression_metrics(
                target[mask], prediction[mask]
            )
        for threshold in config.HILL_THRESHOLDS:
            output[split]["hill_detection"][str(threshold)] = binary_metrics(
                target >= threshold, prediction >= threshold
            )
    return output


def package_versions():
    names = ("numpy", "pandas", "pyarrow", "rasterio", "pyproj", "torch")
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def build_summary(
    plan,
    windows,
    enriched,
    excluded,
    baseline,
    normalization,
    downloaded_count,
):
    report = plan["report"]
    tiles = plan["tile_plan"]
    return {
        **report,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "package_versions": package_versions(),
        "config": {
            "past_context_points": config.PAST_CONTEXT_POINTS,
            "future_horizon_points": config.FUTURE_HORIZON_POINTS,
            "window_size": config.WINDOW_SIZE,
            "strides": {"train": 150, "val": 150, "test": 150},
            "dem_source": config.DEM_SOURCE,
            "dem_sampling": config.DEM_SAMPLE_METHOD,
            "target_scale_m": config.TARGET_SCALE_M,
            "aux_target_scale_m": config.AUX_TARGET_SCALE_M,
            "seed": config.RANDOM_SEED,
        },
        "final_windows_per_split": {
            key: int(value) for key, value in windows["split"].value_counts().items()
        },
        "output_points": len(enriched),
        "dem_coverage_pct": float(enriched["z_dem"].notna().mean() * 100.0),
        "excluded_windows": excluded,
        "tiles": {
            "required": len(tiles["tiles"]),
            "cached_before": len(tiles["cached_tiles"]),
            "downloaded": downloaded_count,
            "missing_public": [tile["tile_id"] for tile in tiles["missing_tiles"]],
        },
        "past_feature_order": list(config.PAST_FEATURES),
        "future_dem_feature_order": list(config.FUTURE_DEM_FEATURES),
        "target_order": list(config.TARGETS),
        "normalization_source": normalization["source_split"],
        "road_metadata_used_as_input": False,
        "external_holdout_used": False,
        "dem_only_baseline": baseline,
    }


def report_markdown(summary):
    return "\n".join(
        [
            "# Model2_2 v1 data preparation",
            "",
            f"- Source: `{summary['source']}`",
            f"- Frozen split: `{summary['split_source']}`",
            f"- Districts: {', '.join(summary['districts'])}",
            f"- Roads: {summary['roads']:,}",
            f"- Source points: {summary['points']:,}",
            f"- Past points: {config.PAST_CONTEXT_POINTS}",
            f"- Future points: {config.FUTURE_HORIZON_POINTS}",
            f"- Windows: {summary['final_windows_per_split']}",
            f"- DEM coverage: {summary['dem_coverage_pct']:.3f}%",
            f"- Required/cached-before/downloaded tiles: {summary['tiles']['required']}/{summary['tiles']['cached_before']}/{summary['tiles']['downloaded']}",
            f"- Excluded windows: {summary['excluded_windows']}",
            f"- Past features: {summary['past_feature_order']}",
            f"- Future DEM features: {summary['future_dem_feature_order']}",
            f"- Targets: {summary['target_order']}",
            "- Normalization: train only.",
            "- Road metadata are not model inputs. 24_ELP is not used.",
            "",
            "COP30 is a nominal 30 m DSM. Values sampled on the approximately 10 m road grid are correlated and must not be interpreted as independent 10 m observations.",
            "`dem_z_rel` is referenced to DEM elevation at the last known past road point, matching the prediction origin.",
            "The primary future target is the residual `TxDOT slope 30 m - COP30 slope 30 m`; real-world targets remain available in percentage points.",
            "",
            "## DEM-only baseline",
            "```json",
            json.dumps(summary["dem_only_baseline"], ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    )


def run_full(plan):
    config.ensure_directories()
    tile_plan = plan["tile_plan"]
    failures = []
    downloaded = 0
    for tile in tile_plan["remaining_tiles"]:
        try:
            download_tile(tile)
            downloaded += 1
        except (RuntimeError, FileNotFoundError) as error:
            failures.append({"tile_id": tile["tile_id"], "error": str(error)})
            print("WARNING:", error)

    manifest = {
        "source": "Copernicus DEM GLO-30 Public AWS",
        "tiles": tile_plan["tiles"],
        "missing_public_tiles": tile_plan["missing_tiles"],
        "download_failures": failures,
    }
    config.TILE_MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    enriched = enrich_points(plan["candidate_points"], tile_plan)
    windows, excluded = filter_dem_valid_windows(enriched, plan["windows"])
    if windows.empty:
        raise RuntimeError("No windows remain after DEM validation")
    windows = windows[WINDOW_COLUMNS + ["source_start_row", "source_end_row"]]
    used_mask = candidate_point_mask(len(plan["points"]), windows)
    used_source_rows = np.flatnonzero(used_mask)
    enriched = enriched.loc[enriched["_source_row"].isin(used_source_rows)].reset_index(
        drop=True
    )
    normalization = calculate_normalization(enriched, windows)
    baseline = calculate_baseline(enriched, windows)

    enriched[ENRICHED_COLUMNS].to_parquet(config.ENRICHED_POINTS_PATH, index=False)
    windows[WINDOW_COLUMNS].to_parquet(config.WINDOWS_PATH, index=False)
    config.NORMALIZATION_PATH.write_text(
        json.dumps(normalization, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = build_summary(
        plan,
        windows,
        enriched[ENRICHED_COLUMNS],
        excluded,
        baseline,
        normalization,
        downloaded,
    )
    config.SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    config.REPORT_PATH.write_text(report_markdown(summary), encoding="utf-8")
    print("Saved:", config.ENRICHED_POINTS_PATH)
    print("Saved:", config.WINDOWS_PATH)
    print("Saved:", config.NORMALIZATION_PATH)
    print("Saved:", config.REPORT_PATH)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    points, split, source_metadata = load_sources()
    plan = build_plan(points, split, source_metadata, cache_index=not args.dry_run)
    print_plan(plan)
    if args.dry_run:
        print("DRY RUN: no DEM tiles or prepared datasets were written.")
        return
    run_full(plan)


if __name__ == "__main__":
    main()
