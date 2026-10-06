"""Prepare frozen external 24_ELP data for the unified Model2 evaluation.

Creates COP30-enriched external road points and non-overlapping common
50-past + 100-future windows. No model training and no normalization fitting.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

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
from ML.Model2_2.model_v1.prepare_data import distance_aware_slope
from ML.project_paths import DEM_CACHE, EVALUATION_DATA, PROJECT_ROOT


SOURCE_POINTS = EVALUATION_DATA / "model1_elp" / "test_road_points.parquet"

OUTPUT_DIR = EVALUATION_DATA / "model2_common_elp"

ENRICHED_POINTS_PATH = OUTPUT_DIR / "road_points_dem_enriched.parquet"
WINDOWS_PATH = OUTPUT_DIR / "common_windows.parquet"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"
REPORT_PATH = OUTPUT_DIR / "preparation_report.md"
TILE_MANIFEST_PATH = OUTPUT_DIR / "cop30_tiles.json"

COP30_CACHE_DIR = DEM_CACHE

DISTRICT = "24_ELP"
SPLIT = "elp_test"

PAST_POINTS = 50
FUTURE_POINTS = 100
WINDOW_SIZE = 150
STRIDE = 150

TARGET_SCALE_M = 30.0
AUX_TARGET_SCALE_M = 100.0
DEM_SAMPLE_METHOD = "bilinear"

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
    "heading_sin",
    "heading_cos",
    "curvature",
]

DERIVED_COLUMNS = [
    "z_dem",
    "dem_dz",
    "dem_slope_30m",
    "dem_slope_100m",
    "txdot_slope_30m",
    "txdot_slope_100m",
]


def validate_source() -> pq.ParquetFile:
    if not SOURCE_POINTS.is_file():
        raise FileNotFoundError(f"ELP source not found: {SOURCE_POINTS}")

    parquet = pq.ParquetFile(SOURCE_POINTS)
    names = set(parquet.schema_arrow.names)
    missing = sorted(set(SOURCE_COLUMNS) - names)
    if missing:
        raise ValueError(f"ELP source lacks required columns: {missing}")
    return parquet


def load_points() -> tuple[pd.DataFrame, pq.ParquetFile]:
    metadata = validate_source()
    points = pd.read_parquet(SOURCE_POINTS, columns=SOURCE_COLUMNS)

    districts = set(points["district_id"].astype(str).unique())
    if districts != {DISTRICT}:
        raise ValueError(f"Expected only {DISTRICT}, found {sorted(districts)}")

    points = points.sort_values(
        ["global_road_id", "point_id"], kind="stable"
    ).reset_index(drop=True)

    points["_source_row"] = np.arange(len(points), dtype=np.int64)
    return points, metadata


def assign_valid_segments(points: pd.DataFrame) -> pd.DataFrame:
    """Same continuity policy as Model2_2 development preparation."""
    finite_columns = ["distance_m", "lat", "lon", "z", "dz", "slope_pct"]
    finite = np.isfinite(points[finite_columns].to_numpy(np.float64)).all(axis=1)

    same_road = points["global_road_id"].eq(points["global_road_id"].shift())
    point_contiguous = points["point_id"].diff().eq(1)
    distance_increases = points["distance_m"].diff().gt(0)
    previous_valid = pd.Series(finite).shift(fill_value=False).to_numpy(bool)

    continues = (
        finite
        & previous_valid
        & same_road.to_numpy()
        & point_contiguous.to_numpy()
        & distance_increases.to_numpy()
    )

    continues = np.asarray(continues, dtype=bool)
    starts = finite & np.logical_not(continues)
    segment_numbers = np.cumsum(starts, dtype=np.int64)

    result = points.copy()
    result["_valid"] = finite
    result["_segment_id"] = np.where(finite, segment_numbers, -1)
    return result


def build_candidate_windows(points: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic non-overlapping external 50+100 windows."""
    valid = points.loc[points["_valid"]]
    rows = []
    counter = 0

    for segment_id, segment in valid.groupby(
        "_segment_id", sort=False, observed=True
    ):
        count = len(segment)
        if count < WINDOW_SIZE:
            continue

        first_source_row = int(segment["_source_row"].iloc[0])
        number = 1 + (count - WINDOW_SIZE) // STRIDE

        for index in range(number):
            source_start = first_source_row + index * STRIDE
            source_end = source_start + WINDOW_SIZE - 1
            frame = points.iloc[source_start : source_end + 1]

            if len(frame) != WINDOW_SIZE or not frame["_valid"].all():
                raise RuntimeError("Contiguous ELP window indexing failure")

            if frame["global_road_id"].nunique() != 1:
                raise RuntimeError("Window crosses a road boundary")

            counter += 1
            past_end = PAST_POINTS - 1
            future_start = PAST_POINTS
            future_end = WINDOW_SIZE - 1

            rows.append(
                {
                    "window_id": f"model2_external_elp_{counter:08d}",
                    "dataset_name": "24_ELP",
                    "district_id": DISTRICT,
                    "global_road_id": str(frame["global_road_id"].iloc[0]),
                    "road_id": int(frame["road_id"].iloc[0]),
                    "split": SPLIT,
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
                        frame["distance_m"].iloc[past_end]
                        - frame["distance_m"].iloc[0]
                    ),
                    "actual_future_distance_m": float(
                        frame["distance_m"].iloc[future_end]
                        - frame["distance_m"].iloc[future_start]
                    ),
                    "dem_coverage": np.nan,
                }
            )

    return pd.DataFrame(rows)


def candidate_point_mask(length: int, windows: pd.DataFrame) -> np.ndarray:
    changes = np.zeros(length + 1, dtype=np.int32)
    starts = windows["source_start_row"].to_numpy(np.int64)
    ends = windows["source_end_row"].to_numpy(np.int64) + 1
    np.add.at(changes, starts, 1)
    np.add.at(changes, ends, -1)
    return np.cumsum(changes[:-1]) > 0


def discover_tiles(candidate_points: pd.DataFrame, cache_index: bool) -> dict:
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
        tile
        for tile in tiles
        if valid_geotiff(COP30_CACHE_DIR / tile["file"])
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
    expected_coverage = float(
        np.isin(tile_ids, list(published)).mean() * 100.0
    )

    return {
        "tiles": tiles,
        "missing_tiles": missing,
        "cached_tiles": cached,
        "remaining_tiles": remaining,
        "estimated_download_bytes": int(
            sum(tile.get("size_bytes") or 0 for tile in remaining)
        ),
        "expected_coverage_pct": expected_coverage,
    }


def build_plan() -> dict:
    points, source_metadata = load_points()
    points = assign_valid_segments(points)
    windows = build_candidate_windows(points)

    if windows.empty:
        raise RuntimeError("No valid 150-point ELP candidate windows")

    mask = candidate_point_mask(len(points), windows)
    candidate_points = points.loc[mask].copy()
    tile_plan = discover_tiles(candidate_points, cache_index=True)

    return {
        "points": points,
        "source_metadata": source_metadata,
        "windows": windows,
        "candidate_points": candidate_points,
        "tile_plan": tile_plan,
    }


def print_plan(plan: dict) -> None:
    points = plan["points"]
    windows = plan["windows"]
    tiles = plan["tile_plan"]

    print("=" * 68)
    print("24_ELP EXTERNAL PREPARATION PLAN")
    print("=" * 68)
    print("Source:", SOURCE_POINTS)
    print("Source points:", f"{len(points):,}")
    print("Source roads:", f"{points['global_road_id'].nunique():,}")
    print("Candidate windows:", f"{len(windows):,}")
    print("Candidate roads:", f"{windows['global_road_id'].nunique():,}")
    print("Window policy:", f"{PAST_POINTS} past + {FUTURE_POINTS} future")
    print("Stride:", STRIDE, "(non-overlapping)")
    print("Required COP30 tiles:", len(tiles["tiles"]))
    print("Already cached:", len(tiles["cached_tiles"]))
    print("Need download:", len(tiles["remaining_tiles"]))
    print("Missing public tiles:", len(tiles["missing_tiles"]))
    print(
        "Expected DEM coverage:",
        f"{tiles['expected_coverage_pct']:.3f}%",
    )
    print(
        "Estimated download:",
        f"{tiles['estimated_download_bytes'] / 1024**2:.1f} MiB",
    )

    if tiles["missing_tiles"]:
        print(
            "Missing tile IDs:",
            ", ".join(t["tile_id"] for t in tiles["missing_tiles"]),
        )


def download_tiles(tile_plan: dict) -> tuple[int, list[dict]]:
    COP30_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    failures = []

    for number, tile in enumerate(tile_plan["remaining_tiles"], start=1):
        print(
            f"Downloading COP30 {number}/{len(tile_plan['remaining_tiles'])}: "
            f"{tile['tile_id']}"
        )
        try:
            download_tile(tile)
            downloaded += 1
        except (RuntimeError, FileNotFoundError, OSError) as error:
            failures.append(
                {"tile_id": tile["tile_id"], "error": str(error)}
            )
            print("WARNING:", error)

    return downloaded, failures


def enrich_points(
    candidate_points: pd.DataFrame,
    tile_plan: dict,
) -> pd.DataFrame:
    paths = [
        COP30_CACHE_DIR / tile["file"]
        for tile in tile_plan["tiles"]
        if valid_geotiff(COP30_CACHE_DIR / tile["file"])
    ]

    if not paths:
        raise RuntimeError("No valid COP30 GeoTIFF files available")

    index = RasterTileIndex(paths)
    result = candidate_points.copy().reset_index(drop=True)

    print("Sampling COP30...")
    result["z_dem"] = index.sample(
        result["lon"].to_numpy(np.float64),
        result["lat"].to_numpy(np.float64),
        method=DEM_SAMPLE_METHOD,
    )

    for column in DERIVED_COLUMNS[1:]:
        result[column] = np.nan

    segments = result.groupby("_segment_id", sort=False, observed=True)

    for number, (_, segment) in enumerate(segments, start=1):
        if number == 1 or number % 500 == 0:
            print(f"Enriching ELP segment {number:,}")

        indexes = segment.index.to_numpy(np.int64)
        distance = segment["distance_m"].to_numpy(np.float64)
        dem = segment["z_dem"].to_numpy(np.float64)
        txdot = segment["z"].to_numpy(np.float64)

        if np.isfinite(dem).all():
            dem_dz = np.empty(len(dem), dtype=np.float64)
            if len(dem) > 1:
                dem_dz[1:] = np.diff(dem)
                dem_dz[0] = dem[1] - dem[0]
            else:
                dem_dz[0] = 0.0

            result.loc[indexes, "dem_dz"] = dem_dz
            result.loc[indexes, "dem_slope_30m"] = distance_aware_slope(
                distance, dem, TARGET_SCALE_M
            )
            result.loc[indexes, "dem_slope_100m"] = distance_aware_slope(
                distance, dem, AUX_TARGET_SCALE_M
            )

        result.loc[indexes, "txdot_slope_30m"] = distance_aware_slope(
            distance, txdot, TARGET_SCALE_M
        )
        result.loc[indexes, "txdot_slope_100m"] = distance_aware_slope(
            distance, txdot, AUX_TARGET_SCALE_M
        )

    return result


def filter_valid_windows(
    enriched: pd.DataFrame,
    windows: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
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

    for number, row in enumerate(windows.itertuples(index=False), start=1):
        if number == 1 or number % 2000 == 0:
            print(f"Validating ELP window {number:,}/{len(windows):,}")

        source_rows = np.arange(
            row.source_start_row, row.source_end_row + 1
        )

        if not np.isin(source_rows, lookup.index).all():
            excluded["missing_candidate_points"] += 1
            continue

        frame = lookup.loc[source_rows]
        future = frame.iloc[PAST_POINTS:]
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


def keep_used_points(
    enriched: pd.DataFrame,
    windows: pd.DataFrame,
) -> pd.DataFrame:
    ranges = [
        np.arange(
            int(row.source_start_row),
            int(row.source_end_row) + 1,
            dtype=np.int64,
        )
        for row in windows.itertuples(index=False)
    ]
    used_rows = np.unique(np.concatenate(ranges))
    return (
        enriched.loc[enriched["_source_row"].isin(used_rows)]
        .sort_values(["global_road_id", "point_id"], kind="stable")
        .reset_index(drop=True)
    )


def sanity_checks(
    points: pd.DataFrame,
    windows: pd.DataFrame,
) -> dict:
    if windows.empty:
        raise RuntimeError("No final ELP windows")

    if set(windows["district_id"].astype(str)) != {DISTRICT}:
        raise RuntimeError("Non-ELP district entered external windows")

    if set(windows["split"].astype(str)) != {SPLIT}:
        raise RuntimeError("Unexpected external split")

    if windows["window_id"].duplicated().any():
        raise RuntimeError("Duplicate external window_id")

    numeric_required = [
        "road_id",
        "point_id",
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

    numeric_values = points[numeric_required].to_numpy(dtype=np.float64)

    if not np.isfinite(numeric_values).all():
        bad_counts = {
            column: int(
                (~np.isfinite(points[column].to_numpy(dtype=np.float64))).sum()
            )
            for column in numeric_required
        }
        bad_counts = {k: v for k, v in bad_counts.items() if v > 0}
        raise RuntimeError(
            f"Non-finite numeric values remain in saved external points: {bad_counts}"
        )

    # Verify exact 150-point reconstruction by road/point ids.
    lookup = {
        str(road_id): road.set_index("point_id", drop=False)
        for road_id, road in points.groupby(
            "global_road_id", sort=False, observed=True
        )
    }

    checked = 0
    for row in windows.itertuples(index=False):
        road = lookup[str(row.global_road_id)]
        ids = np.arange(
            int(row.start_point_id),
            int(row.future_end_point_id) + 1,
        )
        frame = road.loc[ids]
        if len(frame) != WINDOW_SIZE:
            raise RuntimeError(
                f"{row.window_id}: expected {WINDOW_SIZE} points, got {len(frame)}"
            )
        if int(frame["point_id"].iloc[PAST_POINTS - 1]) != int(row.past_end_point_id):
            raise RuntimeError(f"{row.window_id}: prediction origin mismatch")
        checked += 1

    return {
        "windows_checked": checked,
        "unique_windows": int(windows["window_id"].nunique()),
        "roads": int(windows["global_road_id"].nunique()),
        "saved_points": int(len(points)),
        "dem_coverage_pct": float(points["z_dem"].notna().mean() * 100.0),
        "districts": sorted(windows["district_id"].astype(str).unique().tolist()),
        "split": sorted(windows["split"].astype(str).unique().tolist()),
        "window_size": WINDOW_SIZE,
        "past_points": PAST_POINTS,
        "future_points": FUTURE_POINTS,
        "stride": STRIDE,
        "normalization_refit": False,
        "training_performed": False,
    }


def save_outputs(
    plan: dict,
    enriched: pd.DataFrame,
    windows: pd.DataFrame,
    excluded: dict,
    downloaded: int,
    failures: list[dict],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    final_points = keep_used_points(enriched, windows)

    save_columns = SOURCE_COLUMNS + DERIVED_COLUMNS
    final_points[save_columns].to_parquet(
        ENRICHED_POINTS_PATH, index=False
    )

    # source_start/source_end are preparation-only indices and are intentionally
    # kept in the window manifest because they are useful for reproducibility.
    windows.to_parquet(WINDOWS_PATH, index=False)

    checks = sanity_checks(final_points, windows)

    tile_manifest = {
        "source": "Copernicus DEM GLO-30 Public AWS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tiles": plan["tile_plan"]["tiles"],
        "missing_public_tiles": plan["tile_plan"]["missing_tiles"],
        "download_failures": failures,
    }
    TILE_MANIFEST_PATH.write_text(
        json.dumps(tile_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "24_ELP",
        "role": "frozen external holdout",
        "source_points": str(SOURCE_POINTS),
        "source_rows": int(plan["source_metadata"].metadata.num_rows),
        "candidate_windows": int(len(plan["windows"])),
        "final_windows": int(len(windows)),
        "excluded_windows": excluded,
        "downloaded_tiles": downloaded,
        "download_failures": failures,
        "outputs": {
            "enriched_points": str(ENRICHED_POINTS_PATH),
            "common_windows": str(WINDOWS_PATH),
            "cop30_tiles": str(TILE_MANIFEST_PATH),
        },
        "window_policy": {
            "past_points": PAST_POINTS,
            "future_points": FUTURE_POINTS,
            "window_size": WINDOW_SIZE,
            "stride": STRIDE,
            "overlap": False,
        },
        "dem": {
            "source": "COP30",
            "sampling": DEM_SAMPLE_METHOD,
            "slope_30m_scale_m": TARGET_SCALE_M,
            "slope_100m_scale_m": AUX_TARGET_SCALE_M,
        },
        "normalization": {
            "refitted_on_elp": False,
            "note": (
                "Frozen development normalizations remain owned by each predictor. "
                "No statistics are fitted on 24_ELP."
            ),
        },
        "sanity": checks,
    }

    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = f"""# 24_ELP common external preparation

- Role: **frozen external holdout**
- Source: `{SOURCE_POINTS}`
- District: `{DISTRICT}`
- Source rows: {manifest['source_rows']:,}
- Candidate windows: {manifest['candidate_windows']:,}
- Final windows: {manifest['final_windows']:,}
- Final roads: {checks['roads']:,}
- Saved enriched points: {checks['saved_points']:,}
- Window: {PAST_POINTS} past + {FUTURE_POINTS} future
- Stride: {STRIDE} points, non-overlapping
- DEM: COP30, `{DEM_SAMPLE_METHOD}` sampling
- DEM coverage in saved points: {checks['dem_coverage_pct']:.6f}%
- Downloaded COP30 tiles this run: {downloaded}
- Excluded windows: `{excluded}`
- Normalization refitted on ELP: **NO**
- Training performed: **NO**

## Outputs

- `{ENRICHED_POINTS_PATH}`
- `{WINDOWS_PATH}`
- `{MANIFEST_PATH}`
- `{TILE_MANIFEST_PATH}`

## Intended evaluation

- Model2 v1: first 70 future points, native `slope_pct`.
- Model2 v3.3: 7 native future segments over the common ~700 m horizon.
- Model2_2 v1: all 100 future points, native `txdot_slope_30m`.
- COP30: `dem_slope_30m`.
- Cross-model statistics must respect the target-semantics policy from
  `ML/Model2_Evaluation/README.md`; raw `slope_pct` and
  `txdot_slope_30m` are not treated as identical targets.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")

    print()
    print("=" * 68)
    print("24_ELP EXTERNAL DATA READY")
    print("=" * 68)
    print("Final windows:", f"{len(windows):,}")
    print("Roads:", f"{checks['roads']:,}")
    print("Saved points:", f"{len(final_points):,}")
    print("DEM coverage:", f"{checks['dem_coverage_pct']:.6f}%")
    print("Excluded:", excluded)
    print("Enriched:", ENRICHED_POINTS_PATH)
    print("Windows:", WINDOWS_PATH)
    print("Manifest:", MANIFEST_PATH)
    print("Report:", REPORT_PATH)
    print()
    print("No training performed.")
    print("No normalization fitted on 24_ELP.")


def run() -> None:
    plan = build_plan()
    print_plan(plan)

    if plan["tile_plan"]["missing_tiles"]:
        raise RuntimeError(
            "Some required ELP COP30 tile IDs are not published. "
            "See the preparation plan above."
        )

    downloaded, failures = download_tiles(plan["tile_plan"])

    if failures:
        raise RuntimeError(
            "COP30 downloads failed. Re-run the script after checking the "
            "connection/cache. Existing valid tiles will be reused. "
            f"Failures: {failures}"
        )

    enriched = enrich_points(
        plan["candidate_points"],
        plan["tile_plan"],
    )
    windows, excluded = filter_valid_windows(
        enriched,
        plan["windows"],
    )

    if windows.empty:
        raise RuntimeError("No ELP windows remain after DEM validation")

    save_outputs(
        plan,
        enriched,
        windows,
        excluded,
        downloaded,
        failures,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect ELP windows and COP30 requirements without writing data.",
    )
    args = parser.parse_args()

    plan = build_plan()
    print_plan(plan)

    if args.dry_run:
        print()
        print("DRY RUN: nothing downloaded or written.")
        return

    if plan["tile_plan"]["missing_tiles"]:
        raise RuntimeError(
            "Required COP30 tiles are absent from the public tile list."
        )

    downloaded, failures = download_tiles(plan["tile_plan"])
    if failures:
        raise RuntimeError(
            "Some COP30 downloads failed. Re-run safely; valid cached tiles "
            f"will be reused. Failures: {failures}"
        )

    enriched = enrich_points(plan["candidate_points"], plan["tile_plan"])
    windows, excluded = filter_valid_windows(enriched, plan["windows"])

    if windows.empty:
        raise RuntimeError("No ELP windows remain after DEM validation")

    save_outputs(
        plan,
        enriched,
        windows,
        excluded,
        downloaded,
        failures,
    )


if __name__ == "__main__":
    main()
