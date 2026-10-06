"""COP30 enrichment for runtime routes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ML.DEM_Benchmark import config
from ML.DEM_Benchmark.copernicus_tiles import get_required_tiles
from ML.DEM_Benchmark.dem_sampler import RasterTileIndex
from ML.DEM_Benchmark.download_dem import (
    download_tile,
    valid_geotiff,
)


def ensure_tiles(route: pd.DataFrame) -> list[Path]:
    """
    Download required COP30 tiles if they are not already cached.
    """

    tiles = get_required_tiles(
        float(route["lat"].min()),
        float(route["lat"].max()),
        float(route["lon"].min()),
        float(route["lon"].max()),
    )

    paths = []

    with requests.Session() as session:
        for tile in tiles:

            path = Path(config.CACHE_DIR) / tile["file"]

            if not valid_geotiff(path):
                path = download_tile(
                    tile,
                    session=session,
                )

            paths.append(path)

    return paths


def _centered_slope(
    z: np.ndarray,
    distance: np.ndarray,
    radius_m: float,
) -> np.ndarray:
    """
    Calculate centered slope in percent.

    Example:
    radius_m = 15 -> slope over ~30 m
    radius_m = 50 -> slope over ~100 m
    """

    out = np.full(
        len(z),
        np.nan,
        dtype=np.float64,
    )

    for i in range(len(z)):

        left_distance = distance[i] - radius_m
        right_distance = distance[i] + radius_m

        # At the route boundaries a centered window
        # cannot be calculated.
        if (
            left_distance < distance[0]
            or right_distance > distance[-1]
        ):
            continue

        z_left = np.interp(
            left_distance,
            distance,
            z,
        )

        z_right = np.interp(
            right_distance,
            distance,
            z,
        )

        out[i] = (
            (z_right - z_left)
            / (2.0 * radius_m)
            * 100.0
        )

    return out


def enrich_with_cop30(
    route: pd.DataFrame,
    method: str = "bilinear",
) -> pd.DataFrame:
    """
    Add COP30 elevation and slope features to route.
    """

    required_columns = {
        "point_id",
        "distance_m",
        "lat",
        "lon",
    }

    missing_columns = (
        required_columns
        - set(route.columns)
    )

    if missing_columns:
        raise ValueError(
            "Route missing columns: "
            f"{sorted(missing_columns)}"
        )

    result = (
        route
        .copy()
        .reset_index(drop=True)
    )

    # ---------------------------------------------------------
    # 1. Get COP30 tiles
    # ---------------------------------------------------------

    tile_paths = ensure_tiles(result)

    # ---------------------------------------------------------
    # 2. Sample COP30 elevation
    # ---------------------------------------------------------

    raster_index = RasterTileIndex(
        tile_paths
    )

    z = raster_index.sample(
        result["lon"].to_numpy(
            dtype=np.float64
        ),
        result["lat"].to_numpy(
            dtype=np.float64
        ),
        method=method,
    )

    z = np.asarray(
        z,
        dtype=np.float64,
    )

    # ---------------------------------------------------------
    # 3. Restore isolated missing DEM samples
    # ---------------------------------------------------------

    missing_mask = ~np.isfinite(z)

    missing_count = int(
        missing_mask.sum()
    )

    if missing_count > 0:

        print(
            f"COP30 missing samples: "
            f"{missing_count}. "
            f"Interpolating isolated gaps..."
        )

        # We only allow a small number of missing samples.
        max_allowed = max(
            10,
            int(len(z) * 0.01),
        )

        if missing_count > max_allowed:
            raise RuntimeError(
                "Too many COP30 missing samples: "
                f"{missing_count}/{len(z)}"
            )

        valid_mask = np.isfinite(z)

        if valid_mask.sum() < 2:
            raise RuntimeError(
                "Not enough valid COP30 samples "
                "for interpolation"
            )

        distance = (
            result["distance_m"]
            .to_numpy(dtype=np.float64)
        )

        z[missing_mask] = np.interp(
            distance[missing_mask],
            distance[valid_mask],
            z[valid_mask],
        )

        print(
            f"COP30 gaps restored: "
            f"{missing_count}"
        )

    # Final safety check
    if not np.isfinite(z).all():
        raise RuntimeError(
            "COP30 still contains NaN/inf "
            "after interpolation"
        )

    # ---------------------------------------------------------
    # 4. Calculate DEM features
    # ---------------------------------------------------------

    distance = (
        result["distance_m"]
        .to_numpy(dtype=np.float64)
    )

    dem_dz = np.full(
        len(result),
        np.nan,
        dtype=np.float64,
    )

    dem_dz[1:] = np.diff(z)

    dem_slope_30m = _centered_slope(
        z,
        distance,
        radius_m=15.0,
    )

    dem_slope_100m = _centered_slope(
        z,
        distance,
        radius_m=50.0,
    )

    # ---------------------------------------------------------
    # 5. Add columns
    # ---------------------------------------------------------

    result["z_dem"] = z

    result["dem_dz"] = dem_dz

    result["dem_slope_30m"] = (
        dem_slope_30m
    )

    result["dem_slope_100m"] = (
        dem_slope_100m
    )

    return result