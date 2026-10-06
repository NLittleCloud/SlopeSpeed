"""CRS-aware nearest and bilinear sampling of cached DEM rasters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.warp import transform_bounds


def _transform_coordinates(source, lon, lat):
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    if not np.isfinite(lon).all() or not np.isfinite(lat).all():
        raise ValueError("lat/lon contains NaN or inf")
    if np.any((lat < -90) | (lat > 90)) or np.any((lon < -180) | (lon > 180)):
        raise ValueError("Invalid lat/lon range; coordinates may be swapped")
    transformer = Transformer.from_crs("EPSG:4326", source.crs, always_xy=True)
    return transformer.transform(lon, lat)


def sample_nearest(source, lon, lat):
    x, y = _transform_coordinates(source, lon, lat)
    values = np.asarray(
        [item[0] for item in source.sample(zip(x, y), indexes=1, masked=True)],
        dtype=np.float64,
    )
    if source.nodata is not None:
        values[np.isclose(values, source.nodata)] = np.nan
    return values


def sample_bilinear(source, lon, lat):
    x, y = _transform_coordinates(source, lon, lat)
    inverse = ~source.transform
    column_corner, row_corner = inverse @ (np.asarray(x), np.asarray(y))
    # Affine coordinates address pixel corners; integer interpolation indices
    # should address pixel centres.
    column = np.asarray(column_corner) - 0.5
    row = np.asarray(row_corner) - 0.5
    c0 = np.floor(column).astype(np.int64)
    r0 = np.floor(row).astype(np.int64)
    dc = column - c0
    dr = row - r0
    valid = (c0 >= 0) & (r0 >= 0) & (c0 + 1 < source.width) & (r0 + 1 < source.height)
    result = np.full(len(column), np.nan, dtype=np.float64)
    if not valid.any():
        return result
    band = source.read(1, masked=True)
    indexes = np.flatnonzero(valid)
    rr = r0[valid]
    cc = c0[valid]
    neighbours = np.ma.column_stack(
        [band[rr, cc], band[rr, cc + 1], band[rr + 1, cc], band[rr + 1, cc + 1]]
    )
    good = ~np.ma.getmaskarray(neighbours).any(axis=1)
    if good.any():
        weights = np.column_stack(
            [
                (1 - dc[valid]) * (1 - dr[valid]),
                dc[valid] * (1 - dr[valid]),
                (1 - dc[valid]) * dr[valid],
                dc[valid] * dr[valid],
            ]
        )
        interpolated = np.sum(neighbours.filled(np.nan) * weights, axis=1)
        result[indexes[good]] = interpolated[good]
    return result


def sample_dataset(source, lon, lat, method="bilinear"):
    if source.crs is None:
        raise ValueError("DEM raster has no CRS")
    if method == "bilinear":
        return sample_bilinear(source, lon, lat)
    if method == "nearest":
        return sample_nearest(source, lon, lat)
    raise ValueError(f"Unknown DEM sampling method: {method}")


def sample_raster(path, lon, lat, method="bilinear"):
    with rasterio.open(path) as source:
        return sample_dataset(source, lon, lat, method=method)


class RasterTileIndex:
    """Small spatial index routing EPSG:4326 points to local DEM tiles."""

    def __init__(self, paths):
        self.entries = []
        for path in map(Path, paths):
            try:
                with rasterio.open(path) as source:
                    if source.crs is None:
                        continue
                    bounds = transform_bounds(
                        source.crs,
                        "EPSG:4326",
                        *source.bounds,
                        densify_pts=21,
                    )
                    self.entries.append({"path": path, "bounds": bounds})
            except rasterio.errors.RasterioError:
                continue

    def sample(self, lon, lat, method="bilinear"):
        lon = np.asarray(lon, dtype=np.float64)
        lat = np.asarray(lat, dtype=np.float64)
        if lon.shape != lat.shape:
            raise ValueError("lon and lat must have identical shapes")
        if lon.ndim != 1:
            raise ValueError("lon and lat must be one-dimensional")
        if not np.isfinite(lon).all() or not np.isfinite(lat).all():
            raise ValueError("lat/lon contains NaN or inf")

        result = np.full(len(lon), np.nan, dtype=np.float64)
        for entry in self.entries:
            west, south, east, north = entry["bounds"]
            candidates = (
                np.isnan(result)
                & (lon >= west)
                & (lon <= east)
                & (lat >= south)
                & (lat <= north)
            )
            indexes = np.flatnonzero(candidates)
            if not len(indexes):
                continue
            sampled = sample_raster(
                entry["path"],
                lon[indexes],
                lat[indexes],
                method=method,
            )
            valid = np.isfinite(sampled)
            result[indexes[valid]] = sampled[valid]
        return result
