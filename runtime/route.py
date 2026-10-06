"""Prepare an arbitrary lat/lon route on an approximately uniform metric grid."""
from __future__ import annotations
import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_000.0

def _segment_distances(lat, lon):
    lat_r, lon_r = np.radians(lat), np.radians(lon)
    dlat, dlon = np.diff(lat_r), np.diff(lon_r)
    mean_lat = (lat_r[:-1] + lat_r[1:]) / 2.0
    return np.hypot(EARTH_RADIUS_M*np.cos(mean_lat)*dlon, EARTH_RADIUS_M*dlat)

def prepare_route(points, step_m: float = 10.0) -> pd.DataFrame:
    if isinstance(points, pd.DataFrame):
        if not {"lat","lon"}.issubset(points.columns):
            raise ValueError("Route DataFrame must contain lat and lon")
        raw = points[["lat","lon"]].to_numpy(np.float64)
    else:
        raw = np.asarray(list(points), dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 2 or len(raw) < 2:
        raise ValueError("Route must contain at least two (lat, lon) points")
    if not np.isfinite(raw).all() or step_m <= 0:
        raise ValueError("Invalid route or step")
    seg = _segment_distances(raw[:,0], raw[:,1])
    raw = raw[np.r_[True, seg > 1e-6]]
    if len(raw) < 2: raise ValueError("Route has zero length")
    seg = _segment_distances(raw[:,0], raw[:,1])
    chainage = np.r_[0.0, np.cumsum(seg)]
    total = float(chainage[-1])
    target = np.arange(0.0, total, step_m)
    if len(target) == 0 or not np.isclose(target[-1], total):
        target = np.r_[target, total]
    lat = np.interp(target, chainage, raw[:,0])
    lon_u = np.unwrap(np.radians(raw[:,1]))
    lon = np.degrees(np.interp(target, chainage, lon_u))
    lon = (lon + 180.0) % 360.0 - 180.0
    return pd.DataFrame({"point_id":np.arange(len(target),dtype=np.int64),
                         "distance_m":target,"lat":lat,"lon":lon})
