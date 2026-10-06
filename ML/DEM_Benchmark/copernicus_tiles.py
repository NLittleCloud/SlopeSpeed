"""Discover public Copernicus GLO-30 COG tiles without credentials."""

from __future__ import annotations

import math
import re
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests

from ML.DEM_Benchmark import config

TILE_NAME_PATTERN = re.compile(r"^Copernicus_DSM_COG_10_[NS]\d{2}_00_[EW]\d{3}_00_DEM$")


def _coordinate_code(value: int, positive: str, negative: str, width: int) -> str:
    hemisphere = positive if value >= 0 else negative
    return f"{hemisphere}{abs(value):0{width}d}_00"


def tile_name_for_cell(south: int, west: int) -> str:
    """Return the official GLO-30 name for a 1 x 1 degree cell."""
    latitude = _coordinate_code(south, "N", "S", 2)
    longitude = _coordinate_code(west, "E", "W", 3)
    return f"Copernicus_DSM_COG_10_{latitude}_{longitude}_DEM"


def tile_name_for_point(lat: float, lon: float) -> str:
    if not np.isfinite(lat) or not np.isfinite(lon):
        raise ValueError("Cannot identify a DEM tile for non-finite lat/lon")
    if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
        raise ValueError(f"Invalid geographic coordinate: lat={lat}, lon={lon}")
    # A point exactly on +90/+180 belongs to the last valid cell.
    south = min(math.floor(lat), 89)
    west = min(math.floor(lon), 179)
    return tile_name_for_cell(south, west)


def object_key(tile_name: str) -> str:
    return f"{tile_name}/{tile_name}.tif"


def public_url(tile_name: str) -> str:
    return f"{config.S3_HTTPS_BASE_URL}/{quote(object_key(tile_name))}"


def parse_tile_list(text: str) -> set[str]:
    names = {line.strip().rstrip("/") for line in text.splitlines() if line.strip()}
    invalid = sorted(name for name in names if not TILE_NAME_PATTERN.fullmatch(name))
    if invalid:
        example = ", ".join(invalid[:3])
        raise ValueError(f"Unexpected entries in Copernicus tileList.txt: {example}")
    if not names:
        raise ValueError("Copernicus tileList.txt is empty")
    return names


def load_public_tile_names(
    session: requests.Session | None = None,
    *,
    cache_result: bool = False,
) -> set[str]:
    """Load the official public tile index, using a local cached copy if present."""
    cache_path = config.TILE_LIST_CACHE_PATH
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        return parse_tile_list(cache_path.read_text(encoding="utf-8"))

    session = session or requests.Session()
    response = session.get(
        config.TILE_LIST_URL,
        timeout=(config.HTTP_CONNECT_TIMEOUT_S, config.HTTP_READ_TIMEOUT_S),
    )
    response.raise_for_status()
    names = parse_tile_list(response.text)
    if cache_result:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(".part")
        temporary.write_text(response.text, encoding="utf-8")
        temporary.replace(cache_path)
    return names


def get_required_tiles(
    min_lat: float,
    max_lat: float,
    min_lon: float,
    max_lon: float,
) -> list[dict]:
    """Return candidate 1-degree GLO-30 objects intersecting a geographic bbox."""
    values = np.asarray([min_lat, max_lat, min_lon, max_lon], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Tile-discovery bbox contains NaN or inf")
    if min_lat > max_lat or min_lon > max_lon:
        raise ValueError("Invalid tile-discovery bbox ordering")
    if min_lat < -90 or max_lat > 90 or min_lon < -180 or max_lon > 180:
        raise ValueError("Tile-discovery bbox is outside EPSG:4326 bounds")

    south_start = max(math.floor(min_lat), -90)
    south_stop = min(math.floor(max_lat), 89)
    west_start = max(math.floor(min_lon), -180)
    west_stop = min(math.floor(max_lon), 179)
    records = []
    for south in range(south_start, south_stop + 1):
        for west in range(west_start, west_stop + 1):
            name = tile_name_for_cell(south, west)
            records.append(
                {
                    "tile_id": name,
                    "south": float(south),
                    "north": float(south + 1),
                    "west": float(west),
                    "east": float(west + 1),
                    "object_key": object_key(name),
                    "url": public_url(name),
                    "file": f"{name}.tif",
                }
            )
    return records


def discover_for_road_bounds(road_bounds, available_names: set[str]):
    """Discover the published tiles intersecting every selected road bbox."""
    candidates = {}
    margin = config.DEM_MARGIN_DEG
    for row in road_bounds.itertuples(index=False):
        records = get_required_tiles(
            row.south - margin,
            row.north + margin,
            row.west - margin,
            row.east + margin,
        )
        for record in records:
            candidates[record["tile_id"]] = record

    published = []
    missing = []
    for tile_id in sorted(candidates):
        record = candidates[tile_id]
        if tile_id in available_names:
            published.append(record)
        else:
            missing.append(record)
    return published, missing


def remote_size_bytes(
    tile: dict, session: requests.Session | None = None
) -> int | None:
    """Read object size with a metadata-only anonymous HTTPS HEAD request."""
    session = session or requests.Session()
    try:
        response = session.head(
            tile["url"],
            allow_redirects=True,
            timeout=(config.HTTP_CONNECT_TIMEOUT_S, 30),
        )
        if response.status_code == 404:
            return None
        response.raise_for_status()
        value = response.headers.get("Content-Length")
        return int(value) if value is not None else None
    except (requests.RequestException, ValueError):
        return None


def add_remote_sizes(tiles: list[dict]) -> list[dict]:
    """Attach optional remote object sizes without downloading raster bodies."""
    with requests.Session() as session:
        for tile in tiles:
            tile["size_bytes"] = remote_size_bytes(tile, session=session)
    return tiles


def cached_valid_count(tiles: list[dict], validator) -> int:
    return sum(validator(Path(config.CACHE_DIR) / tile["file"]) for tile in tiles)
