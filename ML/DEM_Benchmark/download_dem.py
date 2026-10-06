"""Download and cache public Copernicus GLO-30 COG tiles anonymously."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import rasterio
import requests

from ML.DEM_Benchmark import config


def valid_geotiff(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    try:
        with rasterio.open(path) as source:
            return (
                source.driver == "GTiff"
                and source.count >= 1
                and source.width > 0
                and source.height > 0
                and source.crs is not None
            )
    except rasterio.errors.RasterioError:
        return False


def raster_summary(path: Path) -> str:
    with rasterio.open(path) as source:
        bounds = tuple(round(value, 6) for value in source.bounds)
        return (
            f"{path.name}: CRS={source.crs}, size={source.width}x{source.height}, "
            f"bounds={bounds}, nodata={source.nodata}, dtype={source.dtypes[0]}"
        )


def load_manifest() -> dict:
    if not config.TILE_MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            "Tile manifest not found. Run prepare_benchmark first: "
            f"{config.TILE_MANIFEST_PATH}"
        )
    return json.loads(config.TILE_MANIFEST_PATH.read_text(encoding="utf-8"))


def download_status(manifest: dict) -> tuple[list[dict], list[dict]]:
    cached = []
    missing = []
    for tile in manifest["tiles"]:
        destination = config.CACHE_DIR / tile["file"]
        if valid_geotiff(destination):
            cached.append(tile)
        else:
            missing.append(tile)
    return cached, missing


def print_download_plan(manifest: dict) -> None:
    cached, missing = download_status(manifest)
    known_bytes = sum(tile.get("size_bytes") or 0 for tile in missing)
    known_sizes = sum(tile.get("size_bytes") is not None for tile in missing)
    print("DEM source:", config.DEM_NAME, "AWS")
    print("Anonymous HTTPS access: YES")
    print("AWS credentials required: NO")
    print("API key required: NO")
    print("Road count:", manifest["planned_roads"])
    print("Point count:", manifest["planned_points"])
    print("Required DEM tiles:", len(manifest["tiles"]))
    print("Already cached:", len(cached))
    print("Tiles to download:", len(missing))
    print("Missing public tiles:", manifest.get("missing_tile_count", 0))
    print("Expected point coverage %:", manifest.get("expected_point_coverage_pct"))
    qualifier = "" if known_sizes == len(missing) else "at least "
    print("Estimated download volume:", f"{qualifier}{known_bytes / 1024**2:.1f} MiB")


def _remove_invalid_cached_file(path: Path) -> None:
    if path.exists() and not valid_geotiff(path):
        path.unlink()


def download_tile(
    tile: dict,
    session: requests.Session | None = None,
    retries: int = config.HTTP_RETRIES,
) -> Path:
    """Download one public COG using an atomic .part -> .tif rename."""
    destination = config.CACHE_DIR / tile["file"]
    if config.CACHE_ENABLED and valid_geotiff(destination):
        print(f"CACHED: {tile['tile_id']} -> {destination.name}")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    _remove_invalid_cached_file(destination)
    partial = destination.with_suffix(destination.suffix + ".part")
    session = session or requests.Session()

    for attempt in range(1, retries + 1):
        if partial.exists():
            partial.unlink()
        try:
            print(f"DOWNLOAD {tile['tile_id']} attempt={attempt}/{retries}")
            with session.get(
                tile["url"],
                timeout=(config.HTTP_CONNECT_TIMEOUT_S, config.HTTP_READ_TIMEOUT_S),
                stream=True,
            ) as response:
                if response.status_code == 404:
                    raise FileNotFoundError(
                        f"Public tile does not exist: {tile['url']}"
                    )
                response.raise_for_status()
                with partial.open("wb") as stream:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            stream.write(chunk)

            if not valid_geotiff(partial):
                raise RuntimeError("Downloaded object is not a valid GeoTIFF")
            partial.replace(destination)
            print("SAVED:", raster_summary(destination))
            return destination
        except FileNotFoundError:
            if partial.exists():
                partial.unlink()
            raise
        except (requests.RequestException, RuntimeError) as error:
            if partial.exists():
                partial.unlink()
            if attempt == retries:
                raise RuntimeError(f"Tile {tile['tile_id']} failed: {error}") from error
            delay = 2 ** (attempt - 1)
            print(f"RETRY after {delay}s: {error}")
            time.sleep(delay)
    raise AssertionError("unreachable")


def download_all() -> tuple[list[Path], list[dict]]:
    manifest = load_manifest()
    print_download_plan(manifest)
    cached, missing = download_status(manifest)
    completed = []
    failed = []
    with requests.Session() as session:
        for tile in missing:
            try:
                completed.append(download_tile(tile, session=session))
            except (RuntimeError, FileNotFoundError) as error:
                failed.append({"tile_id": tile["tile_id"], "error": str(error)})
                print("WARNING:", error)
    print(f"Downloaded={len(completed)} failed={len(failed)} " f"cached={len(cached)}")
    if failed:
        print("Partial cache is retained; affected DEM samples will remain NaN.")
    return completed, failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    manifest = load_manifest()
    if args.plan_only:
        print_download_plan(manifest)
        return
    download_all()


if __name__ == "__main__":
    main()
