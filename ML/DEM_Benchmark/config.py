"""Central settings and paths for the COP30 benchmark."""

from pathlib import Path

from ML.project_paths import DEM_CACHE, PROJECT_ROOT, TRAINING_DATA
MODULE_ROOT = Path(__file__).resolve().parent

DEM_TYPE = "COP30"
DEM_SOURCE = "copernicus_aws_public"
DEM_NAME = "Copernicus DEM GLO-30 Public"
S3_BUCKET = "copernicus-dem-30m"
AWS_REGION = "eu-central-1"
RESOLUTION_M = 30
S3_HTTPS_BASE_URL = f"https://{S3_BUCKET}.s3.{AWS_REGION}.amazonaws.com"
TILE_LIST_URL = f"{S3_HTTPS_BASE_URL}/tileList.txt"

RANDOM_SEED = 42
TARGET_POINT_COUNT = 75_000
TARGET_ROAD_COUNT = 150
MIN_BENCHMARK_ROADS = 100
MAX_BENCHMARK_ROADS = 200
MIN_POINTS_PER_ROAD = 250
DISTRICTS = ["2_FTW", "14_AUS", "4_AMA"]

DEM_MARGIN_DEG = 0.002
DEM_SAMPLE_METHOD = "bilinear"
SLOPE_DISTANCES_M = [30.0, 100.0]
SLOPE_DISTANCE_TOLERANCE_FRACTION = 0.35
FLAT_DEAD_ZONE_PCT = 0.5
HILL_THRESHOLDS_PCT = [2.0, 3.0, 4.0, 5.0]
CONTROL_HILL_THRESHOLD_PCT = 3.0
ROLLING_DISTANCE_M = 30.0
SEGMENT_DISTANCE_M = 100.0
FUTURE_DISTANCE_M = 700.0
CACHE_ENABLED = True
HTTP_CONNECT_TIMEOUT_S = 15
HTTP_READ_TIMEOUT_S = 300
HTTP_RETRIES = 4

TXDOT_SOURCE_CANDIDATES = [TRAINING_DATA / "shared" / "eligible_road_points.parquet"]
ROAD_LEVEL_SOURCE = TRAINING_DATA / "shared" / "road_level_analysis.parquet"
GPKG_ROOT = TRAINING_DATA / "source_gpkg"
GPKG_NAME = "road_centerlines_xyz_3d.gpkg"
GPKG_LAYER = "road_centerlines_xyz"

CACHE_DIR = DEM_CACHE
DATA_DIR = MODULE_ROOT / "data"
RESULTS_DIR = MODULE_ROOT / "results"
BENCHMARK_ROADS_PATH = DATA_DIR / "benchmark_roads.parquet"
BENCHMARK_POINTS_WITH_DEM_PATH = DATA_DIR / "benchmark_points_with_dem.parquet"
TILE_MANIFEST_PATH = DATA_DIR / "dem_tiles.json"
TILE_LIST_CACHE_PATH = CACHE_DIR / "tileList.txt"

SUMMARY_DIR = RESULTS_DIR / "summary"
BY_ROAD_TYPE_DIR = RESULTS_DIR / "by_road_type"
BY_SLOPE_DIR = RESULTS_DIR / "by_slope"
COMPLEX_TERRAIN_DIR = RESULTS_DIR / "complex_terrain"
PLOTS_DIR = RESULTS_DIR / "plots"
REPRESENTATIVE_DIR = RESULTS_DIR / "representative_samples"


def find_txdot_source():
    for path in TXDOT_SOURCE_CANDIDATES:
        if path.is_file():
            return path
    candidates = "\n".join(str(path) for path in TXDOT_SOURCE_CANDIDATES)
    raise FileNotFoundError(f"TxDOT source parquet not found. Tried:\n{candidates}")


def ensure_output_directories():
    for path in (
        CACHE_DIR,
        DATA_DIR,
        SUMMARY_DIR,
        BY_ROAD_TYPE_DIR,
        BY_SLOPE_DIR,
        COMPLEX_TERRAIN_DIR,
        PLOTS_DIR,
        REPRESENTATIVE_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
