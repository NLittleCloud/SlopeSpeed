"""Paths and immutable preparation settings for Model2_2 v1."""

from pathlib import Path

from ML.project_paths import DEM_CACHE, PROJECT_ROOT, TRAINING_DATA
MODEL_ROOT = Path(__file__).resolve().parent
DATA_DIR = MODEL_ROOT / "data"

SOURCE_POINTS = TRAINING_DATA / "shared" / "eligible_road_points.parquet"
ROAD_SPLIT_PATH = TRAINING_DATA / "shared" / "road_split.parquet"

COP30_CACHE_DIR = DEM_CACHE
ENRICHED_POINTS_PATH = TRAINING_DATA / "model2_2" / "road_points_dem_enriched.parquet"
WINDOWS_PATH = TRAINING_DATA / "model2_2" / "model2_2_v1_windows.parquet"
NORMALIZATION_PATH = DATA_DIR / "normalization_v1.json"
SUMMARY_PATH = DATA_DIR / "data_preparation_summary.json"
REPORT_PATH = DATA_DIR / "data_preparation_report.md"
TILE_MANIFEST_PATH = DATA_DIR / "cop30_tiles.json"

DEVELOPMENT_DISTRICTS = ("14_AUS", "19_ATL", "25_CHS", "2_FTW", "4_AMA")
FORBIDDEN_DISTRICT = "24_ELP"

PAST_CONTEXT_POINTS = 50
FUTURE_HORIZON_POINTS = 100
WINDOW_SIZE = PAST_CONTEXT_POINTS + FUTURE_HORIZON_POINTS
TRAIN_STRIDE = 150
VAL_STRIDE = 150
TEST_STRIDE = 150

DEM_SOURCE = "COP30"
DEM_SAMPLE_METHOD = "bilinear"
TARGET_SCALE_M = 30.0
AUX_TARGET_SCALE_M = 100.0
HILL_THRESHOLDS = (2.0, 3.0, 4.0, 5.0)
RANDOM_SEED = 42

PAST_FEATURES = ("z_rel", "dz", "slope_pct")
FUTURE_DEM_FEATURES = (
    "dem_z_rel",
    "dem_dz",
    "dem_slope_30m",
    "dem_slope_100m",
    "relative_position",
)
TARGETS = (
    "target_slope_point",
    "target_slope_30m",
    "target_slope_100m",
    "target_residual_slope_30m",
    "target_residual_slope_100m",
)
FORBIDDEN_MODEL_INPUTS = (
    "bridge",
    "tunnel",
    "layer",
    "fclass",
    "name",
    "ref",
    "maxspeed",
    "osm_id",
)


def ensure_directories() -> None:
    for path in (
        DATA_DIR,
        MODEL_ROOT / "checkpoints",
        MODEL_ROOT / "evaluation",
        MODEL_ROOT / "history",
        MODEL_ROOT / "visualization",
    ):
        path.mkdir(parents=True, exist_ok=True)
