"""Centralized paths shared by Model2 versions."""

from ML.project_paths import EVALUATION_DATA, PROJECT_ROOT, TRAINING_DATA

MODEL2_ROOT = PROJECT_ROOT / "ML" / "Model2"

MODEL_V1_ROOT = MODEL2_ROOT / "model_v1"
MODEL_V2_ROOT = MODEL2_ROOT / "model_v2"

DEV_POINTS = TRAINING_DATA / "shared" / "eligible_road_points.parquet"
ELP_POINTS = EVALUATION_DATA / "model1_elp" / "test_road_points.parquet"
DEV_WINDOWS = TRAINING_DATA / "model2" / "model2_windows.parquet"
ELP_WINDOWS = EVALUATION_DATA / "model2_elp" / "model2_external_elp_windows.parquet"
V1_NORMALIZATION = MODEL_V1_ROOT / "data" / "normalization.json"
