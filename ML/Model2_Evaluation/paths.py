"""Canonical paths used by the adapters; no artifacts are copied."""

from pathlib import Path

from ML.project_paths import EVALUATION_DATA, PROJECT_ROOT, TRAINING_DATA
MODULE_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = MODULE_ROOT / "results"

OLD_POINTS = TRAINING_DATA / "shared" / "eligible_road_points.parquet"
OLD_WINDOWS = TRAINING_DATA / "model2" / "model2_windows.parquet"
OLD_NORMALIZATION = PROJECT_ROOT / "ML/Model2/model_v1/data/normalization.json"

MODEL2_2_ROOT = PROJECT_ROOT / "ML/Model2_2/model_v1"
ENRICHED_POINTS = TRAINING_DATA / "model2_2" / "road_points_dem_enriched.parquet"
MODEL2_2_WINDOWS = TRAINING_DATA / "model2_2" / "model2_2_v1_windows.parquet"
MODEL2_2_NORMALIZATION = MODEL2_2_ROOT / "data/normalization_v1.json"
FROZEN_PREDICTIONS = EVALUATION_DATA / "model2_2_internal" / "per_point_predictions.parquet"

ELP_ROOT = EVALUATION_DATA / "model2_common_elp"
ELP_POINTS = ELP_ROOT / "road_points_dem_enriched.parquet"
ELP_WINDOWS = ELP_ROOT / "common_windows.parquet"

MODEL2_V1_CHECKPOINT = PROJECT_ROOT / "ML/Model2/model_v1/checkpoints/best_model2.pt"
MODEL2_V33_CHECKPOINT = PROJECT_ROOT / "ML/Model2/model_v3/checkpoints/v3_3_control_tcn/best_model2_v3_3.pt"
MODEL2_2_V1_CHECKPOINT = MODEL2_2_ROOT / "checkpoints/best_model2_2_v1.pt"
