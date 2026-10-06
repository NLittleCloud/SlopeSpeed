"""Central paths for the standalone SlopeSpeedCntrl ML project."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_ROOT = PROJECT_ROOT / "ML"
DATA_ROOT = PROJECT_ROOT / "Data"
RUNTIME_DATA = DATA_ROOT / "runtime"
TRAINING_DATA = DATA_ROOT / "training"
EVALUATION_DATA = DATA_ROOT / "evaluation"
DEM_CACHE = RUNTIME_DATA / "dem" / "cop30"

