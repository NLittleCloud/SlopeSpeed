"""Normalization for the additional v3.3 uphill-severity target."""

import json
from pathlib import Path

CONTROL_NORMALIZATION_PATH = (
    Path(__file__).resolve().parent / "control_target_normalization.json"
)
CONTROL_TARGET_NAME = "max_30m_uphill_slope"


def load_control_statistics(path=CONTROL_NORMALIZATION_PATH):
    if not path.is_file():
        raise FileNotFoundError(
            "Сначала запустите compute_control_target_statistics.py: " f"{path}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_control_target(values, statistics=None):
    statistics = statistics or load_control_statistics()
    target = statistics["uphill_severity_target"]
    return (values - target["mean"]) / target["std"]


def denormalize_control_target(values, statistics=None):
    statistics = statistics or load_control_statistics()
    target = statistics["uphill_severity_target"]
    return values * target["std"] + target["mean"]
