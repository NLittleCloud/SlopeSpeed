from __future__ import annotations
import json
import numpy as np
from pathlib import Path

from ML.Model2.path_config import V1_NORMALIZATION

PATH = V1_NORMALIZATION
PAST_FEATURES = ["z_rel", "dz", "slope_pct", "heading_sin", "heading_cos", "curvature"]
FUTURE_FEATURES = ["heading_sin", "heading_cos", "curvature", "relative_position"]
PAST_NORMALIZED = [0, 1, 2, 5]
FUTURE_NORMALIZED = [2]


def load_statistics(path: Path = PATH) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            f"Сначала запустите 02_compute_normalization.py: {path}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_arrays(past, future, target, statistics=None):
    stats = statistics or load_statistics()
    past = past.copy()
    future = future.copy()
    target = target.copy()
    for index in PAST_NORMALIZED:
        name = PAST_FEATURES[index]
        past[:, index] = (past[:, index] - stats["past"][name]["mean"]) / stats["past"][
            name
        ]["std"]
    for index in FUTURE_NORMALIZED:
        name = FUTURE_FEATURES[index]
        future[:, index] = (future[:, index] - stats["future"][name]["mean"]) / stats[
            "future"
        ][name]["std"]
    target = (target - stats["target"]["slope_pct"]["mean"]) / stats["target"][
        "slope_pct"
    ]["std"]
    return past.astype(np.float32), future.astype(np.float32), target.astype(np.float32)
