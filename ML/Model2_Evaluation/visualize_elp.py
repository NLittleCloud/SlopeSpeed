from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------
# Project imports / paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ML.Model2_Evaluation.window_data import build_common_window
from ML.Model2_Evaluation.predictors.cop30_predictor import COP30Predictor
from ML.Model2_Evaluation.predictors.model2_v1_predictor import Model2V1Predictor
from ML.Model2_Evaluation.predictors.model2_v3_3_predictor import Model2V33Predictor
from ML.Model2_Evaluation.predictors.model2_2_v1_predictor import Model2_2V1Predictor
from ML.Model2_Evaluation.paths import ELP_POINTS as POINTS_PATH, ELP_WINDOWS as WINDOWS_PATH


PAST_POINTS = 50
FUTURE_POINTS = 100
V1_FUTURE = 70
SEGMENT_POINTS = 10


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def choose_device(requested: str) -> str:
    requested = requested.lower()

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA is unavailable; falling back to CPU.")
        return "cpu"

    return requested


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))


def safe_predict(predictor, window, name: str):
    try:
        return predictor.predict(window), None
    except Exception as exc:
        return None, f"{name}: {type(exc).__name__}: {exc}"


def segment_means(values: np.ndarray, segment_points: int = 10) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    n_segments = len(values) // segment_points
    values = values[: n_segments * segment_points]
    return values.reshape(n_segments, segment_points).mean(axis=1)


def find_window_row(windows: pd.DataFrame, window_id: str) -> pd.Series:
    matched = windows.loc[windows["window_id"].astype(str) == str(window_id)]
    if matched.empty:
        examples = windows["window_id"].astype(str).head(8).tolist()
        raise KeyError(
            f"Window '{window_id}' was not found in {WINDOWS_PATH}.\n"
            f"Examples: {examples}"
        )
    if len(matched) > 1:
        raise RuntimeError(f"window_id is not unique: {window_id}")
    return matched.iloc[0]


def load_road_points(points: pd.DataFrame, row: pd.Series) -> pd.DataFrame:
    global_road_id = str(row["global_road_id"])
    road = points.loc[
        points["global_road_id"].astype(str) == global_road_id
    ].copy()

    if road.empty:
        # Fallback for schemas where only district_id + road_id identify a road.
        road = points.loc[
            (points["district_id"].astype(str) == str(row["district_id"]))
            & (points["road_id"].astype(str) == str(row["road_id"]))
        ].copy()

    if road.empty:
        raise RuntimeError(
            f"No points found for global_road_id={global_road_id}, "
            f"road_id={row['road_id']}"
        )

    return road.sort_values(["point_id", "distance_m"]).reset_index(drop=True)


def make_window(row: pd.Series, road: pd.DataFrame):
    """Build the external ELP window using the canonical project interface."""
    return build_common_window(
        road,
        window_id=str(row["window_id"]),
        dataset_name="24_ELP_external",
        district_id=str(row["district_id"]),
        global_road_id=str(row["global_road_id"]),
        road_id=int(row["road_id"]),
        segment_id=int(row["segment_id"]),
        past_start_point_id=int(row["past_start_point_id"]),
        future_end_point_id=int(row["future_end_point_id"]),
        prediction_origin_distance_m=float(row["prediction_origin_distance_m"]),
    )

def future_dataframe(window) -> pd.DataFrame:
    future = window.future_points
    if not isinstance(future, pd.DataFrame):
        future = pd.DataFrame(future)
    return future.reset_index(drop=True)


def past_dataframe(window) -> pd.DataFrame:
    past = window.past_points
    if not isinstance(past, pd.DataFrame):
        past = pd.DataFrame(past)
    return past.reset_index(drop=True)


def relative_distance(future: pd.DataFrame, origin_distance: float) -> np.ndarray:
    d = future["distance_m"].to_numpy(dtype=np.float64) - float(origin_distance)
    # Plot prediction origin as x=0 conceptually; future samples then start near 10 m.
    return d


def result_prediction(result) -> np.ndarray:
    if result is None:
        return np.array([], dtype=np.float64)
    return np.asarray(result.prediction, dtype=np.float64).reshape(-1)


# ---------------------------------------------------------------------
# Main visualization
# ---------------------------------------------------------------------

def visualize(window_id: str, requested_device: str) -> None:
    if not POINTS_PATH.exists():
        raise FileNotFoundError(f"Missing ELP points: {POINTS_PATH}")
    if not WINDOWS_PATH.exists():
        raise FileNotFoundError(f"Missing ELP windows: {WINDOWS_PATH}")

    device = choose_device(requested_device)

    print("=" * 76)
    print("24_ELP WINDOW VISUALIZATION")
    print("=" * 76)
    print(f"Window: {window_id}")
    print(f"Device: {device}")
    print("Loading external data...")

    windows = pd.read_parquet(WINDOWS_PATH)
    row = find_window_row(windows, window_id)

    # Only read the point dataset once. For an interactive one-window utility
    # this keeps the implementation robust and simple.
    points = pd.read_parquet(POINTS_PATH)
    road = load_road_points(points, row)
    window = make_window(row, road)

    past = past_dataframe(window)
    future = future_dataframe(window)

    if len(past) != PAST_POINTS:
        raise RuntimeError(f"Expected {PAST_POINTS} past points, got {len(past)}")
    if len(future) < FUTURE_POINTS:
        raise RuntimeError(
            f"Expected at least {FUTURE_POINTS} future points, got {len(future)}"
        )

    future = future.iloc[:FUTURE_POINTS].copy()
    origin = float(window.prediction_origin_distance_m)
    x100 = relative_distance(future, origin)
    x70 = x100[:V1_FUTURE]

    gt30 = future["txdot_slope_30m"].to_numpy(dtype=np.float64)
    gt_raw = future["slope_pct"].to_numpy(dtype=np.float64)[:V1_FUTURE]

    print("Loading frozen predictors...")
    cop30 = COP30Predictor(device=device)
    model2_v1 = Model2V1Predictor(device=device)
    model2_v33 = Model2V33Predictor(device=device)
    model22 = Model2_2V1Predictor(device=device)

    cop_result, cop_error = safe_predict(cop30, window, "COP30")
    v1_result, v1_error = safe_predict(model2_v1, window, "Model2 v1")
    v33_result, v33_error = safe_predict(model2_v33, window, "Model2 v3.3")
    m22_result, m22_error = safe_predict(model22, window, "Model2_2 v1")

    errors = [e for e in (cop_error, v1_error, v33_error, m22_error) if e]
    for error in errors:
        print(f"WARNING: {error}")

    cop_pred = result_prediction(cop_result)[:FUTURE_POINTS]
    m22_pred = result_prediction(m22_result)[:FUTURE_POINTS]
    v1_pred = result_prediction(v1_result)[:V1_FUTURE]
    v33_pred = result_prediction(v33_result)

    # Native v3.3 output is seven segment means. Ground truth for that panel is
    # exactly seven means of ten raw-slope future points.
    gt_segments = segment_means(gt_raw, SEGMENT_POINTS)
    segment_centers = np.array(
        [
            float(np.mean(x70[i * SEGMENT_POINTS : (i + 1) * SEGMENT_POINTS]))
            for i in range(len(gt_segments))
        ],
        dtype=np.float64,
    )

    cop_mae = mae(gt30[: len(cop_pred)], cop_pred) if len(cop_pred) else float("nan")
    cop_rmse = rmse(gt30[: len(cop_pred)], cop_pred) if len(cop_pred) else float("nan")
    m22_mae = mae(gt30[: len(m22_pred)], m22_pred) if len(m22_pred) else float("nan")
    m22_rmse = rmse(gt30[: len(m22_pred)], m22_pred) if len(m22_pred) else float("nan")
    v1_mae = mae(gt_raw[: len(v1_pred)], v1_pred) if len(v1_pred) else float("nan")
    v33_mae = (
        mae(gt_segments[: len(v33_pred)], v33_pred)
        if len(v33_pred)
        else float("nan")
    )

    district = str(row.get("district_id", "24_ELP"))
    road_id = str(row.get("road_id", ""))
    global_road_id = str(row.get("global_road_id", ""))

    print()
    print(f"District: {district}")
    print(f"Road: {road_id} | global_road_id: {global_road_id}")
    print(f"Prediction origin: {origin:.1f} m")
    print(f"COP30       MAE={cop_mae:.4f} pp | RMSE={cop_rmse:.4f} pp")
    print(f"Model2_2 v1 MAE={m22_mae:.4f} pp | RMSE={m22_rmse:.4f} pp")
    if np.isfinite(v1_mae):
        print(f"Model2 v1   MAE={v1_mae:.4f} pp (native raw slope)")
    else:
        print("Model2 v1   unavailable for this window")
    if np.isfinite(v33_mae):
        print(f"Model2 v3.3 MAE={v33_mae:.4f} pp (native 7-segment target)")
    else:
        print("Model2 v3.3 unavailable for this window")

    # -----------------------------------------------------------------
    # Interactive plots only. Nothing is written to disk.
    # -----------------------------------------------------------------

    fig1, ax1 = plt.subplots(figsize=(13, 6))
    ax1.plot(x100, gt30, linewidth=2.2, label="Ground Truth — TxDOT slope 30 m")
    if len(cop_pred):
        ax1.plot(
            x100[: len(cop_pred)],
            cop_pred,
            linewidth=1.7,
            label=f"COP30 DEM-only — MAE {cop_mae:.3f} pp",
        )
    if len(m22_pred):
        ax1.plot(
            x100[: len(m22_pred)],
            m22_pred,
            linewidth=1.9,
            label=f"Model2_2 v1 — MAE {m22_mae:.3f} pp",
        )

    ax1.axhline(0.0, linewidth=0.8, alpha=0.5)
    ax1.set_title(
        f"24_ELP | {window_id}\n"
        f"30 m slope forecast — COP30 vs Model2_2 v1"
    )
    ax1.set_xlabel("Distance ahead from prediction origin, m")
    ax1.set_ylabel("Slope, %")
    ax1.grid(True, alpha=0.25)
    ax1.legend()
    fig1.tight_layout()

    fig2, ax2 = plt.subplots(figsize=(13, 6))
    ax2.plot(
        x70,
        gt_raw,
        linewidth=1.8,
        label="Ground Truth — raw slope_pct",
    )

    if len(v1_pred):
        ax2.plot(
            x70[: len(v1_pred)],
            v1_pred,
            linewidth=1.7,
            label=f"Model2 v1 — MAE {v1_mae:.3f} pp",
        )

    # v3.3 is deliberately drawn as segment values, not falsely interpolated
    # into a point-wise prediction.
    if len(v33_pred):
        n = min(len(v33_pred), len(segment_centers))
        ax2.step(
            segment_centers[:n],
            v33_pred[:n],
            where="mid",
            linewidth=2.0,
            marker="o",
            label=f"Model2 v3.3 segment mean — MAE {v33_mae:.3f} pp",
        )
        ax2.scatter(
            segment_centers[:n],
            gt_segments[:n],
            marker="x",
            s=55,
            label="Ground Truth — 10-point segment mean",
        )

    ax2.axhline(0.0, linewidth=0.8, alpha=0.5)
    ax2.set_title(
        f"24_ELP | {window_id}\n"
        "No-DEM models — native raw/segment targets"
    )
    ax2.set_xlabel("Distance ahead from prediction origin, m")
    ax2.set_ylabel("Slope, %")
    ax2.grid(True, alpha=0.25)
    ax2.legend()
    fig2.tight_layout()

    # Window metadata in the GUI title bar where supported.
    try:
        fig1.canvas.manager.set_window_title(f"ELP 30m — {window_id}")
        fig2.canvas.manager.set_window_title(f"ELP no-DEM — {window_id}")
    except Exception:
        pass

    print()
    print("Displaying graphs. Close the Matplotlib windows to finish.")
    print("No PNG/CSV/JSON files are written.")
    plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactively visualize one frozen 24_ELP external window."
    )
    parser.add_argument(
        "--window-id",
        required=True,
        help="window_id from Data/evaluation/model2_common_elp/common_windows.parquet",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device. Default: auto.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    visualize(args.window_id, args.device)


if __name__ == "__main__":
    main()
