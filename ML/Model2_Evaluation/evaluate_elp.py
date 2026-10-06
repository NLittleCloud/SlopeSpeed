"""Frozen external evaluation on 24_ELP.

Runs the four already-trained predictors on the common external 50+100 windows.
No training, tuning, normalization fitting, or checkpoint modification is performed.

Target policy:
- Model2 v1 is evaluated against native raw ``slope_pct`` on first 70 future points.
- Model2 v3.3 is evaluated against 7 means of 10 raw ``slope_pct`` points.
- COP30 and Model2_2 v1 are evaluated against native ``txdot_slope_30m``.
- COP30/Model2_2 additionally get a common first-70-point table.
There is intentionally no single cross-target leaderboard.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .contracts import EvaluationWindow
from .metrics import (
    aggregate_points_to_segments,
    error_distribution,
    hill_detection_metrics,
    regression_metrics,
)
from .predictors import (
    COP30Predictor,
    Model2V1Predictor,
    Model2V33Predictor,
    Model2_2V1Predictor,
)
from .window_data import build_common_window
from .paths import ELP_POINTS, ELP_WINDOWS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "elp"

POINT_METRICS = OUTPUT_DIR / "point_metrics.csv"
SEGMENT_METRICS = OUTPUT_DIR / "segment_metrics.csv"
HILL_METRICS = OUTPUT_DIR / "hill_detection.csv"
HORIZON_METRICS = OUTPUT_DIR / "by_horizon.csv"
WINDOW_METRICS = OUTPUT_DIR / "per_window_metrics.csv"
PREDICTIONS = OUTPUT_DIR / "predictions.parquet"
SUMMARY_JSON = OUTPUT_DIR / "external_metrics.json"
REPORT_MD = OUTPUT_DIR / "external_report.md"
FAILURES_CSV = OUTPUT_DIR / "failures.csv"

POINT_COLUMNS = [
    "district_id", "global_road_id", "road_id", "point_id", "distance_m",
    "lat", "lon", "z", "dz", "slope_pct", "z_dem", "dem_dz",
    "dem_slope_30m", "dem_slope_100m", "txdot_slope_30m",
    "txdot_slope_100m",
]


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _metric_row(experiment: str, method: str, target: str, horizon: str,
                target_values, prediction_values, windows: int) -> dict:
    metrics = regression_metrics(target_values, prediction_values)
    return {
        "experiment": experiment,
        "method": method,
        "target": target,
        "horizon": horizon,
        "windows": int(windows),
        "values": int(np.asarray(target_values).size),
        **metrics,
    }


def _load_external_data(limit: int | None = None):
    if not ELP_POINTS.is_file():
        raise FileNotFoundError(f"Missing ELP points: {ELP_POINTS}")
    if not ELP_WINDOWS.is_file():
        raise FileNotFoundError(f"Missing ELP windows: {ELP_WINDOWS}")

    windows = pd.read_parquet(ELP_WINDOWS)
    windows = windows.sort_values("window_id", kind="stable").reset_index(drop=True)
    if limit is not None:
        windows = windows.iloc[:limit].copy()

    needed_roads = set(windows["global_road_id"].astype(str))
    points = pd.read_parquet(ELP_POINTS, columns=POINT_COLUMNS)
    points["global_road_id"] = points["global_road_id"].astype(str)
    points = points.loc[points["global_road_id"].isin(needed_roads)].copy()
    points = points.sort_values(["global_road_id", "point_id"], kind="stable")

    roads = {
        str(road_id): frame.reset_index(drop=True)
        for road_id, frame in points.groupby("global_road_id", sort=False, observed=True)
    }
    return windows, roads


def _make_window(meta, roads: dict[str, pd.DataFrame]) -> EvaluationWindow:
    road_id = str(meta.global_road_id)
    road = roads.get(road_id)
    if road is None:
        raise KeyError(f"Road missing from ELP points: {road_id}")
    return build_common_window(
        road,
        window_id=str(meta.window_id),
        dataset_name="24_ELP_external",
        district_id=str(meta.district_id),
        global_road_id=road_id,
        road_id=int(meta.road_id),
        segment_id=int(meta.segment_id),
        past_start_point_id=int(meta.past_start_point_id),
        future_end_point_id=int(meta.future_end_point_id),
        prediction_origin_distance_m=float(meta.prediction_origin_distance_m),
    )


def _append_point_predictions(rows: list[dict], window: EvaluationWindow,
                              method: str, target_name: str,
                              prediction, target, distances):
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    distances = np.asarray(distances, dtype=np.float64)
    for index, (distance, truth, pred) in enumerate(zip(distances, target, prediction)):
        rows.append({
            "window_id": window.window_id,
            "district_id": window.district_id,
            "global_road_id": window.global_road_id,
            "road_id": window.road_id,
            "method": method,
            "representation": "point",
            "target_name": target_name,
            "index": index,
            "distance_m": float(distance),
            "target": float(truth),
            "prediction": float(pred),
            "error": float(pred - truth),
            "abs_error": float(abs(pred - truth)),
        })


def _append_segment_predictions(rows: list[dict], window: EvaluationWindow,
                                result, target):
    target = np.asarray(target, dtype=np.float64)
    for index, (distance, truth, pred) in enumerate(
        zip(result.distances_m, target, result.prediction)
    ):
        rows.append({
            "window_id": window.window_id,
            "district_id": window.district_id,
            "global_road_id": window.global_road_id,
            "road_id": window.road_id,
            "method": result.method_name,
            "representation": "segment",
            "target_name": "mean_10x_raw_slope_pct",
            "index": index,
            "distance_m": float(distance),
            "target": float(truth),
            "prediction": float(pred),
            "error": float(pred - truth),
            "abs_error": float(abs(pred - truth)),
        })


def _horizon_rows(method: str, target_name: str, targets: np.ndarray,
                  predictions: np.ndarray, group_points: int = 10):
    rows = []
    count = targets.shape[1]
    for start in range(0, count, group_points):
        end = min(start + group_points, count)
        metrics = regression_metrics(targets[:, start:end], predictions[:, start:end])
        rows.append({
            "method": method,
            "target": target_name,
            "point_start": start + 1,
            "point_end": end,
            "approx_horizon_m": end * 10,
            "windows": targets.shape[0],
            **metrics,
        })
    return rows


def evaluate(device: str | None, limit: int | None) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    windows, roads = _load_external_data(limit)
    if windows.empty:
        raise RuntimeError("No ELP windows selected")

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print("24_ELP FROZEN EXTERNAL EVALUATION")
    print("=" * 72)
    print(f"Windows: {len(windows):,}")
    print(f"Roads: {windows['global_road_id'].nunique():,}")
    print(f"Device: {resolved_device}")
    print("Loading frozen predictors...")

    predictors = {
        "cop30": COP30Predictor(device=resolved_device),
        "v1": Model2V1Predictor(device=resolved_device),
        "v33": Model2V33Predictor(device=resolved_device),
        "m22": Model2_2V1Predictor(device=resolved_device),
    }
    print("Predictors loaded. No training will be performed.")

    # Native outputs are collected separately so target semantics cannot be mixed.
    cop30_target, cop30_pred = [], []
    m22_target, m22_pred = [], []
    v1_target, v1_pred = [], []
    v33_target, v33_pred = [], []

    prediction_rows: list[dict] = []
    per_window_rows: list[dict] = []
    failures: list[dict] = []
    success_counts = {"COP30 DEM-only": 0, "Model2 v1": 0, "Model2 v3.3": 0, "Model2_2 v1": 0}

    started = time.time()
    for number, meta in enumerate(windows.itertuples(index=False), start=1):
        if number == 1 or number % 100 == 0 or number == len(windows):
            elapsed = time.time() - started
            rate = number / elapsed if elapsed else 0.0
            eta = (len(windows) - number) / rate if rate else 0.0
            print(f"Window {number:,}/{len(windows):,} | {rate:.2f} win/s | ETA {eta/60:.1f} min")

        try:
            window = _make_window(meta, roads)
        except Exception as error:
            failures.append({"window_id": str(meta.window_id), "method": "window_loader", "error": repr(error)})
            continue

        # COP30: native 30m target, 100 points.
        try:
            result = predictors["cop30"].predict(window)
            target = window.ground_truth_slope_30m[:100]
            cop30_target.append(target); cop30_pred.append(result.prediction)
            success_counts[result.method_name] += 1
            _append_point_predictions(prediction_rows, window, result.method_name,
                                      "txdot_slope_30m", result.prediction, target, result.distances_m)
            metrics = regression_metrics(target, result.prediction)
            per_window_rows.append({"window_id": window.window_id, "method": result.method_name,
                                    "target": "txdot_slope_30m", **metrics})
        except Exception as error:
            failures.append({"window_id": window.window_id, "method": "COP30 DEM-only", "error": repr(error)})

        # Model2_2: same native 30m target, 100 points.
        try:
            result = predictors["m22"].predict(window)
            target = window.ground_truth_slope_30m[:100]
            m22_target.append(target); m22_pred.append(result.prediction)
            success_counts[result.method_name] += 1
            _append_point_predictions(prediction_rows, window, result.method_name,
                                      "txdot_slope_30m", result.prediction, target, result.distances_m)
            metrics = regression_metrics(target, result.prediction)
            per_window_rows.append({"window_id": window.window_id, "method": result.method_name,
                                    "target": "txdot_slope_30m", **metrics})
        except Exception as error:
            failures.append({"window_id": window.window_id, "method": "Model2_2 v1", "error": repr(error)})

        # Model2 v1: native raw slope, 70 points. Some road-start windows may have
        # undefined canonical curvature; those are reported, never imputed silently.
        try:
            result = predictors["v1"].predict(window)
            target = window.ground_truth_raw_slope[:70]
            v1_target.append(target); v1_pred.append(result.prediction)
            success_counts[result.method_name] += 1
            _append_point_predictions(prediction_rows, window, result.method_name,
                                      "raw_slope_pct", result.prediction, target, result.distances_m)
            metrics = regression_metrics(target, result.prediction)
            per_window_rows.append({"window_id": window.window_id, "method": result.method_name,
                                    "target": "raw_slope_pct", **metrics})
        except Exception as error:
            failures.append({"window_id": window.window_id, "method": "Model2 v1", "error": repr(error)})

        # Model2 v3.3: native 7 segment means of raw slope.
        try:
            result = predictors["v33"].predict(window)
            target = aggregate_points_to_segments(window.ground_truth_raw_slope[:70])
            v33_target.append(target); v33_pred.append(result.prediction)
            success_counts[result.method_name] += 1
            _append_segment_predictions(prediction_rows, window, result, target)
            metrics = regression_metrics(target, result.prediction)
            per_window_rows.append({"window_id": window.window_id, "method": result.method_name,
                                    "target": "mean_10x_raw_slope_pct", **metrics})
        except Exception as error:
            failures.append({"window_id": window.window_id, "method": "Model2 v3.3", "error": repr(error)})

    # Save raw evaluation records first; useful even if a later report calculation fails.
    predictions_df = pd.DataFrame(prediction_rows)
    predictions_df.to_parquet(PREDICTIONS, index=False)
    pd.DataFrame(per_window_rows).to_csv(WINDOW_METRICS, index=False)
    pd.DataFrame(failures).to_csv(FAILURES_CSV, index=False)

    point_rows = []
    segment_rows = []
    hill_rows = []
    horizon_rows = []
    summary = {
        "dataset": "24_ELP",
        "requested_windows": int(len(windows)),
        "requested_roads": int(windows["global_road_id"].nunique()),
        "device": resolved_device,
        "training_performed": False,
        "normalization_refitted": False,
        "target_policy": {
            "Model2 v1": "raw slope_pct, first 70 future points",
            "Model2 v3.3": "7 means of 10 raw slope_pct points",
            "COP30 DEM-only": "txdot_slope_30m, 100 future points",
            "Model2_2 v1": "txdot_slope_30m, 100 future points",
            "cross_target_leaderboard": False,
        },
        "success_counts": success_counts,
        "failure_count": len(failures),
    }

    if cop30_target:
        ct = np.stack(cop30_target); cp = np.stack(cop30_pred)
        point_rows.append(_metric_row("30m_native", "COP30 DEM-only", "txdot_slope_30m", "0-1000m", ct, cp, len(ct)))
        point_rows.append(_metric_row("30m_common70", "COP30 DEM-only", "txdot_slope_30m", "0-700m", ct[:, :70], cp[:, :70], len(ct)))
        horizon_rows.extend(_horizon_rows("COP30 DEM-only", "txdot_slope_30m", ct, cp))
        for threshold in (2.0, 3.0, 4.0, 5.0):
            hill_rows.append({"method": "COP30 DEM-only", "target": "txdot_slope_30m", "threshold_pct": threshold,
                              **hill_detection_metrics(ct, cp, threshold=threshold, mode="uphill")})
        summary["cop30_error_distribution"] = error_distribution(ct, cp)

    if m22_target:
        mt = np.stack(m22_target); mp = np.stack(m22_pred)
        point_rows.append(_metric_row("30m_native", "Model2_2 v1", "txdot_slope_30m", "0-1000m", mt, mp, len(mt)))
        point_rows.append(_metric_row("30m_common70", "Model2_2 v1", "txdot_slope_30m", "0-700m", mt[:, :70], mp[:, :70], len(mt)))
        horizon_rows.extend(_horizon_rows("Model2_2 v1", "txdot_slope_30m", mt, mp))
        for threshold in (2.0, 3.0, 4.0, 5.0):
            hill_rows.append({"method": "Model2_2 v1", "target": "txdot_slope_30m", "threshold_pct": threshold,
                              **hill_detection_metrics(mt, mp, threshold=threshold, mode="uphill")})
        summary["model2_2_error_distribution"] = error_distribution(mt, mp)

    if v1_target:
        vt = np.stack(v1_target); vp = np.stack(v1_pred)
        point_rows.append(_metric_row("raw_native", "Model2 v1", "raw_slope_pct", "0-700m", vt, vp, len(vt)))
        horizon_rows.extend(_horizon_rows("Model2 v1", "raw_slope_pct", vt, vp))
        for threshold in (2.0, 3.0, 4.0, 5.0):
            hill_rows.append({"method": "Model2 v1", "target": "raw_slope_pct", "threshold_pct": threshold,
                              **hill_detection_metrics(vt, vp, threshold=threshold, mode="uphill")})

    if v33_target:
        st = np.stack(v33_target); sp = np.stack(v33_pred)
        segment_rows.append(_metric_row("segment_native", "Model2 v3.3", "mean_10x_raw_slope_pct", "7 segments / ~700m", st, sp, len(st)))
        for threshold in (2.0, 3.0, 4.0, 5.0):
            hill_rows.append({"method": "Model2 v3.3", "target": "mean_10x_raw_slope_pct", "threshold_pct": threshold,
                              **hill_detection_metrics(st, sp, threshold=threshold, mode="uphill")})

    # Direct fair COP30 vs Model2_2 comparison requires the same successfully evaluated windows.
    pred_lookup = predictions_df.loc[
        predictions_df["method"].isin(["COP30 DEM-only", "Model2_2 v1"])
        & predictions_df["target_name"].eq("txdot_slope_30m")
    ]
    pivot = pred_lookup.pivot_table(index=["window_id", "index"], columns="method", values=["target", "prediction"], aggfunc="first")
    if not pivot.empty and ("prediction", "COP30 DEM-only") in pivot and ("prediction", "Model2_2 v1") in pivot:
        gt = pivot[("target", "COP30 DEM-only")].to_numpy(float)
        dem = pivot[("prediction", "COP30 DEM-only")].to_numpy(float)
        model = pivot[("prediction", "Model2_2 v1")].to_numpy(float)
        dem_mae = float(np.mean(np.abs(dem - gt)))
        model_mae = float(np.mean(np.abs(model - gt)))
        summary["cop30_vs_model2_2"] = {
            "paired_values": int(len(gt)),
            "cop30_mae": dem_mae,
            "model2_2_mae": model_mae,
            "mae_improvement_pct": 100.0 * (dem_mae - model_mae) / dem_mae if dem_mae else None,
            "model2_2_win_rate_pct": 100.0 * float(np.mean(np.abs(model - gt) < np.abs(dem - gt))),
        }

    point_df = pd.DataFrame(point_rows)
    segment_df = pd.DataFrame(segment_rows)
    hill_df = pd.DataFrame(hill_rows)
    horizon_df = pd.DataFrame(horizon_rows)
    point_df.to_csv(POINT_METRICS, index=False)
    segment_df.to_csv(SEGMENT_METRICS, index=False)
    hill_df.to_csv(HILL_METRICS, index=False)
    horizon_df.to_csv(HORIZON_METRICS, index=False)

    summary["point_metrics"] = point_rows
    summary["segment_metrics"] = segment_rows
    summary["hill_detection"] = hill_rows
    SUMMARY_JSON.write_text(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown report intentionally disabled; CSV/JSON/Parquet outputs are sufficient.

    print("=" * 72)
    print("24_ELP EXTERNAL EVALUATION READY")
    print("=" * 72)
    print("Success counts:", success_counts)
    print("Failures:", len(failures))
    if "cop30_vs_model2_2" in summary:
        paired = summary["cop30_vs_model2_2"]
        print(f"COP30 paired MAE: {paired['cop30_mae']:.6f}")
        print(f"Model2_2 paired MAE: {paired['model2_2_mae']:.6f}")
        print(f"Model2_2 improvement: {paired['mae_improvement_pct']:.2f}%")
        print(f"Model2_2 win rate: {paired['model2_2_win_rate_pct']:.2f}%")
    print("Report:", REPORT_MD)
    print("Predictions:", PREDICTIONS)
    print("No training performed. No ELP normalization fitted.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only the first N windows (adapter smoke test).")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be >= 1")
    evaluate(args.device, args.limit)


if __name__ == "__main__":
    main()
