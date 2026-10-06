"""Final read-only evaluation of Model2_2 v1 on the frozen internal test."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ML.Model2_2.model_v1 import path_config as C
from ML.Model2_2.model_v1.baseline import dem_prediction
from ML.Model2_2.model_v1.dataset import Model2V1Dataset, load_normalization
from ML.Model2_2.model_v1.model import build_model, count_parameters
from ML.Model2_2.model_v1.train import residual_to_real


EXPECTED_TEST_WINDOWS = 3_352
EXPECTED_PREDICTION_POINTS = 335_200
EXPECTED_EPOCH = 17
EXPECTED_PARAMETER_COUNT = 688_961
BATCH_SIZE = 128
RANDOM_SEED = 42
EPS = 1e-8

CHECKPOINT_PATH = C.MODEL_ROOT / "checkpoints" / "best_model2_2_v1.pt"
OUTPUT_DIR = C.MODEL_ROOT / "evaluation" / "final_internal"
PLOT_DIR = C.MODEL_ROOT / "visualization" / "final_internal"
HISTORY_PATH = C.MODEL_ROOT / "history" / "history.csv"
CANONICAL_METRICS_PATH = C.MODEL_ROOT / "evaluation" / "test_metrics.json"


def ensure_output_directories() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)


def validate_frozen_split(windows: pd.DataFrame) -> pd.DataFrame:
    required = {
        "window_id",
        "district_id",
        "global_road_id",
        "road_id",
        "split",
        "segment_id",
        "future_start_point_id",
        "future_end_point_id",
        "prediction_origin_distance_m",
    }
    missing = required.difference(windows.columns)
    if missing:
        raise ValueError(f"Windows table is missing columns: {sorted(missing)}")

    test = windows.loc[windows["split"].astype(str).eq("test")].reset_index(drop=True)
    if len(test) != EXPECTED_TEST_WINDOWS:
        raise RuntimeError(
            f"Expected {EXPECTED_TEST_WINDOWS} test windows, found {len(test)}"
        )
    if test["window_id"].nunique() != EXPECTED_TEST_WINDOWS:
        raise RuntimeError("Test window_id values are not unique")
    if test["district_id"].astype(str).eq("24_ELP").any():
        raise RuntimeError("Forbidden district 24_ELP is present in internal test")

    split_roads = {
        split: set(group["global_road_id"].astype(str))
        for split, group in windows.groupby("split", observed=True)
    }
    for first, second in (("train", "test"), ("val", "test")):
        overlap = split_roads.get(first, set()) & split_roads.get(second, set())
        if overlap:
            raise RuntimeError(
                f"Road leakage between {first} and {second}: {len(overlap)} roads"
            )

    districts = test["district_id"].value_counts().sort_index()
    print(f"Test windows: {len(test)}")
    print(f"Unique window_id: {test['window_id'].nunique()}")
    print(f"Unique roads: {test['global_road_id'].nunique()}")
    print("District windows:")
    for district, count in districts.items():
        print(f"  {district}: {count}")
    print("24_ELP absent: OK")
    print("Train/test and val/test road overlap: 0")
    return test


def load_canonical_model(device: torch.device):
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)
    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location=device, weights_only=True
    )
    if int(checkpoint.get("epoch", -1)) != EXPECTED_EPOCH:
        raise RuntimeError(
            f"Expected checkpoint epoch {EXPECTED_EPOCH}, got {checkpoint.get('epoch')}"
        )
    if int(checkpoint.get("parameter_count", -1)) != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError("Unexpected checkpoint parameter_count")
    if int(checkpoint.get("train_subset_size", -1)) != 12_000:
        raise RuntimeError("Unexpected train subset size")
    if int(checkpoint.get("val_subset_size", -1)) != 2_500:
        raise RuntimeError("Unexpected validation subset size")

    model = build_model().to(device)
    actual_parameters = count_parameters(model)
    if actual_parameters != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(
            f"Model has {actual_parameters} parameters, expected {EXPECTED_PARAMETER_COUNT}"
        )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def run_inference(model, device, normalization):
    dataset = Model2V1Dataset(split="test", normalize=True)
    if len(dataset) != EXPECTED_TEST_WINDOWS:
        raise RuntimeError(f"Dataset contains {len(dataset)} test windows")
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    ground_truth, dem_values, model_values, residual_values = [], [], [], []
    with torch.inference_mode():
        for batch in loader:
            past = batch["past_sequence"].to(device, non_blocking=True)
            future_dem = batch["future_dem_sequence"].to(
                device, non_blocking=True
            )
            target = batch["target_slope_30m"].to(device, non_blocking=True)

            # Only the canonical two model inputs are passed here. No future
            # TxDOT z/dz/slope target is supplied to the model.
            predicted_residual_norm = model(past, future_dem)
            if predicted_residual_norm.ndim != 3 or tuple(
                predicted_residual_norm.shape[1:]
            ) != (100, 1):
                raise RuntimeError(
                    f"Unexpected model output shape: {predicted_residual_norm.shape}"
                )
            dem = dem_prediction(future_dem, normalization)
            residual = residual_to_real(predicted_residual_norm, normalization)
            prediction = dem + residual

            for name, value in (
                ("prediction", prediction),
                ("ground truth", target),
                ("DEM", dem),
                ("residual", residual),
            ):
                if not torch.isfinite(value).all():
                    raise RuntimeError(f"Non-finite {name} values detected")

            ground_truth.append(target.cpu().numpy()[:, :, 0])
            dem_values.append(dem.cpu().numpy()[:, :, 0])
            model_values.append(prediction.cpu().numpy()[:, :, 0])
            residual_values.append(residual.cpu().numpy()[:, :, 0])

    arrays = {
        "ground_truth": np.concatenate(ground_truth).astype(np.float64),
        "dem": np.concatenate(dem_values).astype(np.float64),
        "model": np.concatenate(model_values).astype(np.float64),
        "residual": np.concatenate(residual_values).astype(np.float64),
    }
    for name, value in arrays.items():
        if value.shape != (EXPECTED_TEST_WINDOWS, 100):
            raise RuntimeError(f"Unexpected {name} shape: {value.shape}")
        if not np.isfinite(value).all():
            raise RuntimeError(f"Non-finite values in {name}")
    return arrays


def regression_metrics(target, prediction) -> dict[str, float]:
    target = np.asarray(target, dtype=np.float64).ravel()
    prediction = np.asarray(prediction, dtype=np.float64).ravel()
    error = prediction - target
    absolute = np.abs(error)
    if target.size < 2 or np.std(target) == 0 or np.std(prediction) == 0:
        correlation = math.nan
    else:
        correlation = float(np.corrcoef(target, prediction)[0, 1])
    return {
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "median_ae": float(np.median(absolute)),
        "p90_ae": float(np.percentile(absolute, 90)),
        "p95_ae": float(np.percentile(absolute, 95)),
        "p99_ae": float(np.percentile(absolute, 99)),
        "bias": float(error.mean()),
        "correlation": correlation,
        "max_ae": float(absolute.max()),
    }


def comparison_metrics(target, dem, model) -> dict[str, float]:
    dem_error = np.abs(np.asarray(dem) - np.asarray(target))
    model_error = np.abs(np.asarray(model) - np.asarray(target))
    gain = dem_error - model_error
    model_wins = model_error < dem_error - EPS
    dem_wins = dem_error < model_error - EPS
    ties = ~(model_wins | dem_wins)
    dem_mae = float(dem_error.mean())
    model_mae = float(model_error.mean())
    return {
        "improvement_pct": 100.0 * (dem_mae - model_mae) / dem_mae,
        "model_wins_pct": 100.0 * float(model_wins.mean()),
        "dem_wins_pct": 100.0 * float(dem_wins.mean()),
        "tie_pct": 100.0 * float(ties.mean()),
        "mean_absolute_error_improvement": float(gain.mean()),
        "median_absolute_error_improvement": float(np.median(gain)),
        "p95_absolute_error_improvement": float(np.percentile(gain, 95)),
    }


def binary_metrics(target_mask, prediction_mask) -> dict[str, float | int]:
    target_mask = np.asarray(target_mask, dtype=bool).ravel()
    prediction_mask = np.asarray(prediction_mask, dtype=bool).ravel()
    tp = int(np.sum(target_mask & prediction_mask))
    fp = int(np.sum(~target_mask & prediction_mask))
    tn = int(np.sum(~target_mask & ~prediction_mask))
    fn = int(np.sum(target_mask & ~prediction_mask))
    precision = tp / (tp + fp) if tp + fp else math.nan
    recall = tp / (tp + fn) if tp + fn else math.nan
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if np.isfinite(precision)
        and np.isfinite(recall)
        and precision + recall > 0
        else math.nan
    )
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((tp + tn) / len(target_mask)),
    }


def event_masks(values, event: str, threshold: float):
    values = np.asarray(values)
    if event == "absolute":
        return np.abs(values) >= threshold
    if event == "uphill":
        return values >= threshold
    if event == "downhill":
        return values <= -threshold
    raise ValueError(event)


def save_overall_metrics(arrays):
    rows = []
    for method, key in (("COP30 DEM-only", "dem"), ("Model2_2 v1", "model")):
        rows.append({"method": method, **regression_metrics(arrays["ground_truth"], arrays[key])})
    table = pd.DataFrame(rows)
    comparison = comparison_metrics(
        arrays["ground_truth"], arrays["dem"], arrays["model"]
    )
    table.to_csv(OUTPUT_DIR / "overall_metrics.csv", index=False)
    payload = {
        "methods": {row["method"]: {k: v for k, v in row.items() if k != "method"} for row in rows},
        "comparison": comparison,
    }
    (OUTPUT_DIR / "overall_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8",
    )
    return table, comparison


def horizon_row(label, start, end, arrays):
    target = arrays["ground_truth"][:, start:end]
    dem = arrays["dem"][:, start:end]
    model = arrays["model"][:, start:end]
    result = {
        "horizon": label,
        "start_index": start,
        "end_index_exclusive": end,
        "approx_start_m": start * 10,
        "approx_end_m": end * 10,
        "points": int(target.size),
    }
    for prefix, values in (("dem", dem), ("model2_2", model)):
        metrics = regression_metrics(target, values)
        for key in ("mae", "rmse", "median_ae", "p95_ae", "bias", "correlation"):
            result[f"{prefix}_{key}"] = metrics[key]
    result.update(comparison_metrics(target, dem, model))
    return result


def save_horizon_metrics(arrays):
    hundred = [
        horizon_row(f"{i * 100}-{(i + 1) * 100}m", i * 10, (i + 1) * 10, arrays)
        for i in range(10)
    ]
    grouped_ranges = [
        ("0-100m", 0, 10),
        ("100-300m", 10, 30),
        ("300-500m", 30, 50),
        ("500-700m", 50, 70),
        ("700-1000m", 70, 100),
    ]
    grouped = [horizon_row(label, start, end, arrays) for label, start, end in grouped_ranges]
    common = [horizon_row("0-700m", 0, 70, arrays)]
    pd.DataFrame(hundred).to_csv(OUTPUT_DIR / "horizon_100m_metrics.csv", index=False)
    pd.DataFrame(grouped).to_csv(OUTPUT_DIR / "horizon_grouped_metrics.csv", index=False)
    pd.DataFrame(common).to_csv(OUTPUT_DIR / "common_700m_metrics.csv", index=False)
    return pd.DataFrame(hundred), pd.DataFrame(grouped), pd.DataFrame(common)


def save_hill_detection(arrays):
    rows = []
    for event in ("absolute", "uphill", "downhill"):
        for threshold in (2.0, 3.0, 4.0, 5.0):
            target_mask = event_masks(arrays["ground_truth"], event, threshold)
            for method, key in (("COP30 DEM-only", "dem"), ("Model2_2 v1", "model")):
                rows.append(
                    {
                        "event": event,
                        "threshold_pct": threshold,
                        "method": method,
                        **binary_metrics(
                            target_mask, event_masks(arrays[key], event, threshold)
                        ),
                    }
                )
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / "hill_detection.csv", index=False)
    return result


def save_per_window_metrics(test_windows, arrays):
    rows = []
    for index, metadata in test_windows.iterrows():
        target = arrays["ground_truth"][index]
        dem = arrays["dem"][index]
        model = arrays["model"][index]
        dem_metrics = regression_metrics(target, dem)
        model_metrics = regression_metrics(target, model)
        comparison = comparison_metrics(target, dem, model)
        dem_hill = binary_metrics(target >= 3.0, dem >= 3.0)
        model_hill = binary_metrics(target >= 3.0, model >= 3.0)
        rows.append(
            {
                "window_id": metadata.window_id,
                "district_id": metadata.district_id,
                "global_road_id": metadata.global_road_id,
                "road_id": int(metadata.road_id),
                "segment_id": int(metadata.segment_id),
                "prediction_origin_distance_m": float(metadata.prediction_origin_distance_m),
                "dem_mae": dem_metrics["mae"],
                "dem_rmse": dem_metrics["rmse"],
                "dem_p95_ae": dem_metrics["p95_ae"],
                "model2_2_mae": model_metrics["mae"],
                "model2_2_rmse": model_metrics["rmse"],
                "model2_2_p95_ae": model_metrics["p95_ae"],
                "improvement_pct": comparison["improvement_pct"],
                "model_wins_pct": comparison["model_wins_pct"],
                "gt_mean_slope": float(target.mean()),
                "gt_max_slope": float(target.max()),
                "gt_min_slope": float(target.min()),
                "gt_max_abs_slope": float(np.abs(target).max()),
                "dem_hill3_f1": dem_hill["f1"],
                "model_hill3_f1": model_hill["f1"],
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "per_window_metrics.csv", index=False)
    return table


def save_district_metrics(test_windows, arrays):
    rows = []
    districts = test_windows["district_id"].astype(str).to_numpy()
    for district in sorted(np.unique(districts)):
        mask = districts == district
        target = arrays["ground_truth"][mask]
        dem = arrays["dem"][mask]
        model = arrays["model"][mask]
        comparison = comparison_metrics(target, dem, model)
        for method, values in (("COP30 DEM-only", dem), ("Model2_2 v1", model)):
            hill = binary_metrics(target >= 3.0, values >= 3.0)
            metrics = regression_metrics(target, values)
            rows.append(
                {
                    "district_id": district,
                    "method": method,
                    "windows": int(mask.sum()),
                    "prediction_points": int(target.size),
                    **{key: metrics[key] for key in ("mae", "rmse", "median_ae", "p95_ae", "bias", "correlation")},
                    "hill3_precision": hill["precision"],
                    "hill3_recall": hill["recall"],
                    "hill3_f1": hill["f1"],
                    "improvement_pct_model_vs_dem": comparison["improvement_pct"],
                    "model_wins_pct": comparison["model_wins_pct"],
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "district_metrics.csv", index=False)
    return table


def save_per_point_predictions(test_windows, arrays):
    pieces = []
    for _, metadata in test_windows.iterrows():
        point_ids = np.arange(
            int(metadata.future_start_point_id),
            int(metadata.future_end_point_id) + 1,
            dtype=np.int64,
        )
        if len(point_ids) != 100:
            raise RuntimeError(f"Window {metadata.window_id} has {len(point_ids)} future point IDs")
        pieces.append(
            pd.DataFrame(
                {
                    "window_id": metadata.window_id,
                    "district_id": metadata.district_id,
                    "global_road_id": metadata.global_road_id,
                    "road_id": int(metadata.road_id),
                    "segment_id": int(metadata.segment_id),
                    "future_index": np.arange(100, dtype=np.int16),
                    "point_id": point_ids,
                    "prediction_origin_distance_m": float(metadata.prediction_origin_distance_m),
                }
            )
        )
    result = pd.concat(pieces, ignore_index=True)
    if len(result) != EXPECTED_PREDICTION_POINTS:
        raise RuntimeError(f"Expected {EXPECTED_PREDICTION_POINTS} rows, got {len(result)}")

    coordinates = pd.read_parquet(
        C.ENRICHED_POINTS_PATH,
        columns=["global_road_id", "point_id", "distance_m", "lat", "lon"],
    )
    if coordinates.duplicated(["global_road_id", "point_id"]).any():
        raise RuntimeError("Enriched points contain duplicate road/point keys")
    result = result.merge(
        coordinates,
        on=["global_road_id", "point_id"],
        how="left",
        validate="many_to_one",
    )
    if result[["distance_m", "lat", "lon"]].isna().any().any():
        raise RuntimeError("Failed to attach distance/lat/lon to prediction points")
    result["distance_from_origin_m"] = (
        result["distance_m"] - result["prediction_origin_distance_m"]
    )
    result = result.rename(columns={"distance_m": "absolute_distance_m"})

    result["ground_truth_slope_30m"] = arrays["ground_truth"].reshape(-1)
    result["dem_slope_30m"] = arrays["dem"].reshape(-1)
    result["model2_2_slope_30m"] = arrays["model"].reshape(-1)
    result["predicted_residual_slope_30m"] = arrays["residual"].reshape(-1)
    result["dem_absolute_error"] = np.abs(
        result["dem_slope_30m"] - result["ground_truth_slope_30m"]
    )
    result["model2_2_absolute_error"] = np.abs(
        result["model2_2_slope_30m"] - result["ground_truth_slope_30m"]
    )
    columns = [
        "window_id", "district_id", "global_road_id", "road_id", "segment_id",
        "future_index", "point_id", "distance_from_origin_m", "absolute_distance_m",
        "lat", "lon", "ground_truth_slope_30m", "dem_slope_30m",
        "model2_2_slope_30m", "predicted_residual_slope_30m",
        "dem_absolute_error", "model2_2_absolute_error",
    ]
    result = result[columns]
    if len(result) != EXPECTED_PREDICTION_POINTS or not np.isfinite(
        result.select_dtypes(include=[np.number]).to_numpy()
    ).all():
        raise RuntimeError("Invalid canonical per-point prediction table")
    result.to_parquet(OUTPUT_DIR / "per_point_predictions.parquet", index=False)
    return result


def save_error_distribution(arrays):
    edges = np.asarray([0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, np.inf])
    labels = ["0-0.25", "0.25-0.5", "0.5-1", "1-2", "2-3", "3-5", ">5"]
    rows = []
    for method, key in (("COP30 DEM-only", "dem"), ("Model2_2 v1", "model")):
        errors = np.abs(arrays[key] - arrays["ground_truth"]).ravel()
        counts, _ = np.histogram(errors, bins=edges)
        for label, count in zip(labels, counts):
            rows.append(
                {
                    "method": method,
                    "absolute_error_bin_pp": label,
                    "count": int(count),
                    "percent": 100.0 * int(count) / len(errors),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "error_distribution.csv", index=False)
    return table


def select_representative_windows(table):
    selected = []

    def add(category, row):
        selected.append({"category": category, **row.to_dict()})

    add("best_improvement", table.loc[table["improvement_pct"].idxmax()])
    add("worst_model", table.loc[table["model2_2_mae"].idxmax()])
    dem_advantage = table["model2_2_mae"] - table["dem_mae"]
    add("dem_better", table.loc[dem_advantage.idxmax()])
    add("strong_hill", table.loc[table["gt_max_abs_slope"].idxmax()])
    median_mae = table["model2_2_mae"].median()
    add("typical", table.loc[(table["model2_2_mae"] - median_mae).abs().idxmin()])
    high_dem = table.loc[table["dem_mae"] >= table["dem_mae"].quantile(0.75)].copy()
    corrected = high_dem["dem_mae"] - high_dem["model2_2_mae"]
    add("high_dem_error_corrected", high_dem.loc[corrected.idxmax()])
    result = pd.DataFrame(selected)
    result.to_csv(OUTPUT_DIR / "representative_windows.csv", index=False)
    return result


def save_figure(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def create_plots(arrays, overall, horizon, district, hill, error_distribution):
    colors = ["#6c757d", "#1f77b4"]
    plt.figure(figsize=(6, 4))
    plt.bar(overall["method"], overall["mae"], color=colors)
    plt.ylabel("MAE, slope percentage points")
    plt.title("Frozen internal test: overall MAE")
    plt.grid(axis="y", alpha=0.3)
    save_figure(PLOT_DIR / "mae_comparison.png")

    plt.figure(figsize=(8, 4.5))
    bins = np.linspace(0, np.percentile(np.abs(arrays["dem"] - arrays["ground_truth"]), 99.5), 60)
    for label, key, color in (("COP30", "dem", colors[0]), ("Model2_2", "model", colors[1])):
        plt.hist(np.abs(arrays[key] - arrays["ground_truth"]).ravel(), bins=bins, density=True, alpha=0.45, label=label, color=color)
    plt.xlabel("Absolute error, slope percentage points")
    plt.ylabel("Density")
    plt.title("Absolute error distribution")
    plt.legend(); plt.grid(alpha=0.25)
    save_figure(PLOT_DIR / "error_distribution.png")

    plt.figure(figsize=(8, 4.5))
    for label, key, color in (("COP30", "dem", colors[0]), ("Model2_2", "model", colors[1])):
        errors = np.sort(np.abs(arrays[key] - arrays["ground_truth"]).ravel())
        plt.plot(errors, np.arange(1, len(errors) + 1) / len(errors), label=label, color=color)
    plt.xlabel("Absolute error, slope percentage points"); plt.ylabel("CDF")
    plt.title("Absolute error CDF"); plt.legend(); plt.grid(alpha=0.3)
    plt.xlim(0, np.percentile(np.abs(arrays["dem"] - arrays["ground_truth"]), 99.5))
    save_figure(PLOT_DIR / "error_cdf.png")

    x = np.arange(len(horizon)); width = 0.38
    plt.figure(figsize=(11, 4.8))
    plt.bar(x - width / 2, horizon["dem_mae"], width, label="COP30", color=colors[0])
    plt.bar(x + width / 2, horizon["model2_2_mae"], width, label="Model2_2", color=colors[1])
    plt.xticks(x, horizon["horizon"], rotation=35, ha="right")
    plt.ylabel("MAE, slope percentage points"); plt.title("MAE by forecast horizon")
    plt.legend(); plt.grid(axis="y", alpha=0.3)
    save_figure(PLOT_DIR / "horizon_mae_100m.png")

    plt.figure(figsize=(9, 4.5))
    plt.plot(horizon["horizon"], horizon["improvement_pct"], marker="o", color=colors[1])
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xticks(rotation=35, ha="right"); plt.ylabel("MAE improvement vs COP30, %")
    plt.title("Model2_2 improvement by horizon"); plt.grid(alpha=0.3)
    save_figure(PLOT_DIR / "horizon_improvement.png")

    pivot = district.pivot(index="district_id", columns="method", values="mae")
    x = np.arange(len(pivot));
    plt.figure(figsize=(8, 4.8))
    plt.bar(x - width / 2, pivot["COP30 DEM-only"], width, label="COP30", color=colors[0])
    plt.bar(x + width / 2, pivot["Model2_2 v1"], width, label="Model2_2", color=colors[1])
    plt.xticks(x, pivot.index); plt.ylabel("MAE, slope percentage points")
    plt.title("MAE by district"); plt.legend(); plt.grid(axis="y", alpha=0.3)
    save_figure(PLOT_DIR / "district_mae.png")

    improvement = district.loc[district["method"].eq("Model2_2 v1")]
    plt.figure(figsize=(7, 4.5))
    plt.bar(improvement["district_id"], improvement["improvement_pct_model_vs_dem"], color=colors[1])
    plt.ylabel("MAE improvement vs COP30, %"); plt.title("Model2_2 improvement by district")
    plt.grid(axis="y", alpha=0.3)
    save_figure(PLOT_DIR / "district_improvement.png")

    uphill = hill.loc[hill["event"].eq("uphill")]
    plt.figure(figsize=(7, 4.5))
    for offset, method, color in ((-width / 2, "COP30 DEM-only", colors[0]), (width / 2, "Model2_2 v1", colors[1])):
        values = uphill.loc[uphill["method"].eq(method)]
        plt.bar(np.arange(4) + offset, values["f1"], width, label=method, color=color)
    plt.xticks(np.arange(4), ["2%", "3%", "4%", "5%"]); plt.ylim(0, 1)
    plt.ylabel("F1"); plt.title("Uphill detection"); plt.legend(); plt.grid(axis="y", alpha=0.3)
    save_figure(PLOT_DIR / "hill_f1.png")

    history = pd.read_csv(HISTORY_PATH)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(history.epoch, history.train_loss, label="Train loss")
    axes[0].plot(history.epoch, history.loss, label="Validation loss")
    axes[0].axvline(EXPECTED_EPOCH, color="black", linestyle="--", label="Best epoch 17")
    axes[0].set_ylabel("Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(history.epoch, history.mae, label="Validation Model2_2 MAE")
    axes[1].plot(history.epoch, history.dem_mae, label="Validation DEM MAE")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("MAE, p.p."); axes[1].grid(alpha=0.3)
    rate = axes[1].twinx(); rate.plot(history.epoch, history.lr, color="#d62728", alpha=0.55, label="Learning rate")
    rate.set_ylabel("Learning rate")
    lines, labels = axes[1].get_legend_handles_labels(); lines2, labels2 = rate.get_legend_handles_labels()
    axes[1].legend(lines + lines2, labels + labels2, loc="best")
    fig.suptitle("Model2_2 v1 training history")
    save_figure(PLOT_DIR / "training_history.png")

    rng = np.random.default_rng(RANDOM_SEED)
    target = arrays["ground_truth"].ravel(); count = min(50_000, len(target))
    selected = rng.choice(len(target), count, replace=False)
    low = float(min(target[selected].min(), arrays["dem"].ravel()[selected].min(), arrays["model"].ravel()[selected].min()))
    high = float(max(target[selected].max(), arrays["dem"].ravel()[selected].max(), arrays["model"].ravel()[selected].max()))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    axes[0].scatter(target[selected], arrays["dem"].ravel()[selected], s=3, alpha=0.2, color=colors[0]); axes[0].set_title("Ground Truth vs COP30")
    axes[1].scatter(target[selected], arrays["model"].ravel()[selected], s=3, alpha=0.2, color=colors[1]); axes[1].set_title("Ground Truth vs Model2_2")
    for axis in axes:
        axis.plot([low, high], [low, high], "k--", linewidth=1); axis.set_xlabel("Ground Truth slope, %"); axis.grid(alpha=0.25)
    axes[0].set_ylabel("Predicted slope, %")
    save_figure(PLOT_DIR / "scatter_gt_vs_prediction.png")

    distance = np.arange(1, 101) * 10
    plt.figure(figsize=(9, 4.5))
    plt.plot(distance, np.abs(arrays["dem"] - arrays["ground_truth"]).mean(axis=0), label="COP30", color=colors[0])
    plt.plot(distance, np.abs(arrays["model"] - arrays["ground_truth"]).mean(axis=0), label="Model2_2", color=colors[1])
    plt.xlabel("Forecast distance, m"); plt.ylabel("MAE, slope percentage points")
    plt.title("Error vs forecast distance"); plt.legend(); plt.grid(alpha=0.3)
    save_figure(PLOT_DIR / "error_vs_distance.png")


def validate_canonical_metrics(overall, comparison):
    canonical = json.loads(CANONICAL_METRICS_PATH.read_text(encoding="utf-8"))
    model = overall.loc[overall["method"].eq("Model2_2 v1")].iloc[0]
    dem = overall.loc[overall["method"].eq("COP30 DEM-only")].iloc[0]
    checks = {
        "mae": (model.mae, canonical["mae"]),
        "rmse": (model.rmse, canonical["rmse"]),
        "dem_mae": (dem.mae, canonical["dem_mae"]),
        "improvement_pct": (comparison["improvement_pct"], canonical["improvement_pct"]),
    }
    for name, (actual, expected) in checks.items():
        if not np.isclose(actual, expected, rtol=1e-5, atol=1e-6):
            raise RuntimeError(f"Canonical metric mismatch for {name}: {actual} vs {expected}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def markdown_table(frame: pd.DataFrame, columns) -> str:
    selected = frame.loc[:, columns].copy()
    for column in selected.select_dtypes(include=[np.number]).columns:
        selected[column] = selected[column].map(lambda value: f"{value:.6f}" if pd.notna(value) else "NaN")
    header = "| " + " | ".join(selected.columns) + " |"
    separator = "|" + "|".join(["---"] * len(selected.columns)) + "|"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in selected.to_numpy()]
    return "\n".join([header, separator, *rows])


def write_report(checkpoint, overall, comparison, horizon, grouped, common, district, hill, error_distribution, representatives):
    report = [
        "# Model2_2 v1 — Final Internal Evaluation",
        "",
        "## Dataset",
        "",
        f"- Checkpoint: `{CHECKPOINT_PATH}`",
        f"- Epoch: {checkpoint['epoch']}",
        f"- Parameter count: {checkpoint['parameter_count']:,}",
        f"- Train subset: {checkpoint['train_subset_size']:,}; validation subset: {checkpoint['val_subset_size']:,}; frozen test: {EXPECTED_TEST_WINDOWS:,} windows.",
        "- Districts: 14_AUS, 19_ATL, 25_CHS, 2_FTW, 4_AMA.",
        f"- Evaluated future points: {EXPECTED_PREDICTION_POINTS:,}.",
        "- Horizon: 100 points, approximately 0–1000 m.",
        "",
        "## Model",
        "",
        "Past input is 50×3 (`z_rel`, `dz`, `slope_pct`). Future DEM input is 100×5 (`dem_z_rel`, `dem_dz`, `dem_slope_30m`, `dem_slope_100m`, `relative_position`). Output is a 100×1 normalized residual. Physical prediction is COP30 DEM slope plus the denormalized residual correction.",
        "",
        "## Overall results",
        "",
        markdown_table(overall, ["method", "mae", "rmse", "median_ae", "p90_ae", "p95_ae", "p99_ae", "bias", "correlation", "max_ae"]),
        "",
        "## Improvement over DEM",
        "",
        f"- MAE improvement: {comparison['improvement_pct']:.6f}%",
        f"- Model2_2 wins: {comparison['model_wins_pct']:.6f}%",
        f"- COP30 wins: {comparison['dem_wins_pct']:.6f}%",
        f"- Ties: {comparison['tie_pct']:.6f}%",
        f"- Mean pointwise AE reduction: {comparison['mean_absolute_error_improvement']:.6f} p.p.",
        f"- Median pointwise AE reduction: {comparison['median_absolute_error_improvement']:.6f} p.p.",
        "",
        "## Horizon analysis",
        "",
        markdown_table(horizon, ["horizon", "dem_mae", "model2_2_mae", "improvement_pct"]),
        "",
        "Grouped horizons:",
        "",
        markdown_table(grouped, ["horizon", "dem_mae", "model2_2_mae", "improvement_pct"]),
        "",
        "Common 0–700 m:",
        "",
        markdown_table(common, ["horizon", "dem_mae", "model2_2_mae", "improvement_pct"]),
        "",
        "## District analysis",
        "",
        markdown_table(district, ["district_id", "method", "windows", "mae", "rmse", "p95_ae", "hill3_f1", "improvement_pct_model_vs_dem"]),
        "",
        "## Hill detection",
        "",
        markdown_table(hill.loc[(hill.event == "uphill") & (hill.threshold_pct == 3.0)], ["event", "threshold_pct", "method", "precision", "recall", "f1", "accuracy"]),
        "",
        "## Error distribution",
        "",
        markdown_table(error_distribution, ["method", "absolute_error_bin_pp", "count", "percent"]),
        "",
        "## Representative windows",
        "",
        markdown_table(representatives, ["category", "window_id", "district_id", "global_road_id", "dem_mae", "model2_2_mae", "improvement_pct", "gt_max_abs_slope"]),
        "",
        "## Reproducibility",
        "",
        "- Command: `python -m ML.Model2_2.model_v1.evaluation.final_statistics`",
        f"- Deterministic plot sample seed: {RANDOM_SEED}",
        f"- Checkpoint: `{CHECKPOINT_PATH}`",
        f"- Normalization: `{C.NORMALIZATION_PATH}` (train-only)",
        f"- Points: `{C.ENRICHED_POINTS_PATH}`",
        f"- Windows: `{C.WINDOWS_PATH}`, filtered to `split == test`.",
        "",
        "## Important interpretation",
        "",
        "This is the frozen **internal** test. Test roads do not overlap train/validation roads. The geographic holdout `24_ELP` is not used. External geographic generalization must be evaluated separately. Model2_2 uses COP30 as a prior and predicts a residual correction; this result must not be interpreted as a test on 24_ELP or on Russia.",
        "",
    ]
    (OUTPUT_DIR / "final_internal_report.md").write_text("\n".join(report), encoding="utf-8")


def write_manifest(checkpoint, overall, comparison, districts, created_files):
    model = overall.loc[overall["method"].eq("Model2_2 v1")].iloc[0]
    dem = overall.loc[overall["method"].eq("COP30 DEM-only")].iloc[0]
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_size_bytes": CHECKPOINT_PATH.stat().st_size,
        "checkpoint_sha256": sha256(CHECKPOINT_PATH),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "parameter_count": int(checkpoint["parameter_count"]),
        "normalization_path": str(C.NORMALIZATION_PATH),
        "normalization_sha256": sha256(C.NORMALIZATION_PATH),
        "points_path": str(C.ENRICHED_POINTS_PATH),
        "points_size_bytes": C.ENRICHED_POINTS_PATH.stat().st_size,
        "windows_path": str(C.WINDOWS_PATH),
        "windows_sha256": sha256(C.WINDOWS_PATH),
        "test_window_count": EXPECTED_TEST_WINDOWS,
        "prediction_point_count": EXPECTED_PREDICTION_POINTS,
        "districts": sorted(map(str, districts)),
        "random_seed": RANDOM_SEED,
        "created_files": sorted(str(path.relative_to(C.MODEL_ROOT)) for path in created_files),
        "overall_metrics": {
            "dem_mae": float(dem.mae),
            "dem_rmse": float(dem.rmse),
            "model2_2_mae": float(model.mae),
            "model2_2_rmse": float(model.rmse),
            **comparison,
        },
    }
    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8"
    )


def print_summary(checkpoint, overall, comparison, common, representatives, hill):
    dem = overall.loc[overall.method.eq("COP30 DEM-only")].iloc[0]
    model = overall.loc[overall.method.eq("Model2_2 v1")].iloc[0]
    hill3 = hill.loc[(hill.event == "uphill") & (hill.threshold_pct == 3.0)].set_index("method")
    common_row = common.iloc[0]
    reps = representatives.set_index("category")
    print("\nFINAL INTERNAL EVALUATION COMPLETE")
    print(f"\nCheckpoint:\n{CHECKPOINT_PATH}")
    print(f"\nEpoch:\n{checkpoint['epoch']}")
    print(f"\nTest windows:\n{EXPECTED_TEST_WINDOWS}")
    print(f"\nPrediction points:\n{EXPECTED_PREDICTION_POINTS}")
    print("\nOVERALL:")
    print(f"{'':16s}{'DEM':>14s}{'Model2_2':>14s}")
    for label, key in (("MAE", "mae"), ("RMSE", "rmse"), ("Median AE", "median_ae"), ("P95 AE", "p95_ae"), ("Bias", "bias"), ("Correlation", "correlation")):
        print(f"{label:16s}{dem[key]:14.6f}{model[key]:14.6f}")
    print(f"\nImprovement vs DEM:\n{comparison['improvement_pct']:.6f} %")
    print(f"\nModel2_2 wins:\n{comparison['model_wins_pct']:.6f} %")
    print(f"\nDEM wins:\n{comparison['dem_wins_pct']:.6f} %")
    print("\nHill >=3%:")
    print(f"{'':16s}{'DEM':>14s}{'Model2_2':>14s}")
    for label, key in (("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")):
        print(f"{label:16s}{hill3.loc['COP30 DEM-only', key]:14.6f}{hill3.loc['Model2_2 v1', key]:14.6f}")
    print("\nCommon 0-700m:")
    print(f"DEM MAE         {common_row.dem_mae:.6f}")
    print(f"Model2_2 MAE    {common_row.model2_2_mae:.6f}")
    print(f"Improvement     {common_row.improvement_pct:.6f} %")
    print("\nFull 0-1000m:")
    print(f"DEM MAE         {dem.mae:.6f}")
    print(f"Model2_2 MAE    {model.mae:.6f}")
    print(f"Improvement     {comparison['improvement_pct']:.6f} %")
    for category, label in (("best_improvement", "Best improvement window"), ("worst_model", "Worst Model2_2 window"), ("dem_better", "DEM-better window"), ("strong_hill", "Strong-hill window")):
        print(f"\n{label}:\n{reps.loc[category, 'window_id']}")
    print(f"\nCreated results: {OUTPUT_DIR}")
    print(f"Created plots: {PLOT_DIR}")


def main() -> None:
    ensure_output_directories()
    windows = pd.read_parquet(C.WINDOWS_PATH)
    test_windows = validate_frozen_split(windows)
    normalization = load_normalization()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model, checkpoint = load_canonical_model(device)
    arrays = run_inference(model, device, normalization)

    overall, comparison = save_overall_metrics(arrays)
    validate_canonical_metrics(overall, comparison)
    horizon, grouped, common = save_horizon_metrics(arrays)
    hill = save_hill_detection(arrays)
    per_window = save_per_window_metrics(test_windows, arrays)
    district = save_district_metrics(test_windows, arrays)
    save_per_point_predictions(test_windows, arrays)
    error_distribution = save_error_distribution(arrays)
    representatives = select_representative_windows(per_window)
    create_plots(arrays, overall, horizon, district, hill, error_distribution)
    write_report(checkpoint, overall, comparison, horizon, grouped, common, district, hill, error_distribution, representatives)

    created_files = list(OUTPUT_DIR.glob("*")) + list(PLOT_DIR.glob("*.png"))
    write_manifest(
        checkpoint,
        overall,
        comparison,
        test_windows["district_id"].unique(),
        created_files + [OUTPUT_DIR / "manifest.json"],
    )
    print_summary(checkpoint, overall, comparison, common, representatives, hill)


if __name__ == "__main__":
    main()
