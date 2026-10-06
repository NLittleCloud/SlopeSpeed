"""Read-only adapter verification on frozen internal data."""

from __future__ import annotations

import gc
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from ML.Model2.model_v1.data.dataset import SlopeForecastDataset, _POINT_CACHE as V1_CACHE
from ML.Model2.model_v3.data.dataset import SlopeMultitaskForecastDataset, _POINT_CACHE as V3_CACHE

from . import paths
from .predictors import COP30Predictor, Model2V1Predictor, Model2V33Predictor, Model2_2V1Predictor
from .window_data import load_internal_window, load_old_model2_window, reconstruct_geometry


INTERNAL_IDS = [
    "model2_2_v1_test_00001895",
    "model2_2_v1_test_00001380",
    "model2_2_v1_test_00001851",
]
EXACT_TOLERANCE = 2e-6
FROZEN_CUDA_BATCH_TOLERANCE_PP = 5e-3


def difference(first, second):
    delta = np.abs(np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64))
    return {"max_abs_diff": float(delta.max()), "mean_abs_diff": float(delta.mean())}


def verify_geometry(windows):
    roads = sorted({window.global_road_id for window in windows})
    columns = ["global_road_id", "point_id", "lat", "lon"]
    enriched = pd.read_parquet(paths.ENRICHED_POINTS, columns=columns, filters=[("global_road_id", "in", roads)])
    stored = pd.read_parquet(
        paths.OLD_POINTS,
        columns=columns + ["heading_sin", "heading_cos", "curvature"],
        filters=[("global_road_id", "in", roads)],
    )
    reconstructed = []
    for road_id, road in enriched.groupby("global_road_id", sort=False):
        rebuilt = reconstruct_geometry(road)
        reconstructed.append(rebuilt[["global_road_id", "point_id", "heading_sin", "heading_cos", "curvature"]])
    rebuilt = pd.concat(reconstructed, ignore_index=True)
    merged = stored.merge(rebuilt, on=["global_road_id", "point_id"], suffixes=("_stored", "_rebuilt"), validate="one_to_one")
    result = {"supported": True, "compared_points": int(len(merged))}
    for feature in ("heading_sin", "heading_cos", "curvature"):
        first = merged[f"{feature}_stored"].to_numpy(float)
        second = merged[f"{feature}_rebuilt"].to_numpy(float)
        valid = np.isfinite(first) & np.isfinite(second)
        stats = difference(first[valid], second[valid])
        result[f"{feature}_compared"] = int(valid.sum())
        result[f"{feature}_max_abs_diff"] = stats["max_abs_diff"]
        result[f"{feature}_mean_abs_diff"] = stats["mean_abs_diff"]
        if stats["max_abs_diff"] > 1e-12:
            result["supported"] = False
    return result


def verify_model2_2(predictor, windows):
    frozen = pd.read_parquet(paths.FROZEN_PREDICTIONS)
    checks = []
    for window in windows:
        expected = frozen.loc[frozen.window_id.eq(window.window_id)].sort_values("future_index")
        actual = predictor.predict(window)
        checks.append({"window_id": window.window_id, **difference(actual.prediction, expected.model2_2_slope_30m)})
    maximum = max(item["max_abs_diff"] for item in checks)
    return {
        "passed": maximum <= FROZEN_CUDA_BATCH_TOLERANCE_PP,
        "max_abs_diff": maximum,
        "tolerance_pp": FROZEN_CUDA_BATCH_TOLERANCE_PP,
        "interpretation": "Frozen table was generated on CUDA with batch=128; the predictor API runs one window at a time. The bounded sub-0.005 p.p. difference is CUDA convolution batch-shape floating-point variation.",
        "windows": checks,
    }


def verify_cop30(predictor, windows):
    checks = []
    for window in windows:
        actual = predictor.predict(window)
        expected = window.future_points.iloc[:100].dem_slope_30m.to_numpy(float)
        checks.append({"window_id": window.window_id, **difference(actual.prediction, expected)})
    maximum = max(item["max_abs_diff"] for item in checks)
    return {"passed": maximum == 0.0, "max_abs_diff": maximum, "windows": checks}


def verify_v1(predictor, device):
    canonical = SlopeForecastDataset(split="test", normalize=True)
    sample_ids = canonical.windows.sample(n=3, random_state=42).sample_id.astype(str).tolist()
    checks = []
    stats = predictor.statistics["target"]["slope_pct"]
    for sample_id in sample_ids:
        index = int(canonical.windows.index[canonical.windows.sample_id.astype(str).eq(sample_id)][0])
        item = canonical[index]
        with torch.inference_mode():
            output = predictor.model(
                torch.from_numpy(item["past"]).unsqueeze(0).to(device),
                torch.from_numpy(item["future"]).unsqueeze(0).to(device),
            )[0, :, 0]
        expected = (output * stats["std"] + stats["mean"]).cpu().numpy()
        actual = predictor.predict(load_old_model2_window(sample_id)).prediction
        checks.append({"window_id": sample_id, **difference(actual, expected)})
    maximum = max(item["max_abs_diff"] for item in checks)
    V1_CACHE.clear(); del canonical; gc.collect()
    return {"passed": maximum <= EXACT_TOLERANCE, "max_abs_diff": maximum, "windows": checks}, sample_ids


def verify_v33(predictor, device, sample_ids):
    canonical = SlopeMultitaskForecastDataset(split="test", normalize=True, feature_mode="control_tcn")
    checks = []
    for sample_id in sample_ids:
        index = int(canonical.windows.index[canonical.windows.sample_id.astype(str).eq(sample_id)][0])
        item = canonical[index]
        with torch.inference_mode():
            output = predictor.model(
                torch.from_numpy(item["past_sequence"]).unsqueeze(0).to(device),
                torch.from_numpy(item["past_stats"]).unsqueeze(0).to(device),
            )
        mean_stats = predictor.statistics["target"]["mean_segment_slope_pct"]
        severity_stats = predictor.control_statistics["uphill_severity_target"]
        expected_mean = (
            output["mean_slope"][0, :, 0] * mean_stats["std"] + mean_stats["mean"]
        ).cpu().numpy()
        expected_severity = (
            output["uphill_severity"][0, :, 0] * severity_stats["std"]
            + severity_stats["mean"]
        ).cpu().numpy()
        expected_probability = torch.sigmoid(output["uphill_logits"])[
            0, :, 0
        ].cpu().numpy()
        expected_logits = output["uphill_logits"][0, :, 0].cpu().numpy()
        actual = predictor.predict(load_old_model2_window(sample_id))
        current = {
            "window_id": sample_id,
            "mean_slope": difference(actual.prediction, expected_mean),
            "severity": difference(actual.auxiliary_outputs["uphill_severity"], expected_severity),
            "hill_probability": difference(
                actual.auxiliary_outputs["uphill_probability"], expected_probability
            ),
            "hill_logits": difference(
                actual.auxiliary_outputs["uphill_logits"], expected_logits
            ),
        }
        # Canonical comparison exposes probability, while adapter additionally preserves logits.
        checks.append(current)
    maxima = {
        "mean_slope_max_abs_diff": max(x["mean_slope"]["max_abs_diff"] for x in checks),
        "severity_max_abs_diff": max(x["severity"]["max_abs_diff"] for x in checks),
        "hill_probability_max_abs_diff": max(x["hill_probability"]["max_abs_diff"] for x in checks),
        "hill_logits_max_abs_diff": max(x["hill_logits"]["max_abs_diff"] for x in checks),
    }
    V3_CACHE.clear(); del canonical; gc.collect()
    return {"passed": max(maxima.values()) <= EXACT_TOLERANCE, **maxima, "windows": checks}


def target_semantics():
    frame = pd.read_parquet(paths.ENRICHED_POINTS, columns=["slope_pct", "txdot_slope_30m"])
    raw = frame.slope_pct.to_numpy(float); smooth = frame.txdot_slope_30m.to_numpy(float)
    valid = np.isfinite(raw) & np.isfinite(smooth)
    delta = np.abs(raw[valid] - smooth[valid])
    return {
        "model2_v1_target": "raw previous-to-current slope_pct",
        "model2_2_target": "centered physical-scale txdot_slope_30m",
        "can_use_one_pointwise_ground_truth": False,
        "compared_points": int(valid.sum()),
        "mean_abs_target_difference_pp": float(delta.mean()),
        "median_abs_target_difference_pp": float(np.median(delta)),
        "p95_abs_target_difference_pp": float(np.percentile(delta, 95)),
        "correlation": float(np.corrcoef(raw[valid], smooth[valid])[0, 1]),
        "common_policy": "Keep native point targets separate. Do not rank v1 raw-slope predictions against Model2_2 30m ground truth. The all-method segment view must carry target_semantics and is diagnostic unless a future common physical target is explicitly derived.",
    }


def main():
    paths.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    windows = [load_internal_window(window_id) for window_id in INTERNAL_IDS]

    cop30 = COP30Predictor(device)
    v1 = Model2V1Predictor(device)
    v33 = Model2V33Predictor(device)
    residual = Model2_2V1Predictor(device)

    common_shapes = {}
    for window in windows:
        common_shapes[window.window_id] = {
            "cop30": list(cop30.predict(window).prediction.shape),
            "model2_v1": list(v1.predict(window).prediction.shape),
            "model2_v3_3": list(v33.predict(window).prediction.shape),
            "model2_2_v1": list(residual.predict(window).prediction.shape),
        }

    geometry = verify_geometry(windows)
    cop_verification = verify_cop30(cop30, windows)
    residual_verification = verify_model2_2(residual, windows)
    v1_verification, old_sample_ids = verify_v1(v1, device)
    v33_verification = verify_v33(v33, device, old_sample_ids)
    semantics = target_semantics()

    all_passed = all((
        geometry["supported"], cop_verification["passed"], residual_verification["passed"],
        v1_verification["passed"], v33_verification["passed"],
    ))
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "predictors": {
            "cop30": {"checkpoint": None, "epoch": None, "parameter_count": 0, "representation": "dem_point", "native_output_shape": [100], "native_horizon": "~1000m"},
            "model2_v1": {"checkpoint": str(paths.MODEL2_V1_CHECKPOINT), "epoch": int(v1.checkpoint["epoch"]), "parameter_count": v1.parameter_count, "representation": "point", "native_output_shape": [70], "native_horizon": "~700m"},
            "model2_v3_3": {"checkpoint": str(paths.MODEL2_V33_CHECKPOINT), "epoch": int(v33.checkpoint["epoch"]), "parameter_count": v33.parameter_count, "representation": "segment", "native_output_shape": [7], "native_horizon": "~700m"},
            "model2_2_v1": {"checkpoint": str(paths.MODEL2_2_V1_CHECKPOINT), "epoch": int(residual.checkpoint["epoch"]), "parameter_count": residual.parameter_count, "representation": "point", "native_output_shape": [100], "native_horizon": "~1000m"},
        },
        "tested_window_ids": {"common_internal": INTERNAL_IDS, "old_canonical": old_sample_ids},
        "adapter_verification": {"model2_v1": v1_verification, "model2_v3_3": v33_verification, "model2_2": residual_verification, "cop30": cop_verification},
        "geometry_verification": geometry,
        "common_origin": {"supported": bool(geometry["supported"]), "reason": "One 50-past + 100-future window supplies all methods; v1/v3.3 consume only the first 70 future points. Geometry is deterministically reconstructed with exact canonical formula."},
        "target_semantics": semantics,
        "common_evaluation_policy": {
            "pointwise_0_700m": "COP30 and Model2_2 use 30m slope target; Model2 v1 uses raw slope_pct and must be reported as a separate native-target block. Model2 v3.3 is excluded from pointwise metrics.",
            "segmentwise_0_700m": "Use canonical 7x10 mean aggregation. v1/v3.3 share raw-slope segment target. COP30/Model2_2 share 30m-slope segment target. Do not publish a single cross-target ranking without an explicitly derived common physical target.",
            "model2_2_full_0_1000m": "COP30 vs Model2_2 against txdot_slope_30m for all 100 points.",
        },
        "common_window_output_shapes": common_shapes,
        "elp_readiness": {
            "COP30": "Predictor ready; needs ELP COP30 enrichment.",
            "Model2 v1": "Predictor ready; needs ELP common windows with canonical reconstructed geometry.",
            "Model2 v3.3": "Predictor ready; needs ELP 50-point past profile and 70-point future segmentation metadata.",
            "Model2_2 v1": "Predictor ready; needs ELP COP30 enrichment and valid 50+100 windows; frozen train normalization must be reused.",
        },
        "warnings": [
            "Model2 v1 raw slope_pct and Model2_2 centered 30m slope are not the same point target.",
            "Single-window Model2_2 inference and the frozen CUDA batch=128 table differ by at most a few thousandths of a slope percentage point because convolution floating-point results depend on CUDA batch shape; the recorded tolerance is 0.005 p.p.",
            "No external evaluation was performed.",
        ],
        "passed": all_passed,
    }
    output = paths.RESULTS_DIR / "interface_smoke_test.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")
    if not all_passed:
        raise RuntimeError(f"Unified predictor smoke test failed; inspect {output}")

    print("=" * 50); print("MODEL2 UNIFIED PREDICTOR INTERFACE READY"); print("=" * 50)
    print(f"DEVICE: {device}")
    for name, check in (("COP30", cop_verification), ("MODEL2 V1", v1_verification), ("MODEL2 V3.3", v33_verification), ("MODEL2_2 V1", residual_verification)):
        print(f"\n{name}: PASS"); print(json.dumps(check, indent=2, ensure_ascii=False))
    print("\nGEOMETRY: PASS"); print(json.dumps(geometry, indent=2, ensure_ascii=False))
    print("\nTARGET SEMANTICS:"); print(json.dumps(semantics, indent=2, ensure_ascii=False))
    print("\nCOMMON ORIGIN: SUPPORTED")
    print("50 past + 100 future; old models consume first 70 future points.")
    print("\nCreated:", output)
    print("No training performed. No external evaluation performed. No 24_ELP data modified. No cleanup performed.")


if __name__ == "__main__":
    main()
