from pathlib import Path
import json

import numpy as np
import torch

from ML.Model1.data.dataset import RouteWindowLoader
from ML.Model1.data.normalization import denormalize_target, normalize_target
from ML.Model1.evaluation.inference import prepare_sample_arrays
from ML.Model1.model_v3.geometry_weights import boundary_weights, complexity_components
from ML.Model1.model_v3.model import RouteReconstructionWeightedResidualGRU
from ML.Model2_Evaluation.predictors import COP30Predictor, Model2V1Predictor, Model2V33Predictor, Model2_2V1Predictor
from ML.Model2_Evaluation.window_data import load_internal_window
from ML.project_paths import EVALUATION_DATA, PROJECT_ROOT


REFERENCE = np.load(Path(__file__).parent / "reference" / "reference_outputs.npz")
DIFFERENCES: dict[str, float] = {}


def assert_same(name: str, actual, tolerance: float = 2e-6) -> float:
    expected = REFERENCE[name]
    difference = float(np.max(np.abs(np.asarray(actual) - expected)))
    DIFFERENCES[name] = difference
    assert difference <= tolerance, f"{name}: max diff {difference} > {tolerance}"
    return difference


def test_model1_v3_old_new_equivalence():
    sample_id = str(REFERENCE["model1_sample_id"])
    root = EVALUATION_DATA / "model1_elp"
    sample = RouteWindowLoader("elp_test", root / "test_road_points.parquet", root / "test_windows.parquet").get_sample(sample_id)
    prepared = prepare_sample_arrays(sample)
    base_norm = normalize_target(prepared.baseline_local)
    checkpoint = torch.load(PROJECT_ROOT / "ML/Model1/model_v3/checkpoints/best_model_v3.pt", map_location="cpu", weights_only=False)
    model = RouteReconstructionWeightedResidualGRU(checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["output_size"])
    model.load_state_dict(checkpoint["model_state_dict"]); model.eval()
    before = torch.from_numpy(prepared.before_normalized[None])
    after = torch.from_numpy(prepared.after_normalized[None])
    baseline = torch.from_numpy(base_norm[None])
    sizes = torch.tensor([sample.gap_size])
    with torch.inference_mode():
        raw, final = model(before, after, baseline, sizes, return_raw=True)
        boundary = boundary_weights(sizes, sample.gap_size, before.dtype)
        complexity = complexity_components(before, after, sizes)["complexity_weight"]
    prediction_norm = base_norm.copy(); prediction_norm[:, :2] += final[0].numpy()
    prediction = denormalize_target(prediction_norm); prediction[:, 2] = prepared.baseline_local[:, 2]
    assert_same("model1_baseline", prepared.baseline_local)
    assert_same("model1_baseline_z", prepared.baseline_local[:, 2])
    assert_same("model1_raw_residual", raw[0].numpy())
    assert_same("model1_boundary_weight", boundary[0].numpy())
    assert_same("model1_complexity", complexity.numpy())
    assert_same("model1_final_residual", final[0].numpy())
    assert_same("model1_final_xy", prediction[:, :2])
    assert_same("model1_final_z", prediction[:, 2])


def test_model2_predictors_old_new_equivalence():
    window = load_internal_window(str(REFERENCE["model2_window_id"]))
    features = window.future_points[["z_dem", "dem_dz", "dem_slope_30m", "dem_slope_100m"]].to_numpy(float)
    assert_same("cop30_features", features, 0.0)
    cop30 = COP30Predictor(torch.device("cpu")).predict(window)
    v1 = Model2V1Predictor(torch.device("cpu")).predict(window)
    v33 = Model2V33Predictor(torch.device("cpu")).predict(window)
    residual = Model2_2V1Predictor(torch.device("cpu")).predict(window)
    assert_same("cop30_prediction", cop30.prediction, 0.0)
    assert_same("model2_v1_prediction", v1.prediction)
    assert_same("model2_v33_prediction", v33.prediction)
    for name, value in v33.auxiliary_outputs.items():
        assert_same(f"model2_v33_{name}", value)
    assert_same("model2_2_baseline", residual.auxiliary_outputs["dem_slope_30m"])
    assert_same("model2_2_residual", residual.auxiliary_outputs["predicted_residual_slope_30m"])
    assert_same("model2_2_prediction", residual.prediction)


if __name__ == "__main__":
    test_model1_v3_old_new_equivalence()
    test_model2_predictors_old_new_equivalence()
    report = Path(__file__).parent / "regression_report.json"
    report.write_text(json.dumps(DIFFERENCES, indent=2), encoding="utf-8")
    print("regression tests: PASS")
    print(report)
