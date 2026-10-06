"""One-time generator of frozen outputs from the immutable source project.

This is the only migration helper allowed to import code from the parent
PyGeoCoord tree.  Production code and ordinary tests never use that tree.
"""

from pathlib import Path
import sys

import numpy as np
import torch


NEW_ROOT = Path(__file__).resolve().parents[1]
OLD_ROOT = NEW_ROOT.parent
sys.path.insert(0, str(OLD_ROOT))

from ML.Model1.data.dataset import RouteWindowLoader
from ML.Model1.data.normalization import denormalize_target, normalize_target
from ML.Model1.evaluation.inference import prepare_sample_arrays
from ML.Model1.model_v3.geometry_weights import boundary_weights, complexity_components
from ML.Model1.model_v3.model import RouteReconstructionWeightedResidualGRU
from ML.Model2_Evaluation.predictors import (
    COP30Predictor,
    Model2V1Predictor,
    Model2V33Predictor,
    Model2_2V1Predictor,
)
from ML.Model2_Evaluation.window_data import load_internal_window


OUT = NEW_ROOT / "tests" / "reference" / "reference_outputs.npz"
MODEL1_SAMPLE = "elp_test_00000001"
MODEL2_WINDOW = "model2_2_v1_test_00001895"


def model1_reference(device: torch.device) -> dict[str, np.ndarray]:
    root = OLD_ROOT / "Dataset2/1_Model1/FinalTest/24_ELP/Model1Test"
    sample = RouteWindowLoader("elp_test", root / "test_road_points.parquet", root / "test_windows.parquet").get_sample(MODEL1_SAMPLE)
    prepared = prepare_sample_arrays(sample)
    base_norm = normalize_target(prepared.baseline_local)
    checkpoint = torch.load(OLD_ROOT / "ML/Model1/model_v3/checkpoints/best_model_v3.pt", map_location=device, weights_only=False)
    model = RouteReconstructionWeightedResidualGRU(checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["output_size"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    before = torch.from_numpy(prepared.before_normalized[None]).to(device)
    after = torch.from_numpy(prepared.after_normalized[None]).to(device)
    baseline = torch.from_numpy(base_norm[None]).to(device)
    sizes = torch.tensor([sample.gap_size], device=device)
    with torch.inference_mode():
        raw, final = model(before, after, baseline, sizes, return_raw=True)
        boundary = boundary_weights(sizes, sample.gap_size, before.dtype)
        complexity = complexity_components(before, after, sizes)["complexity_weight"]
    prediction_norm = base_norm.copy()
    prediction_norm[:, :2] += final[0].cpu().numpy()
    prediction = denormalize_target(prediction_norm)
    prediction[:, 2] = prepared.baseline_local[:, 2]
    return {
        "model1_baseline": prepared.baseline_local,
        "model1_baseline_z": prepared.baseline_local[:, 2],
        "model1_raw_residual": raw[0].cpu().numpy(),
        "model1_boundary_weight": boundary[0].cpu().numpy(),
        "model1_complexity": complexity.cpu().numpy(),
        "model1_final_residual": final[0].cpu().numpy(),
        "model1_final_xy": prediction[:, :2],
        "model1_final_z": prediction[:, 2],
    }


def model2_reference(device: torch.device) -> dict[str, np.ndarray]:
    window = load_internal_window(MODEL2_WINDOW)
    outputs: dict[str, np.ndarray] = {
        "cop30_features": window.future_points[["z_dem", "dem_dz", "dem_slope_30m", "dem_slope_100m"]].to_numpy(float),
        "cop30_prediction": COP30Predictor(device).predict(window).prediction,
    }
    v1 = Model2V1Predictor(device).predict(window)
    v33 = Model2V33Predictor(device).predict(window)
    residual = Model2_2V1Predictor(device).predict(window)
    outputs["model2_v1_prediction"] = v1.prediction
    outputs["model2_v33_prediction"] = v33.prediction
    for name, value in v33.auxiliary_outputs.items():
        outputs[f"model2_v33_{name}"] = np.asarray(value)
    outputs["model2_2_baseline"] = np.asarray(residual.auxiliary_outputs["dem_slope_30m"])
    outputs["model2_2_residual"] = np.asarray(residual.auxiliary_outputs["predicted_residual_slope_30m"])
    outputs["model2_2_prediction"] = residual.prediction
    return outputs


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cpu")
    data = {"model1_sample_id": np.asarray(MODEL1_SAMPLE), "model2_window_id": np.asarray(MODEL2_WINDOW)}
    data.update(model1_reference(device))
    data.update(model2_reference(device))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **data)
    print(OUT)


if __name__ == "__main__":
    main()
