from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from ML.Model1.baseline.linear_baseline import haversine_distance_m
from ML.Model1.data.dataset import RouteWindowLoader
from ML.Model1.data.normalization import denormalize_target, normalize_target
from ML.Model1.evaluation.inference import (
    error_vectors,
    local_prediction_to_global,
    prepare_sample_arrays,
)
from ML.Model1.model_v2.model import RouteReconstructionResidualGRU
from ML.Model1.model_v3.model import RouteReconstructionWeightedResidualGRU
from ML.project_paths import EVALUATION_DATA

ELP = EVALUATION_DATA / "model1_elp"
DATA = Path(__file__).resolve().parent / "data"


def load(cls, path, device):
    c = torch.load(path, map_location=device, weights_only=False)
    m = cls(c["input_size"], c["hidden_size"], c["output_size"]).to(device)
    m.load_state_dict(c["model_state_dict"])
    m.eval()
    return m


def prepare(sample_id: str) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = RouteWindowLoader(
        "elp_test", ELP / "test_road_points.parquet", ELP / "test_windows.parquet"
    )
    sample = loader.get_sample(sample_id)
    p = prepare_sample_arrays(sample)
    base_norm = normalize_target(p.baseline_local)
    before = torch.from_numpy(p.before_normalized[None]).to(device)
    after = torch.from_numpy(p.after_normalized[None]).to(device)
    baseline = torch.from_numpy(base_norm[None]).to(device)
    sizes = torch.tensor([sample.gap_size], device=device)
    v2 = load(
        RouteReconstructionResidualGRU,
        ROOT / "ML/Model1/model_v2/checkpoints/best_model_v2.pt",
        device,
    )
    v3 = load(
        RouteReconstructionWeightedResidualGRU,
        ROOT / "ML/Model1/model_v3/checkpoints/best_model_v3.pt",
        device,
    )
    with torch.no_grad():
        r2 = v2(before, after, baseline, sizes)[0].cpu().numpy()
        r3 = v3(before, after, baseline, sizes)[0].cpu().numpy()
    pred2 = denormalize_target(base_norm + r2)
    pred3_norm = base_norm.copy()
    pred3_norm[:, :2] += r3
    pred3 = denormalize_target(pred3_norm)
    pred3[:, 2] = p.baseline_local[:, 2]
    lat2, lon2, z2 = local_prediction_to_global(pred2, p.origin_point, p.axis_angle)
    lat3, lon3, z3 = local_prediction_to_global(pred3, p.origin_point, p.axis_angle)
    metrics = {}
    for name, prediction in {
        "baseline": p.baseline_local,
        "v2": pred2,
        "v3": pred3,
    }.items():
        xy, z = error_vectors(prediction, p.ground_truth_local)
        metrics[name] = {
            "xy_mae_m": float(xy.mean()),
            "z_mae_m": float(z.mean()),
            "xy_errors_m": xy.tolist(),
        }
    lat = sample.gap.lat.to_numpy(float)
    lon = sample.gap.lon.to_numpy(float)
    distance = np.zeros(sample.gap_size)
    distance[1:] = np.cumsum(haversine_distance_m(lat[:-1], lon[:-1], lat[1:], lon[1:]))
    payload = {
        "sample_id": sample.sample_id,
        "global_road_id": sample.global_road_id,
        "gap_size": sample.gap_size,
        "turn_category": sample.gap_turn_category,
        "before": sample.before[["lon", "lat"]].to_numpy(float).tolist(),
        "after": sample.after[["lon", "lat"]].to_numpy(float).tolist(),
        "ground_truth": sample.gap[["lon", "lat"]].to_numpy(float).tolist(),
        "baseline": p.baseline_global[["lon", "lat"]].to_numpy(float).tolist(),
        "model_v2": np.c_[lon2, lat2].tolist(),
        "model_v3": np.c_[lon3, lat3].tolist(),
        "distance_m": distance.tolist(),
        "ground_truth_z": sample.gap.z.to_numpy(float).tolist(),
        "baseline_z": p.baseline_global.z.to_numpy(float).tolist(),
        "model_v2_z": z2.tolist(),
        "model_v3_z": z3.tolist(),
        "metrics": metrics,
        "best_xy_method": min(metrics, key=lambda x: metrics[x]["xy_mae_m"]),
    }
    DATA.mkdir(parents=True, exist_ok=True)
    output = DATA / f"{sample_id}.json"
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-id", required=True)
    print(prepare(parser.parse_args().sample_id))
