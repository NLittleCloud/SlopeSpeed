"""Standalone import, runtime, visualization, and training smoke checks."""

import gc
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ML.project_paths import EVALUATION_DATA, PROJECT_ROOT


def test_static_runtime_assets():
    required = [
        PROJECT_ROOT / "ML/Model1/model_v3/checkpoints/best_model_v3.pt",
        PROJECT_ROOT / "ML/Model2/model_v1/checkpoints/best_model2.pt",
        PROJECT_ROOT / "ML/Model2/model_v1/data/normalization.json",
        PROJECT_ROOT / "ML/Model2/model_v3/checkpoints/v3_3_control_tcn/best_model2_v3_3.pt",
        PROJECT_ROOT / "ML/Model2/model_v3/data/normalization_v3.json",
        PROJECT_ROOT / "ML/Model2/model_v3/data/control_target_normalization.json",
        PROJECT_ROOT / "ML/Model2_2/model_v1/checkpoints/best_model2_2_v1.pt",
        PROJECT_ROOT / "ML/Model2_2/model_v1/data/normalization_v1.json",
        EVALUATION_DATA / "model2_common_elp/common_windows.parquet",
        EVALUATION_DATA / "model2_common_elp/road_points_dem_enriched.parquet",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    assert not missing, missing
    import ML.Model1.model_v3.visualization.main  # noqa: F401
    import ML.Model2_Evaluation.visualize_elp  # noqa: F401
    import ML.DEM_Benchmark.copernicus_tiles  # noqa: F401
    import ML.DEM_Benchmark.dem_sampler  # noqa: F401


def test_model1_training_batch():
    from ML.Model1.model_v3.data import ResidualRouteDataset, collate_residual_batch
    from ML.Model1.model_v3.model import RouteReconstructionWeightedResidualGRU
    from ML.Model1.model_v3.train import weighted_residual_loss

    dataset = ResidualRouteDataset("train")
    batch = collate_residual_batch([dataset[0]])
    checkpoint = torch.load(PROJECT_ROOT / "ML/Model1/model_v3/checkpoints/best_model_v3.pt", map_location="cpu", weights_only=False)
    model = RouteReconstructionWeightedResidualGRU(checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["output_size"])
    raw, final = model(batch["before"], batch["after"], batch["baseline"], batch["gap_size"], return_raw=True)
    loss, _, _ = weighted_residual_loss(raw, final, batch["target"], batch["baseline"], batch["mask"])
    assert torch.isfinite(loss)
    del dataset, batch, model; gc.collect()


def test_model2_v1_training_batch():
    from ML.Model2.model_v1.data.torch_data import TorchSlopeForecastDataset
    from ML.Model2.model_v1.model import SlopeForecastGRU
    from ML.Model2.model_v1.train import forecast_loss

    dataset = TorchSlopeForecastDataset(split="train", normalize=True)
    batch = next(iter(DataLoader(dataset, batch_size=1)))
    model = SlopeForecastGRU()
    prediction = model(batch["past"], batch["future"])
    loss = forecast_loss(prediction, batch["target"])
    assert torch.isfinite(loss)
    del dataset, batch, model; gc.collect()


def test_model2_v33_training_batch():
    from ML.Model2.model_v3.configs import v3_3_control_tcn as config
    from ML.Model2.model_v3.data.torch_data import TorchSlopeMultitaskForecastDataset
    from ML.Model2.model_v3.train import build_model

    dataset = TorchSlopeMultitaskForecastDataset("train", normalize=True, feature_mode=config.FEATURE_MODE)
    batch = next(iter(DataLoader(dataset, batch_size=1)))
    model = build_model(config)
    outputs = model(batch["past_sequence"], batch["past_stats"])
    loss = F.smooth_l1_loss(outputs["mean_slope"], batch["target_mean_slope"])
    loss = loss + F.smooth_l1_loss(outputs["uphill_severity"], batch["target_uphill_severity"])
    assert torch.isfinite(loss)
    del dataset, batch, model; gc.collect()


def test_model2_2_training_batch():
    from ML.Model2_2.model_v1.dataset import Model2V1Dataset
    from ML.Model2_2.model_v1.model import build_model
    from ML.Model2_2.model_v1.train import loss_function

    dataset = Model2V1Dataset(split="train", normalize=True)
    batch = next(iter(DataLoader(dataset, batch_size=1)))
    model = build_model()
    prediction = model(batch["past_sequence"], batch["future_dem_sequence"])
    losses = loss_function(prediction, batch, dataset.statistics)
    total = losses["total"] if isinstance(losses, dict) else losses
    assert torch.isfinite(total)
    del dataset, batch, model; gc.collect()


if __name__ == "__main__":
    checks = [
        test_static_runtime_assets,
        test_model1_training_batch,
        test_model2_v1_training_batch,
        test_model2_v33_training_batch,
        test_model2_2_training_batch,
    ]
    for check in checks:
        check()
        print(f"PASS {check.__name__}")
