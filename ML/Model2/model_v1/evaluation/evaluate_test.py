from __future__ import annotations
import json, sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from ML.Model2.model_v1.baselines import mean_last_five_baseline, persistence_baseline
from ML.Model2.model_v1.data.normalization import load_statistics
from ML.Model2.model_v1.data.torch_data import TorchSlopeForecastDataset
from ML.Model2.model_v1.model import SlopeForecastGRU
from ML.Model2.path_config import MODEL_V1_ROOT

CHECKPOINT = MODEL_V1_ROOT / "checkpoints" / "best_model2.pt"
OUT = Path(__file__).resolve().parent / "results"
PLOTS = OUT / "plots"
BATCH_SIZE = 256


def metrics(errors):
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "median": float(np.median(np.abs(errors))),
        "p95": float(np.percentile(np.abs(errors), 95)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = load_statistics()
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model = SlopeForecastGRU(
        checkpoint["past_input_size"],
        checkpoint["future_input_size"],
        checkpoint["past_hidden_size"],
        checkpoint["future_hidden_size"],
        checkpoint["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    dataset = TorchSlopeForecastDataset("test", normalize=True)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    target_mean = stats["target"]["slope_pct"]["mean"]
    target_std = stats["target"]["slope_pct"]["std"]
    past_mean = stats["past"]["slope_pct"]["mean"]
    past_std = stats["past"]["slope_pct"]["std"]
    all_errors = {"model2": [], "last_slope": [], "mean_last5": []}
    records = []
    with torch.no_grad():
        for batch in loader:
            past = batch["past"].to(device)
            future = batch["future"].to(device)
            prediction = model(past, future).cpu().numpy() * target_std + target_mean
            truth = batch["target"].numpy() * target_std + target_mean
            past_slope = batch["past"][:, :, 2:3].numpy() * past_std + past_mean
            last = persistence_baseline(torch.from_numpy(past_slope), 70).numpy()
            mean5 = mean_last_five_baseline(torch.from_numpy(past_slope), 70).numpy()
            batch_errors = {
                "model2": prediction - truth,
                "last_slope": last - truth,
                "mean_last5": mean5 - truth,
            }
            for key, value in batch_errors.items():
                all_errors[key].append(value[:, :, 0])
            for i, sample_id in enumerate(batch["sample_id"]):
                maes = {
                    key: float(np.mean(np.abs(value[i])))
                    for key, value in batch_errors.items()
                }
                records.append(
                    {
                        "sample_id": sample_id,
                        "global_road_id": batch["global_road_id"][i],
                        "district_id": batch["district_id"][i],
                        "model2_mae": maes["model2"],
                        "last_slope_mae": maes["last_slope"],
                        "mean_last5_mae": maes["mean_last5"],
                        "model2_rmse": float(
                            np.sqrt(np.mean(batch_errors["model2"][i] ** 2))
                        ),
                        "model2_improvement_vs_last": maes["last_slope"]
                        - maes["model2"],
                        "model2_improvement_vs_mean5": maes["mean_last5"]
                        - maes["model2"],
                    }
                )
    errors = {key: np.concatenate(value) for key, value in all_errors.items()}
    samples = pd.DataFrame(records)
    samples.to_csv(OUT / "test_sample_metrics.csv", index=False)
    summary = pd.DataFrame(
        [{"method": key, **metrics(value)} for key, value in errors.items()]
    )
    summary.to_csv(OUT / "test_summary.csv", index=False)
    points = []
    for index in range(70):
        row = {"future_point": index + 1, "approx_distance_m": (index + 1) * 10}
        for key, value in errors.items():
            row[f"{key}_mae"] = float(np.mean(np.abs(value[:, index])))
            row[f"{key}_rmse"] = float(np.sqrt(np.mean(value[:, index] ** 2)))
        points.append(row)
    by_point = pd.DataFrame(points)
    by_point.to_csv(OUT / "test_by_point.csv", index=False)
    horizons = []
    for start in range(0, 70, 10):
        row = {
            "range": f"~{start*10}-{(start+10)*10} m",
            "start_point": start + 1,
            "end_point": start + 10,
        }
        for key, value in errors.items():
            segment = value[:, start : start + 10]
            row[f"{key}_mae"] = float(np.mean(np.abs(segment)))
            row[f"{key}_rmse"] = float(np.sqrt(np.mean(segment**2)))
        horizons.append(row)
    by_horizon = pd.DataFrame(horizons)
    by_horizon.to_csv(OUT / "test_by_horizon.csv", index=False)
    best_baseline = samples[["last_slope_mae", "mean_last5_mae"]].min(axis=1)
    representatives = {
        "best_model2_sample": samples.loc[samples.model2_mae.idxmin(), "sample_id"],
        "median_model2_sample": samples.loc[
            (samples.model2_mae - samples.model2_mae.median()).abs().idxmin(),
            "sample_id",
        ],
        "worst_model2_sample": samples.loc[samples.model2_mae.idxmax(), "sample_id"],
        "best_improvement_sample": samples.loc[
            (best_baseline - samples.model2_mae).idxmax(), "sample_id"
        ],
        "baseline_wins_sample": samples.loc[
            (best_baseline - samples.model2_mae).idxmin(), "sample_id"
        ],
    }
    (OUT / "representative_samples.json").write_text(
        json.dumps(representatives, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for metric in ("mae", "rmse"):
        fig, ax = plt.subplots(figsize=(9, 5))
        for key, label in (
            ("model2", "Model2"),
            ("last_slope", "Last slope"),
            ("mean_last5", "Mean last 5"),
        ):
            ax.plot(
                by_point.approx_distance_m, by_point[f"{key}_{metric}"], label=label
            )
        ax.set(
            xlabel="Forecast distance, m",
            ylabel=f"{metric.upper()}, slope percentage points",
        )
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOTS / f"{metric}_by_forecast_distance.png", dpi=160)
        plt.close(fig)
    print("=" * 50, "\nMODEL 2 INTERNAL TEST\n" + "=" * 50)
    print("Samples:", len(samples))
    print(summary.to_string(index=False))
    print("\nBY FORECAST HORIZON\n", by_horizon.to_string(index=False))
    print(
        "Model2 beats Last slope:",
        f"{(samples.model2_mae<samples.last_slope_mae).mean()*100:.2f}%",
    )
    print(
        "Model2 beats Mean5:",
        f"{(samples.model2_mae<samples.mean_last5_mae).mean()*100:.2f}%",
    )
    print("Model2 is best:", f"{(samples.model2_mae<best_baseline).mean()*100:.2f}%")
    print("Representatives:", representatives)


if __name__ == "__main__":
    main()
