"""Будущая полная оценка Model v3. Этот файл не запускается при подготовке v3."""

from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from ML.Model1.data.dataset import RouteWindowLoader
from ML.Model1.data.normalization import normalize_target, denormalize_target
from ML.Model1.evaluation.inference import (
    prepare_sample_arrays,
    error_vectors,
    summarize_errors,
)
from ML.Model1.model_v3.model import RouteReconstructionWeightedResidualGRU
from ML.project_paths import EVALUATION_DATA

ELP = EVALUATION_DATA / "model1_elp"
CKPT = ROOT / "ML/Model1/model_v3/checkpoints/best_model_v3.pt"
OUT = Path(__file__).resolve().parent / "results"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=CKPT)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    dev = torch.device(
        "cuda"
        if a.device == "auto" and torch.cuda.is_available()
        else "cpu" if a.device == "auto" else a.device
    )
    c = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    m = RouteReconstructionWeightedResidualGRU(
        c["input_size"], c["hidden_size"], c["output_size"]
    ).to(dev)
    m.load_state_dict(c["model_state_dict"])
    m.eval()
    loader = RouteWindowLoader(
        "elp_test", ELP / "test_road_points.parquet", ELP / "test_windows.parquet"
    )
    rows = []
    for sid in loader.windows.sample_id.astype(str):
        s = loader.get_sample(sid)
        q = prepare_sample_arrays(s)
        base = normalize_target(q.baseline_local)
        with torch.no_grad():
            res = (
                m(
                    torch.from_numpy(q.before_normalized[None]).to(dev),
                    torch.from_numpy(q.after_normalized[None]).to(dev),
                    torch.from_numpy(base[None]).to(dev),
                    torch.tensor([s.gap_size], device=dev),
                )
                .cpu()
                .numpy()[0]
            )
        pred_norm = base.copy()
        pred_norm[:, :2] += res
        pred = denormalize_target(pred_norm)

        # Model v3 предсказывает только XY residual. Z по определению модели
        # должен точно совпадать с физическим Z линейного baseline. Прямое
        # копирование исключает погрешность float32 после normalize/denormalize.
        pred[:, 2] = q.baseline_local[:, 2]

        xy, z = error_vectors(pred, q.ground_truth_local)
        bxy, bz = error_vectors(q.baseline_local, q.ground_truth_local)
        rows.append(
            {
                "sample_id": sid,
                "global_road_id": s.global_road_id,
                "gap_size": s.gap_size,
                "gap_turn_category": s.gap_turn_category,
                "v3_xy_mae_m": xy.mean(),
                "v3_z_mae_m": z.mean(),
                "baseline_xy_mae_m": bxy.mean(),
                "baseline_z_mae_m": bz.mean(),
            }
        )
    out = pd.DataFrame(rows)
    assert len(out) == 4511
    z_metric_difference = np.abs(
        out["v3_z_mae_m"].to_numpy() - out["baseline_z_mae_m"].to_numpy()
    )
    if not np.allclose(z_metric_difference, 0.0, rtol=0.0, atol=1e-7):
        raise RuntimeError(
            "Z metrics Model v3 должны совпадать с linear baseline. "
            f"Максимальная разница: {z_metric_difference.max():.12g}"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "elp_v3_sample_metrics.csv", index=False)
    print(out.groupby("gap_size")[["v3_xy_mae_m", "baseline_xy_mae_m"]].mean())


if __name__ == "__main__":
    main()
