from __future__ import annotations

import csv
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from ML.Model1.model_v3.data import ResidualRouteDataset, collate_residual_batch
from ML.Model1.model_v3.model import RouteReconstructionWeightedResidualGRU

HERE = Path(__file__).resolve().parent
CHECKPOINTS = HERE / "checkpoints"
HISTORY = HERE / "history"
SEED = 42
BATCH_SIZE = 16
HIDDEN_SIZE = 128
LEARNING_RATE = 0.001
EPOCHS = 30
PATIENCE = 6
MIN_DELTA = 0.0001
MAX_GRAD_NORM = 1.0
LAMBDA_RESIDUAL = 0.01
USE_FULL_TRAIN = False
TRAIN_SAMPLES = 5000
VAL_SAMPLES = 1500
NUM_WORKERS = 0
RESUME_FROM = None


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def subset(d, n, s):
    generator = torch.Generator().manual_seed(s)
    indices = torch.randperm(len(d), generator=generator)[: min(n, len(d))]
    return Subset(d, indices.tolist())


def loader(d, shuffle, dev, s):
    return DataLoader(
        d,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=dev.type == "cuda",
        collate_fn=collate_residual_batch,
        generator=torch.Generator().manual_seed(s),
    )


def weighted_residual_loss(
    raw,
    final,
    target,
    baseline,
    mask,
    lamb=LAMBDA_RESIDUAL,
):
    true = target[..., :2] - baseline[..., :2]

    m = mask.unsqueeze(-1).expand_as(final)
    count = m.sum()

    point_loss = F.smooth_l1_loss(
        final,
        true,
        reduction="none",
    )

    main = point_loss.masked_select(m).sum() / count

    # Штрафуем именно желание сети сделать большую correction
    reg = raw.abs().masked_select(m).sum() / count

    loss = main + lamb * reg

    return loss, main, reg


def epoch(model, data, dev, opt=None):
    model.train(opt is not None)
    total = 0.0
    count = 0
    with torch.enable_grad() if opt else torch.no_grad():
        for b in data:
            keys = ["before", "after", "baseline", "mask", "gap_size"]
            x, y, base, mask, g = [b[key].to(dev, non_blocking=True) for key in keys]
            target = b["target"].to(dev, non_blocking=True)
            if opt:
                opt.zero_grad(set_to_none=True)
            raw, final = model(x, y, base, g, return_raw=True)

            loss, _, _ = weighted_residual_loss(raw, final, target, base, mask)

            if opt:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                opt.step()
            total += loss.item()
            count += 1
    return total / count


def payload(m, o, s, e, tr, va, best, pc):
    return {
        "epoch": e,
        "hidden_size": HIDDEN_SIZE,
        "learning_rate": LEARNING_RATE,
        "lambda_residual": LAMBDA_RESIDUAL,
        "train_loss": tr,
        "val_loss": va,
        "best_val_loss": best,
        "patience_counter": pc,
        "model_state_dict": m.state_dict(),
        "optimizer_state_dict": o.state_dict(),
        "scheduler_state_dict": s.state_dict(),
        "input_size": 8,
        "output_size": 2,
        "seed": SEED,
        "model_version": "Model1_v3",
        "residual_mode": "XY_only",
        "z_mode": "linear_baseline",
        "boundary_weight_formula": "4*t*(1-t)",
        "turn_factor_formula": "clamp(delta_heading_deg/45, 0, 1)",
        "turn_weight_formula": "0.20 + 0.80*turn_factor",
        "gap_factor_formula": "clamp(gap_size/150, 0, 1)",
        "gap_weight_formula": "0.40 + 0.60*gap_factor",
        "complexity_formula": "0.70*turn_weight + 0.30*gap_weight",
    }


def save_history(h):
    with (HISTORY / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(
            f, fieldnames=["epoch", "train_loss", "val_loss", "learning_rate"]
        )
        w.writeheader()
        w.writerows(h)
    fig, ax = plt.subplots()
    ax.plot([r["epoch"] for r in h], [r["train_loss"] for r in h], label="Train")
    ax.plot([r["epoch"] for r in h], [r["val_loss"] for r in h], label="Validation")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.savefig(HISTORY / "training_curve.png", dpi=150)
    plt.close(fig)


def main():
    seed()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    HISTORY.mkdir(parents=True, exist_ok=True)
    tr = ResidualRouteDataset("train")
    va = ResidualRouteDataset("val")
    tr = tr if USE_FULL_TRAIN else subset(tr, TRAIN_SAMPLES, 42)
    va = va if USE_FULL_TRAIN else subset(va, VAL_SAMPLES, 43)
    tl = loader(tr, True, dev, 42)
    vl = loader(va, False, dev, 43)
    m = RouteReconstructionWeightedResidualGRU(8, HIDDEN_SIZE, 2).to(dev)
    o = Adam(m.parameters(), lr=LEARNING_RATE)
    sch = ReduceLROnPlateau(o, factor=0.5, patience=2)
    start = 1
    best = float("inf")
    pc = 0
    hist = []
    if RESUME_FROM:
        c = torch.load(RESUME_FROM, map_location=dev, weights_only=False)
        m.load_state_dict(c["model_state_dict"])
        o.load_state_dict(c["optimizer_state_dict"])
        sch.load_state_dict(c["scheduler_state_dict"])
        start = c["epoch"] + 1
        best = c["best_val_loss"]
        pc = c.get("patience_counter", 0)
    print(
        "device",
        dev,
        "train",
        len(tr),
        "val",
        len(va),
        "parameters",
        sum((p.numel() for p in m.parameters())),
    )
    for e in range(start, EPOCHS + 1):
        st = time.perf_counter()
        a = epoch(m, tl, dev, o)
        b = epoch(m, vl, dev)
        sch.step(b)
        improved = b < best - MIN_DELTA
        best = b if improved else best
        pc = 0 if improved else pc + 1
        c = payload(m, o, sch, e, a, b, best, pc)
        torch.save(c, CHECKPOINTS / "last_model_v3.pt")
        torch.save(c, CHECKPOINTS / "best_model_v3.pt") if improved else None
        hist.append(
            {
                "epoch": e,
                "train_loss": a,
                "val_loss": b,
                "learning_rate": o.param_groups[0]["lr"],
            }
        )
        save_history(hist)
        print(e, a, b, o.param_groups[0]["lr"], time.perf_counter() - st, pc)
        if pc >= PATIENCE:
            break


if __name__ == "__main__":
    main()
