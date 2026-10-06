from __future__ import annotations
import csv, random, time
import sys
from pathlib import Path
import matplotlib.pyplot as plt, numpy as np, torch, torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ML.Model2.model_v1.data.torch_data import TorchSlopeForecastDataset
from ML.Model2.model_v1.model import SlopeForecastGRU
from ML.Model2.path_config import MODEL_V1_ROOT

ROOT = PROJECT_ROOT
CHECKPOINTS = MODEL_V1_ROOT / "checkpoints"
HISTORY = MODEL_V1_ROOT / "history"
SEED = 42
PAST_CONTEXT = 50
FUTURE_HORIZON = 70
PAST_INPUT_SIZE = 6
FUTURE_INPUT_SIZE = 4
PAST_HIDDEN_SIZE = 128
FUTURE_HIDDEN_SIZE = 64
MLP_HIDDEN_1 = 128
MLP_HIDDEN_2 = 64
DROPOUT = 0.10
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 30
PATIENCE = 5
MIN_DELTA = 0.0001
MAX_GRAD_NORM = 1.0
LAMBDA_SMOOTH = 0.01
NUM_WORKERS = 0
TRAIN_SAMPLES = 12000
VAL_SAMPLES = 2500
USE_FULL_TRAIN = False
RESUME_FROM = None


def create_fixed_subset(dataset, sample_count, seed):
    """Выбирает воспроизводимый subset без повторяющихся индексов."""
    actual_count = min(sample_count, len(dataset))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:actual_count]
    return Subset(dataset, indices.tolist())


def create_training_loader(split, sample_count, shuffle, seed, device):
    dataset = TorchSlopeForecastDataset(split=split, normalize=True)
    if not USE_FULL_TRAIN:
        dataset = create_fixed_subset(dataset, sample_count, seed)

    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        generator=generator,
    )


def forecast_loss(prediction, target):
    main = F.smooth_l1_loss(prediction, target)
    smooth = torch.mean(torch.abs(prediction[:, 1:] - prediction[:, :-1]))
    return main + LAMBDA_SMOOTH * smooth


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total = count = 0
    with torch.enable_grad() if optimizer else torch.no_grad():
        for batch in loader:
            past = batch["past"].to(device)
            future = batch["future"].to(device)
            target = batch["target"].to(device)
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
            loss = forecast_loss(model(past, future), target)
            if optimizer:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()
            total += loss.item()
            count += 1
    return total / count


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    HISTORY.mkdir(parents=True, exist_ok=True)
    train = create_training_loader(
        split="train",
        sample_count=TRAIN_SAMPLES,
        shuffle=True,
        seed=SEED,
        device=device,
    )
    val = create_training_loader(
        split="val",
        sample_count=VAL_SAMPLES,
        shuffle=False,
        seed=SEED + 1,
        device=device,
    )
    model = SlopeForecastGRU(
        PAST_INPUT_SIZE,
        FUTURE_INPUT_SIZE,
        PAST_HIDDEN_SIZE,
        FUTURE_HIDDEN_SIZE,
        DROPOUT,
    ).to(device)
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    start = 1
    best = float("inf")
    counter = 0
    history = []
    if RESUME_FROM:
        c = torch.load(RESUME_FROM, map_location=device, weights_only=False)
        model.load_state_dict(c["model_state_dict"])
        optimizer.load_state_dict(c["optimizer_state_dict"])
        scheduler.load_state_dict(c["scheduler_state_dict"])
        start = c["epoch"] + 1
        best = c["best_val_loss"]
        counter = c["patience_counter"]
    print(
        "device",
        device,
        "train size",
        len(train.dataset),
        "val size",
        len(val.dataset),
        "parameters",
        sum(p.numel() for p in model.parameters()),
    )
    for epoch in range(start, EPOCHS + 1):
        begin = time.perf_counter()
        tr = run_epoch(model, train, device, optimizer)
        va = run_epoch(model, val, device)
        scheduler.step(va)
        improved = va < best - MIN_DELTA
        best = va if improved else best
        counter = 0 if improved else counter + 1
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_loss": tr,
            "val_loss": va,
            "best_val_loss": best,
            "patience_counter": counter,
            "seed": SEED,
            "past_context": PAST_CONTEXT,
            "future_horizon": FUTURE_HORIZON,
            "past_input_size": PAST_INPUT_SIZE,
            "future_input_size": FUTURE_INPUT_SIZE,
            "past_hidden_size": PAST_HIDDEN_SIZE,
            "future_hidden_size": FUTURE_HIDDEN_SIZE,
            "dropout": DROPOUT,
            "learning_rate": LEARNING_RATE,
            "lambda_smooth": LAMBDA_SMOOTH,
            "model_version": "Model2_v1",
            "target": "future_slope_pct",
            "forecast_distance_description": "~700m",
            "use_full_train": USE_FULL_TRAIN,
            "train_samples": len(train.dataset),
            "val_samples": len(val.dataset),
        }
        torch.save(checkpoint, CHECKPOINTS / "last_model2.pt")
        torch.save(checkpoint, CHECKPOINTS / "best_model2.pt") if improved else None
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr,
                "val_loss": va,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        with (HISTORY / "training_history.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            w = csv.DictWriter(f, fieldnames=history[0])
            w.writeheader()
            w.writerows(history)
        fig, ax = plt.subplots()
        ax.plot(
            [x["epoch"] for x in history],
            [x["train_loss"] for x in history],
            label="Train",
        )
        ax.plot(
            [x["epoch"] for x in history],
            [x["val_loss"] for x in history],
            label="Validation",
        )
        ax.legend()
        fig.savefig(HISTORY / "training_curve.png")
        plt.close(fig)
        print(
            epoch,
            tr,
            va,
            optimizer.param_groups[0]["lr"],
            time.perf_counter() - begin,
            counter,
        )
        if counter >= PATIENCE:
            break


if __name__ == "__main__":
    main()
