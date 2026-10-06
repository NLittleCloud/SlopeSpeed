"""Configurable training entry point for Model2 v3 experiments."""

from __future__ import annotations

import argparse
import csv
import importlib
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset

from ML.Model2.model_v3.data.dataset import (
    UPHILL_CLASS_THRESHOLD as DATASET_UPHILL_CLASS_THRESHOLD,
)
from ML.Model2.model_v3.data.control_normalization import load_control_statistics
from ML.Model2.model_v3.data.normalization import load_statistics
from ML.Model2.model_v3.data.torch_data import (
    TorchSlopeMultitaskForecastDataset,
)
from ML.Model2.model_v3.model import (
    ControlAwareMultiScaleCNN,
    ControlAwareTCNMultiTask,
    SlopeOnlyForecastMultiTask,
    SlopeUphillMultitaskGRU,
)

CONFIG_MODULES = {
    "v3_3_control_tcn": "ML.Model2.model_v3.configs.v3_3_control_tcn",
}

PAST_CONTEXT = 50
FUTURE_HORIZON = 70
SEGMENT_POINTS = 10
NUM_SEGMENTS = 7

PAST_INPUT_SIZE = 6
PAST_STATS_SIZE = 10
FUTURE_SEGMENT_INPUT_SIZE = 6
PAST_HIDDEN_SIZE = 128
FUTURE_HIDDEN_SIZE = 64
STATS_HIDDEN_SIZE = 32
REGRESSION_HIDDEN_1 = 128
REGRESSION_HIDDEN_2 = 64
CLASSIFICATION_HIDDEN = 64
SEGMENT_EMBEDDING_DIM = 16
METRIC_PROBABILITY_THRESHOLD = 0.5

MODEL_V3_ROOT = Path(__file__).resolve().parent


def load_experiment_config(name):
    if name not in CONFIG_MODULES:
        raise ValueError(f"Неизвестная конфигурация: {name}")
    config = importlib.import_module(CONFIG_MODULES[name])
    if config.UPHILL_CLASS_THRESHOLD != DATASET_UPHILL_CLASS_THRESHOLD:
        raise ValueError(
            "UPHILL_CLASS_THRESHOLD config не совпадает с classification "
            "target в dataset.py"
        )
    expected_modes = {
        "full": "full",
        "slope_only": "slope_only",
        "control_tcn": "control_tcn",
        "control_multiscale": "control_tcn",
    }
    expected_mode = expected_modes.get(config.MODEL_VARIANT)
    if expected_mode is None:
        raise ValueError(f"Неизвестный MODEL_VARIANT: {config.MODEL_VARIANT}")
    if config.FEATURE_MODE != expected_mode:
        raise ValueError(
            f"MODEL_VARIANT={config.MODEL_VARIANT} несовместим с "
            f"FEATURE_MODE={config.FEATURE_MODE}"
        )
    return config


def is_control_model(config):
    return config.MODEL_VARIANT in {"control_tcn", "control_multiscale"}


def create_fixed_subset(dataset, sample_count, seed):
    actual_count = min(sample_count, len(dataset))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:actual_count]
    return Subset(dataset, indices.tolist())


def create_training_dataset(config, split, sample_count, seed, normalize=True):
    dataset = TorchSlopeMultitaskForecastDataset(
        split=split,
        normalize=normalize,
        feature_mode=config.FEATURE_MODE,
    )
    if config.USE_FULL_TRAIN:
        return dataset
    return create_fixed_subset(dataset, sample_count, seed)


def create_loader(config, dataset, shuffle, seed, device):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
        pin_memory=device.type == "cuda",
        generator=generator,
    )


def calculate_classification_pos_weight(config, dataset, batch_size=512):
    """Calculate N_negative/N_positive on the exact selected TRAIN subset."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    positive = 0.0
    total = 0
    for batch in loader:
        target = batch["target_uphill"]
        positive += float(target.sum().item())
        total += target.numel()
    negative = total - positive
    if positive <= 0 or negative <= 0:
        raise RuntimeError(
            f"Некорректный баланс TRAIN classification target: "
            f"positive={positive}, negative={negative}"
        )
    raw_weight = negative / positive
    actual_weight = min(raw_weight, config.POS_WEIGHT_MAX)
    return actual_weight, raw_weight, int(positive), int(negative)


def multitask_loss(
    config,
    outputs,
    target_slope_normalized,
    target_slope_real,
    target_uphill,
    target_mean,
    target_std,
    pos_weight,
):
    prediction_normalized = outputs["slope"]
    prediction_real = prediction_normalized * target_std + target_mean

    # Regression loss estimates the mean physical grade of each future segment.
    element_regression = F.smooth_l1_loss(
        prediction_normalized,
        target_slope_normalized,
        reduction="none",
    )
    regression_weights = 1.0 + config.UPHILL_WEIGHT_ALPHA * torch.clamp(
        target_slope_real, min=0.0
    )
    regression_loss = torch.sum(regression_weights * element_regression) / torch.sum(
        regression_weights
    )

    # This term reduces systematic underestimation of positive grades.
    uphill_mask = target_slope_real >= config.UPHILL_REGRESSION_THRESHOLD
    underprediction = torch.where(
        uphill_mask,
        torch.relu(target_slope_real - prediction_real),
        torch.zeros_like(target_slope_real),
    )
    underprediction_loss = underprediction.mean()

    # This term explicitly teaches the shared representation to detect >=3% hills.
    classification_loss = F.binary_cross_entropy_with_logits(
        outputs["uphill_logits"],
        target_uphill,
        pos_weight=pos_weight,
    )
    total_loss = (
        regression_loss
        + config.LAMBDA_UNDER * underprediction_loss
        + config.LAMBDA_CLASS * classification_loss
    )
    return {
        "total": total_loss,
        "regression": regression_loss,
        "underprediction": underprediction_loss,
        "classification": classification_loss,
        "prediction_real": prediction_real,
    }


def control_multitask_loss(
    config,
    outputs,
    target_mean_normalized,
    target_mean_real,
    target_severity_normalized,
    target_severity_real,
    target_uphill,
    mean_target_mean,
    mean_target_std,
    severity_target_mean,
    severity_target_std,
    pos_weight,
):
    """Loss for the control-oriented dual-regression experiment."""
    prediction_mean_real = outputs["mean_slope"] * mean_target_std + mean_target_mean
    prediction_severity_real = (
        outputs["uphill_severity"] * severity_target_std + severity_target_mean
    )
    horizon_weights = torch.as_tensor(
        config.HORIZON_WEIGHTS,
        dtype=target_mean_real.dtype,
        device=target_mean_real.device,
    ).view(1, NUM_SEGMENTS, 1)

    # Mean slope describes the overall vertical profile. The dead zone keeps
    # small near-zero bumps from dominating without giving flat roads zero weight.
    mean_element = F.smooth_l1_loss(
        outputs["mean_slope"], target_mean_normalized, reduction="none"
    )
    absolute_mean = torch.abs(target_mean_real)
    mean_weights = torch.where(
        absolute_mean < config.DEAD_ZONE,
        torch.full_like(absolute_mean, 0.25),
        torch.where(
            absolute_mean < config.UPHILL_SEVERITY_THRESHOLD,
            torch.full_like(absolute_mean, 0.75),
            torch.ones_like(absolute_mean),
        ),
    )
    uphill_emphasis = torch.where(
        target_mean_real >= config.UPHILL_SEVERITY_THRESHOLD,
        1.0 + 0.25 * (target_mean_real - config.UPHILL_SEVERITY_THRESHOLD),
        torch.ones_like(target_mean_real),
    )
    mean_weights = mean_weights * uphill_emphasis * horizon_weights
    mean_loss = torch.sum(mean_weights * mean_element) / torch.sum(mean_weights)

    # Severity represents the steepest sustained approximately 30 m uphill.
    severity_element = F.smooth_l1_loss(
        outputs["uphill_severity"],
        target_severity_normalized,
        reduction="none",
    )
    severity_weights = torch.clamp(
        1.0 + config.SEVERITY_WEIGHT_ALPHA * torch.clamp(target_severity_real, min=0.0),
        max=config.SEVERITY_WEIGHT_MAX,
    )
    severity_weights = severity_weights * horizon_weights
    severity_loss = torch.sum(severity_weights * severity_element) / torch.sum(
        severity_weights
    )

    # Underprediction is safety-relevant only for a genuinely meaningful hill.
    relevant = target_severity_real >= config.UPHILL_SEVERITY_THRESHOLD
    if relevant.any():
        underprediction_loss = torch.relu(
            target_severity_real[relevant] - prediction_severity_real[relevant]
        ).mean()
    else:
        underprediction_loss = prediction_severity_real.sum() * 0.0

    # The classification head separately learns significant-uphill detection.
    classification_element = F.binary_cross_entropy_with_logits(
        outputs["uphill_logits"],
        target_uphill,
        pos_weight=pos_weight,
        reduction="none",
    )
    classification_loss = torch.sum(
        horizon_weights * classification_element
    ) / torch.sum(horizon_weights.expand_as(classification_element))
    total_loss = (
        config.LAMBDA_MEAN * mean_loss
        + config.LAMBDA_SEVERITY * severity_loss
        + config.LAMBDA_UNDER * underprediction_loss
        + config.LAMBDA_CLASS * classification_loss
    )
    return {
        "total": total_loss,
        "mean": mean_loss,
        "severity": severity_loss,
        "underprediction": underprediction_loss,
        "classification": classification_loss,
        "prediction_mean_real": prediction_mean_real,
        "prediction_severity_real": prediction_severity_real,
    }


def _binary_counts(target, predicted):
    target = target.bool()
    predicted = predicted.bool()
    return {
        "tp": int(torch.sum(target & predicted).item()),
        "fp": int(torch.sum(~target & predicted).item()),
        "fn": int(torch.sum(target & ~predicted).item()),
    }


def run_epoch(
    config,
    model,
    loader,
    device,
    target_mean,
    target_std,
    pos_weight,
    optimizer=None,
):
    model.train(optimizer is not None)
    sums = {
        "total": 0.0,
        "regression": 0.0,
        "underprediction": 0.0,
        "classification": 0.0,
    }
    sample_count = 0
    absolute_error_sum = 0.0
    slope_count = 0
    counts = {"tp": 0, "fp": 0, "fn": 0}
    context = torch.enable_grad() if optimizer is not None else torch.no_grad()

    with context:
        for batch in loader:
            past_sequence = batch["past_sequence"].to(device)
            past_stats = batch["past_stats"].to(device)
            future_segments = batch["future_segments"].to(device)
            target_slope = batch["target_slope"].to(device)
            target_uphill = batch["target_uphill"].to(device)
            target_slope_real = target_slope * target_std + target_mean

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(past_sequence, past_stats, future_segments)
            losses = multitask_loss(
                config,
                outputs,
                target_slope,
                target_slope_real,
                target_uphill,
                target_mean,
                target_std,
                pos_weight,
            )
            if optimizer is not None:
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
                optimizer.step()

            batch_size = target_slope.size(0)
            sample_count += batch_size
            for key in sums:
                sums[key] += float(losses[key].item()) * batch_size
            absolute_error_sum += float(
                torch.sum(
                    torch.abs(losses["prediction_real"] - target_slope_real)
                ).item()
            )
            slope_count += target_slope_real.numel()
            predicted_uphill = (
                torch.sigmoid(outputs["uphill_logits"]) >= METRIC_PROBABILITY_THRESHOLD
            )
            batch_counts = _binary_counts(target_uphill >= 0.5, predicted_uphill)
            for key in counts:
                counts[key] += batch_counts[key]

    precision = (
        counts["tp"] / (counts["tp"] + counts["fp"])
        if counts["tp"] + counts["fp"]
        else 0.0
    )
    recall = (
        counts["tp"] / (counts["tp"] + counts["fn"])
        if counts["tp"] + counts["fn"]
        else 0.0
    )
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "loss": sums["total"] / sample_count,
        "reg_loss": sums["regression"] / sample_count,
        "under_loss": sums["underprediction"] / sample_count,
        "cls_loss": sums["classification"] / sample_count,
        "slope_mae_pp": absolute_error_sum / slope_count,
        "uphill_precision": precision,
        "uphill_recall": recall,
        "uphill_f1": f1,
    }


def run_control_epoch(
    config,
    model,
    loader,
    device,
    mean_target_mean,
    mean_target_std,
    severity_target_mean,
    severity_target_std,
    pos_weight,
    optimizer=None,
):
    model.train(optimizer is not None)
    loss_sums = {
        "total": 0.0,
        "mean": 0.0,
        "severity": 0.0,
        "underprediction": 0.0,
        "classification": 0.0,
    }
    sample_count = 0
    mean_absolute_error_sum = 0.0
    severity_absolute_error_sum = 0.0
    target_count = 0
    strong_underprediction_sum = 0.0
    strong_uphill_count = 0
    counts = {"tp": 0, "fp": 0, "fn": 0}
    context = torch.enable_grad() if optimizer is not None else torch.no_grad()

    with context:
        for batch in loader:
            past_sequence = batch["past_sequence"].to(device)
            past_stats = batch["past_stats"].to(device)
            target_mean = batch["target_mean_slope"].to(device)
            target_severity = batch["target_uphill_severity"].to(device)
            target_uphill = batch["target_uphill"].to(device)
            target_mean_real = target_mean * mean_target_std + mean_target_mean
            target_severity_real = (
                target_severity * severity_target_std + severity_target_mean
            )

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(past_sequence, past_stats)
            losses = control_multitask_loss(
                config,
                outputs,
                target_mean,
                target_mean_real,
                target_severity,
                target_severity_real,
                target_uphill,
                mean_target_mean,
                mean_target_std,
                severity_target_mean,
                severity_target_std,
                pos_weight,
            )
            if optimizer is not None:
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
                optimizer.step()

            batch_size = target_mean.size(0)
            sample_count += batch_size
            for key in loss_sums:
                loss_sums[key] += float(losses[key].item()) * batch_size
            mean_absolute_error_sum += float(
                torch.abs(losses["prediction_mean_real"] - target_mean_real)
                .sum()
                .item()
            )
            severity_absolute_error_sum += float(
                torch.abs(losses["prediction_severity_real"] - target_severity_real)
                .sum()
                .item()
            )
            target_count += target_mean_real.numel()

            strong_mask = target_severity_real >= config.UPHILL_CLASS_THRESHOLD
            strong_underprediction_sum += float(
                torch.relu(
                    target_severity_real[strong_mask]
                    - losses["prediction_severity_real"][strong_mask]
                )
                .sum()
                .item()
            )
            strong_uphill_count += int(strong_mask.sum().item())
            predicted_uphill = (
                torch.sigmoid(outputs["uphill_logits"]) >= METRIC_PROBABILITY_THRESHOLD
            )
            batch_counts = _binary_counts(target_uphill >= 0.5, predicted_uphill)
            for key in counts:
                counts[key] += batch_counts[key]

    precision = (
        counts["tp"] / (counts["tp"] + counts["fp"])
        if counts["tp"] + counts["fp"]
        else 0.0
    )
    recall = (
        counts["tp"] / (counts["tp"] + counts["fn"])
        if counts["tp"] + counts["fn"]
        else 0.0
    )
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "loss": loss_sums["total"] / sample_count,
        "mean_loss": loss_sums["mean"] / sample_count,
        "severity_loss": loss_sums["severity"] / sample_count,
        "under_loss": loss_sums["underprediction"] / sample_count,
        "cls_loss": loss_sums["classification"] / sample_count,
        "mean_slope_mae_pp": mean_absolute_error_sum / target_count,
        "severity_mae_pp": severity_absolute_error_sum / target_count,
        "uphill_precision": precision,
        "uphill_recall": recall,
        "uphill_f1": f1,
        "strong_uphill_underprediction_mae": (
            strong_underprediction_sum / strong_uphill_count
            if strong_uphill_count
            else 0.0
        ),
        "strong_uphill_count": strong_uphill_count,
    }


def build_model(config):
    if config.MODEL_VARIANT == "control_multiscale":
        return ControlAwareMultiScaleCNN(
            past_input_size=3,
            past_stats_size=PAST_STATS_SIZE,
            stats_hidden_size=STATS_HIDDEN_SIZE,
            num_segments=NUM_SEGMENTS,
            segment_embedding_dim=SEGMENT_EMBEDDING_DIM,
            dropout=config.DROPOUT,
        )
    if config.MODEL_VARIANT == "control_tcn":
        return ControlAwareTCNMultiTask(
            past_input_size=3,
            past_stats_size=PAST_STATS_SIZE,
            stats_hidden_size=STATS_HIDDEN_SIZE,
            num_segments=NUM_SEGMENTS,
            segment_embedding_dim=SEGMENT_EMBEDDING_DIM,
            dropout=config.DROPOUT,
        )
    if config.MODEL_VARIANT == "slope_only":
        return SlopeOnlyForecastMultiTask(
            past_input_size=3,
            past_stats_size=PAST_STATS_SIZE,
            past_hidden_size=PAST_HIDDEN_SIZE,
            stats_hidden_size=STATS_HIDDEN_SIZE,
            num_segments=NUM_SEGMENTS,
            segment_embedding_dim=SEGMENT_EMBEDDING_DIM,
            regression_hidden_1=REGRESSION_HIDDEN_1,
            regression_hidden_2=REGRESSION_HIDDEN_2,
            classification_hidden=CLASSIFICATION_HIDDEN,
            dropout=config.DROPOUT,
        )
    if config.MODEL_VARIANT != "full":
        raise ValueError(f"Неизвестный MODEL_VARIANT: {config.MODEL_VARIANT}")
    return SlopeUphillMultitaskGRU(
        past_input_size=PAST_INPUT_SIZE,
        past_stats_size=PAST_STATS_SIZE,
        future_segment_input_size=FUTURE_SEGMENT_INPUT_SIZE,
        past_hidden_size=PAST_HIDDEN_SIZE,
        future_hidden_size=FUTURE_HIDDEN_SIZE,
        stats_hidden_size=STATS_HIDDEN_SIZE,
        regression_hidden_1=REGRESSION_HIDDEN_1,
        regression_hidden_2=REGRESSION_HIDDEN_2,
        classification_hidden=CLASSIFICATION_HIDDEN,
        dropout=config.DROPOUT,
    )


def save_history(history, history_dir):
    with (history_dir / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        [row["epoch"] for row in history],
        [row["train_loss"] for row in history],
        label="Train total",
    )
    axis.plot(
        [row["epoch"] for row in history],
        [row["val_loss"] for row in history],
        label="Validation total",
    )
    axis.set(xlabel="Epoch", ylabel="Loss")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(history_dir / "training_curve.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    for key, label in (
        ("val_uphill_precision", "Precision"),
        ("val_uphill_recall", "Recall"),
        ("val_uphill_f1", "F1"),
    ):
        axis.plot(
            [row["epoch"] for row in history],
            [row[key] for row in history],
            label=label,
        )
    axis.set(xlabel="Epoch", ylabel="Validation metric", ylim=(0.0, 1.0))
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(history_dir / "uphill_metrics_curve.png", dpi=160)
    plt.close(figure)


def checkpoint_metadata(
    config,
    epoch,
    model,
    optimizer,
    scheduler,
    train_metrics,
    val_metrics,
    best_val_loss,
    patience_counter,
    actual_pos_weight,
    raw_pos_weight,
    positive_count,
    negative_count,
    train_size,
    val_size,
):
    slope_only = config.MODEL_VARIANT == "slope_only"
    control_tcn = is_control_model(config)
    metadata = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "train_loss": train_metrics["loss"],
        "val_loss": val_metrics["loss"],
        "best_val_loss": best_val_loss,
        "patience_counter": patience_counter,
        "seed": config.SEED,
        "experiment_name": config.EXPERIMENT_NAME,
        "model_family": "Model2_v3",
        "model_variant": config.MODEL_VARIANT,
        "model_version": "Model2_v3",
        "target_mode": (
            "7_segment_mean_and_max_30m_uphill_multitask"
            if control_tcn
            else "7_segment_mean_slope_multitask"
        ),
        "classification_target": (
            "max_30m_uphill_slope>=3pct" if control_tcn else "slope>=3pct"
        ),
        "uphill_class_threshold": config.UPHILL_CLASS_THRESHOLD,
        "lambda_under": config.LAMBDA_UNDER,
        "lambda_class": config.LAMBDA_CLASS,
        "pos_weight_max": config.POS_WEIGHT_MAX,
        "actual_pos_weight": actual_pos_weight,
        "raw_pos_weight": raw_pos_weight,
        "classification_positive_count": positive_count,
        "classification_negative_count": negative_count,
        "dropout": config.DROPOUT,
        "train_samples": train_size,
        "val_samples": val_size,
        "past_context": PAST_CONTEXT,
        "future_horizon": FUTURE_HORIZON,
        "segment_points": SEGMENT_POINTS,
        "num_segments": NUM_SEGMENTS,
        "metric_probability_threshold": METRIC_PROBABILITY_THRESHOLD,
        "past_features": (
            ["z_rel", "dz", "slope_pct"]
            if slope_only or control_tcn
            else [
                "z_rel",
                "dz",
                "slope_pct",
                "heading_sin",
                "heading_cos",
                "curvature",
            ]
        ),
        "future_features": (
            []
            if slope_only or control_tcn
            else [
                "mean_heading_sin",
                "mean_heading_cos",
                "mean_curvature",
                "max_abs_curvature",
                "heading_change_rad",
                "relative_position",
            ]
        ),
        "segment_embedding_dim": (
            SEGMENT_EMBEDDING_DIM if slope_only or control_tcn else None
        ),
    }
    if control_tcn:
        metadata.update(
            {
                "dead_zone": config.DEAD_ZONE,
                "uphill_severity_threshold": config.UPHILL_SEVERITY_THRESHOLD,
                "severity_weight_alpha": config.SEVERITY_WEIGHT_ALPHA,
                "severity_weight_max": config.SEVERITY_WEIGHT_MAX,
                "lambda_mean": config.LAMBDA_MEAN,
                "lambda_severity": config.LAMBDA_SEVERITY,
                "horizon_weights": config.HORIZON_WEIGHTS,
                "control_metric": "strong_uphill_underprediction_mae",
            }
        )
    else:
        metadata.update(
            {
                "uphill_regression_threshold": config.UPHILL_REGRESSION_THRESHOLD,
                "uphill_weight_alpha": config.UPHILL_WEIGHT_ALPHA,
            }
        )
    return metadata


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        choices=sorted(CONFIG_MODULES),
        default="v3_default",
        help="Training/loss experiment configuration.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_experiment_config(args.config)
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_dir = MODEL_V3_ROOT / "checkpoints" / config.EXPERIMENT_NAME
    history_dir = MODEL_V3_ROOT / "history" / config.EXPERIMENT_NAME
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)

    statistics = load_statistics()
    target_statistics = statistics["target"]["mean_segment_slope_pct"]
    target_mean = float(target_statistics["mean"])
    target_std = float(target_statistics["std"])
    control_tcn = is_control_model(config)
    severity_mean = None
    severity_std = None
    if control_tcn:
        control_statistics = load_control_statistics()["uphill_severity_target"]
        severity_mean = float(control_statistics["mean"])
        severity_std = float(control_statistics["std"])

    train_dataset = create_training_dataset(
        config,
        "train",
        config.TRAIN_SAMPLES,
        config.TRAIN_SUBSET_SEED,
    )
    val_dataset = create_training_dataset(
        config,
        "val",
        config.VAL_SAMPLES,
        config.VAL_SUBSET_SEED,
    )
    (
        pos_weight_value,
        raw_pos_weight,
        positive_count,
        negative_count,
    ) = calculate_classification_pos_weight(config, train_dataset)
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=device)
    train_loader = create_loader(
        config, train_dataset, True, config.TRAIN_SUBSET_SEED, device
    )
    val_loader = create_loader(
        config, val_dataset, False, config.VAL_SUBSET_SEED, device
    )

    model = build_model(config).to(device)
    optimizer = Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    first_epoch = 1
    best_val_loss = float("inf")
    best_hill_f1 = float("-inf")
    best_severity_mae = float("inf")
    patience_counter = 0
    history = []

    if config.RESUME_FROM is not None:
        checkpoint = torch.load(
            config.RESUME_FROM, map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        first_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["best_val_loss"]
        best_hill_f1 = checkpoint.get("best_hill_f1", best_hill_f1)
        best_severity_mae = checkpoint.get("best_severity_mae", best_severity_mae)
        patience_counter = checkpoint["patience_counter"]

    print(
        f"experiment={config.EXPERIMENT_NAME} device={device} "
        f"train={len(train_dataset)} val={len(val_dataset)} "
        f"raw_pos_weight={raw_pos_weight:.6f} "
        f"actual_pos_weight={pos_weight_value:.6f} "
        f"parameters={sum(parameter.numel() for parameter in model.parameters())}"
    )

    for epoch in range(first_epoch, config.EPOCHS + 1):
        started = time.perf_counter()
        if control_tcn:
            train_metrics = run_control_epoch(
                config,
                model,
                train_loader,
                device,
                target_mean,
                target_std,
                severity_mean,
                severity_std,
                pos_weight,
                optimizer,
            )
            val_metrics = run_control_epoch(
                config,
                model,
                val_loader,
                device,
                target_mean,
                target_std,
                severity_mean,
                severity_std,
                pos_weight,
            )
        else:
            train_metrics = run_epoch(
                config,
                model,
                train_loader,
                device,
                target_mean,
                target_std,
                pos_weight,
                optimizer,
            )
            val_metrics = run_epoch(
                config,
                model,
                val_loader,
                device,
                target_mean,
                target_std,
                pos_weight,
            )
        scheduler.step(val_metrics["loss"])
        improved = val_metrics["loss"] < best_val_loss - config.MIN_DELTA
        improved_hill_f1 = control_tcn and val_metrics["uphill_f1"] > best_hill_f1
        improved_severity_mae = (
            control_tcn and val_metrics["severity_mae_pp"] < best_severity_mae
        )
        if improved:
            best_val_loss = val_metrics["loss"]
            patience_counter = 0
        else:
            patience_counter += 1
        if improved_hill_f1:
            best_hill_f1 = val_metrics["uphill_f1"]
        if improved_severity_mae:
            best_severity_mae = val_metrics["severity_mae_pp"]

        checkpoint = checkpoint_metadata(
            config,
            epoch,
            model,
            optimizer,
            scheduler,
            train_metrics,
            val_metrics,
            best_val_loss,
            patience_counter,
            pos_weight_value,
            raw_pos_weight,
            positive_count,
            negative_count,
            len(train_dataset),
            len(val_dataset),
        )
        if control_tcn:
            checkpoint["best_hill_f1"] = best_hill_f1
            checkpoint["best_severity_mae"] = best_severity_mae
        torch.save(checkpoint, checkpoint_dir / config.LAST_CHECKPOINT_NAME)
        if improved:
            torch.save(checkpoint, checkpoint_dir / config.BEST_CHECKPOINT_NAME)
            if control_tcn:
                torch.save(checkpoint, checkpoint_dir / "best_total_loss.pt")
        if improved_hill_f1:
            torch.save(checkpoint, checkpoint_dir / "best_hill_f1.pt")
        if improved_severity_mae:
            torch.save(checkpoint, checkpoint_dir / "best_severity_mae.pt")

        history_row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
        }
        if control_tcn:
            history_row.update(
                {
                    "val_mean_loss": val_metrics["mean_loss"],
                    "val_severity_loss": val_metrics["severity_loss"],
                    "val_under_loss": val_metrics["under_loss"],
                    "val_cls_loss": val_metrics["cls_loss"],
                    "val_mean_slope_mae_pp": val_metrics["mean_slope_mae_pp"],
                    "val_severity_mae_pp": val_metrics["severity_mae_pp"],
                    "val_uphill_precision": val_metrics["uphill_precision"],
                    "val_uphill_recall": val_metrics["uphill_recall"],
                    "val_uphill_f1": val_metrics["uphill_f1"],
                    "val_strong_uphill_underprediction_mae": val_metrics[
                        "strong_uphill_underprediction_mae"
                    ],
                    "val_strong_uphill_count": val_metrics["strong_uphill_count"],
                }
            )
        else:
            history_row.update(
                {
                    "val_reg_loss": val_metrics["reg_loss"],
                    "val_under_loss": val_metrics["under_loss"],
                    "val_cls_loss": val_metrics["cls_loss"],
                    "val_slope_mae_pp": val_metrics["slope_mae_pp"],
                    "val_uphill_precision": val_metrics["uphill_precision"],
                    "val_uphill_recall": val_metrics["uphill_recall"],
                    "val_uphill_f1": val_metrics["uphill_f1"],
                }
            )
        history_row["learning_rate"] = optimizer.param_groups[0]["lr"]
        history.append(history_row)
        save_history(history, history_dir)
        if control_tcn:
            print(
                f"epoch={epoch} "
                f"train_total_loss={train_metrics['loss']:.6f} "
                f"val_total_loss={val_metrics['loss']:.6f} "
                f"val_mean_loss={val_metrics['mean_loss']:.6f} "
                f"val_severity_loss={val_metrics['severity_loss']:.6f} "
                f"val_under_loss={val_metrics['under_loss']:.6f} "
                f"val_cls_loss={val_metrics['cls_loss']:.6f} "
                f"mean_slope_MAE_pp={val_metrics['mean_slope_mae_pp']:.6f} "
                f"severity_MAE_pp={val_metrics['severity_mae_pp']:.6f} "
                "strong_uphill_underprediction_MAE="
                f"{val_metrics['strong_uphill_underprediction_mae']:.6f} "
                f"strong_uphill_count={val_metrics['strong_uphill_count']} "
                f"precision={val_metrics['uphill_precision']:.4f} "
                f"recall={val_metrics['uphill_recall']:.4f} "
                f"f1={val_metrics['uphill_f1']:.4f} "
                f"lr={optimizer.param_groups[0]['lr']:.6g} "
                f"seconds={time.perf_counter() - started:.1f} "
                f"patience={patience_counter}"
            )
        else:
            print(
                f"epoch={epoch} train={train_metrics['loss']:.6f} "
                f"val={val_metrics['loss']:.6f} "
                f"reg={val_metrics['reg_loss']:.6f} "
                f"under={val_metrics['under_loss']:.6f} "
                f"cls={val_metrics['cls_loss']:.6f} "
                f"mae_pp={val_metrics['slope_mae_pp']:.6f} "
                f"precision={val_metrics['uphill_precision']:.4f} "
                f"recall={val_metrics['uphill_recall']:.4f} "
                f"f1={val_metrics['uphill_f1']:.4f} "
                f"lr={optimizer.param_groups[0]['lr']:.6g} "
                f"seconds={time.perf_counter() - started:.1f} "
                f"patience={patience_counter}"
            )
        if patience_counter >= config.PATIENCE:
            break


if __name__ == "__main__":
    main()
