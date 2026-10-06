"""Train Model2_2 v1.

Training subset:
- train: 12,000 windows
- val:   2,500 windows
- test:  full frozen test set

Train/val subsets are deterministic and stratified by district_id.
"""

from __future__ import annotations

import argparse
import csv
import json
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from ML.Model2_2.model_v1 import path_config as C
from ML.Model2_2.model_v1.dataset import (
    Model2V1Dataset,
    load_normalization,
)
from ML.Model2_2.model_v1.model import (
    build_model,
    count_parameters,
)
from ML.Model2_2.model_v1.baseline import (
    dem_prediction,
    metrics,
    hills,
)


# ============================================================
# TRAINING CONFIG
# ============================================================

TRAIN_SUBSET_SIZE = 12_000
VAL_SUBSET_SIZE = 2_500

TRAIN_SUBSET_SEED = 42
VAL_SUBSET_SEED = 43

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 5
MIN_DELTA = 1e-4

GRAD_CLIP = 1.0


# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_everything():
    random.seed(C.RANDOM_SEED)
    np.random.seed(C.RANDOM_SEED)
    torch.manual_seed(C.RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(C.RANDOM_SEED)


# ============================================================
# STRATIFIED SUBSET
# ============================================================

def get_district_ids(dataset):
    """
    Extract district_id for every window.

    Model2V1Dataset stores the window table in dataset.windows.
    """
    if not hasattr(dataset, "windows"):
        raise RuntimeError(
            "Model2V1Dataset does not expose 'windows'. "
            "Cannot create district-stratified subset safely."
        )

    windows = dataset.windows

    if "district_id" not in windows.columns:
        raise RuntimeError(
            "Column 'district_id' not found in dataset.windows."
        )

    return windows["district_id"].astype(str).to_numpy()


def stratified_subset(
    dataset,
    subset_size: int,
    seed: int,
    split_name: str,
):
    """
    Deterministic proportional sampling by district_id.

    No replacement.
    """

    if subset_size is None or subset_size >= len(dataset):
        print(
            f"{split_name}: using FULL dataset "
            f"({len(dataset):,} windows)"
        )
        return dataset

    district_ids = get_district_ids(dataset)

    rng = np.random.default_rng(seed)

    unique_districts, counts = np.unique(
        district_ids,
        return_counts=True,
    )

    proportions = counts / counts.sum()

    # Initial proportional allocation.
    allocations = np.floor(
        proportions * subset_size
    ).astype(int)

    # Distribute remaining samples caused by flooring.
    remaining = subset_size - allocations.sum()

    fractional = (
        proportions * subset_size
        - allocations
    )

    order = np.argsort(-fractional)

    for i in order[:remaining]:
        allocations[i] += 1

    selected_indices = []

    print()
    print(
        f"{split_name}: stratified subset "
        f"{subset_size:,}/{len(dataset):,}"
    )

    for district, available, requested in zip(
        unique_districts,
        counts,
        allocations,
    ):
        indices = np.flatnonzero(
            district_ids == district
        )

        requested = min(
            int(requested),
            len(indices),
        )

        chosen = rng.choice(
            indices,
            size=requested,
            replace=False,
        )

        selected_indices.extend(
            chosen.tolist()
        )

        print(
            f"  {district}: "
            f"{requested:,}/{available:,}"
        )

    # Normally allocation already equals subset_size.
    # This is only a safety fallback.
    if len(selected_indices) < subset_size:
        selected_set = set(selected_indices)

        remaining_indices = np.array(
            [
                i
                for i in range(len(dataset))
                if i not in selected_set
            ],
            dtype=np.int64,
        )

        need = subset_size - len(selected_indices)

        extra = rng.choice(
            remaining_indices,
            size=need,
            replace=False,
        )

        selected_indices.extend(
            extra.tolist()
        )

    selected_indices = np.asarray(
        selected_indices,
        dtype=np.int64,
    )

    # Shuffle the final index list deterministically.
    rng.shuffle(selected_indices)

    if len(selected_indices) != subset_size:
        raise RuntimeError(
            f"{split_name}: expected "
            f"{subset_size} selected windows, "
            f"got {len(selected_indices)}."
        )

    return Subset(
        dataset,
        selected_indices.tolist(),
    )


# ============================================================
# DATA LOADERS
# ============================================================

def create_datasets_and_loaders(
    smoke_test=False,
):
    # --------------------------------------------------------
    # Load full frozen datasets first.
    # --------------------------------------------------------

    full_train = Model2V1Dataset(
        "train",
        True,
        True,
    )

    full_val = Model2V1Dataset(
        "val",
        True,
        True,
    )

    full_test = Model2V1Dataset(
        "test",
        True,
        True,
    )

    print()
    print("Full frozen datasets:")
    print(
        f"  train = {len(full_train):,}"
    )
    print(
        f"  val   = {len(full_val):,}"
    )
    print(
        f"  test  = {len(full_test):,}"
    )

    # --------------------------------------------------------
    # Smoke test does not need the full subset.
    # --------------------------------------------------------

    if smoke_test:
        train_dataset = stratified_subset(
            full_train,
            min(64, len(full_train)),
            TRAIN_SUBSET_SEED,
            "Smoke train",
        )

        val_dataset = stratified_subset(
            full_val,
            min(64, len(full_val)),
            VAL_SUBSET_SEED,
            "Smoke val",
        )

        batch_size = 8

    else:
        # ----------------------------------------------------
        # Real training subsets.
        # ----------------------------------------------------

        train_dataset = stratified_subset(
            full_train,
            TRAIN_SUBSET_SIZE,
            TRAIN_SUBSET_SEED,
            "Train",
        )

        val_dataset = stratified_subset(
            full_val,
            VAL_SUBSET_SIZE,
            VAL_SUBSET_SEED,
            "Validation",
        )

        # TEST IS ALWAYS FULL.
        test_dataset = full_test

        batch_size = BATCH_SIZE

    if smoke_test:
        test_dataset = full_test

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    return (
        train_dataset,
        val_dataset,
        test_dataset,
        train_loader,
        val_loader,
        test_loader,
    )


# ============================================================
# NORMALIZATION
# ============================================================

def residual_to_real(
    normalized_residual,
    normalization,
):
    section = normalization[
        "residual_targets"
    ]

    idx = section["features"].index(
        "target_residual_slope_30m"
    )

    mean = float(
        section["mean"][idx]
    )

    std = float(
        section["std"][idx]
    )

    return (
        normalized_residual * std
        + mean
    )


# ============================================================
# LOSS
# ============================================================

def loss_function(
    predicted_residual_normalized,
    batch,
    normalization,
):
    """
    Residual-learning loss.

    The model predicts:

        road_slope =
            DEM_slope +
            neural_residual

    We train against normalized residual target.

    Strong slopes receive a small additional weight.
    """

    target_residual = batch[
        "target_residual_slope_30m"
    ]

    target_slope = batch[
        "target_slope_30m"
    ]

    abs_slope = target_slope.abs()

    weights = torch.where(
        abs_slope < 0.5,
        0.5,
        torch.where(
            abs_slope < 2.0,
            1.0,
            1.25,
        ),
    )

    # Extra mild weight for strong uphill.
    weights = torch.where(
        target_slope >= 3.0,
        weights * 1.25,
        weights,
    )

    point_loss = F.smooth_l1_loss(
        predicted_residual_normalized,
        target_residual,
        reduction="none",
    )

    weighted_loss = (
        point_loss * weights
    ).mean()

    # Small correction regularization:
    # do not change an already good DEM unnecessarily.
    predicted_residual_real = (
        residual_to_real(
            predicted_residual_normalized,
            normalization,
        )
    )

    correction_regularization = (
        predicted_residual_real
        .abs()
        .mean()
    )

    total_loss = (
        weighted_loss
        + 0.01
        * correction_regularization
    )

    return total_loss


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    normalization,
    collect=False,
):
    model.eval()

    all_gt = []
    all_prediction = []
    all_dem = []

    all_residual_gt = []
    all_residual_prediction = []

    losses = []

    for batch in loader:

        moved = {
            key: (
                value.to(
                    device,
                    non_blocking=True,
                )
                if torch.is_tensor(value)
                else value
            )
            for key, value
            in batch.items()
        }

        predicted_residual_norm = model(
            moved["past_sequence"],
            moved[
                "future_dem_sequence"
            ],
        )

        loss = loss_function(
            predicted_residual_norm,
            moved,
            normalization,
        )

        losses.append(
            float(
                loss.detach().cpu()
            )
        )

        # --------------------------------------------
        # DEM slope in real physical units.
        # --------------------------------------------

        dem_slope = dem_prediction(
            moved[
                "future_dem_sequence"
            ],
            normalization,
        )

        # --------------------------------------------
        # NN residual in real physical units.
        # --------------------------------------------

        predicted_residual_real = (
            residual_to_real(
                predicted_residual_norm,
                normalization,
            )
        )

        # --------------------------------------------
        # Final Model2 prediction.
        # --------------------------------------------

        predicted_slope = (
            dem_slope
            + predicted_residual_real
        )

        gt_slope = moved[
            "target_slope_30m"
        ]

        all_gt.append(
            gt_slope.cpu().numpy()
        )

        all_prediction.append(
            predicted_slope
            .cpu()
            .numpy()
        )

        all_dem.append(
            dem_slope
            .cpu()
            .numpy()
        )

        all_residual_gt.append(
            moved[
                "target_residual_slope_30m_real"
            ]
            .cpu()
            .numpy()
        )

        all_residual_prediction.append(
            predicted_residual_real
            .cpu()
            .numpy()
        )

    gt = np.concatenate(
        all_gt
    )

    prediction = np.concatenate(
        all_prediction
    )

    dem = np.concatenate(
        all_dem
    )

    residual_gt = np.concatenate(
        all_residual_gt
    )

    residual_prediction = np.concatenate(
        all_residual_prediction
    )

    # --------------------------------------------------------
    # Regression metrics.
    # --------------------------------------------------------

    model_metrics = metrics(
        gt,
        prediction,
    )

    dem_metrics = metrics(
        gt,
        dem,
    )

    # --------------------------------------------------------
    # Hill >= 3%.
    # --------------------------------------------------------

    model_hill3 = hills(
        gt,
        prediction,
        3.0,
    )

    dem_hill3 = hills(
        gt,
        dem,
        3.0,
    )

    # --------------------------------------------------------
    # Model vs DEM point-wise wins.
    # --------------------------------------------------------

    model_error = np.abs(
        prediction - gt
    )

    dem_error = np.abs(
        dem - gt
    )

    eps = 1e-8

    model_wins = (
        model_error
        < dem_error - eps
    )

    dem_wins = (
        dem_error
        < model_error - eps
    )

    ties = ~(
        model_wins
        | dem_wins
    )

    model_metrics.update(
        {
            "loss": float(
                np.mean(losses)
            ),

            "dem_mae":
                dem_metrics["mae"],

            "improvement_pct":
                100.0
                * (
                    dem_metrics["mae"]
                    - model_metrics["mae"]
                )
                / dem_metrics["mae"],

            "hill3_precision":
                model_hill3[
                    "precision"
                ],

            "hill3_recall":
                model_hill3[
                    "recall"
                ],

            "hill3_f1":
                model_hill3[
                    "f1"
                ],

            "dem_hill3_precision":
                dem_hill3[
                    "precision"
                ],

            "dem_hill3_recall":
                dem_hill3[
                    "recall"
                ],

            "dem_hill3_f1":
                dem_hill3[
                    "f1"
                ],

            "residual_mae":
                float(
                    np.mean(
                        np.abs(
                            residual_prediction
                            - residual_gt
                        )
                    )
                ),

            "model_wins_pct":
                float(
                    100.0
                    * model_wins.mean()
                ),

            "dem_wins_pct":
                float(
                    100.0
                    * dem_wins.mean()
                ),

            "tie_pct":
                float(
                    100.0
                    * ties.mean()
                ),
        }
    )

    if collect:
        return (
            model_metrics,
            gt,
            prediction,
            dem,
            residual_gt,
            residual_prediction,
        )

    return model_metrics


# ============================================================
# SAVE FINAL TEST RESULTS
# ============================================================

def save_test_results(
    result,
    gt,
    prediction,
    dem,
):
    evaluation_dir = (
        C.MODEL_ROOT
        / "evaluation"
    )

    evaluation_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        evaluation_dir
        / "test_metrics.json"
    ).write_text(
        json.dumps(
            result,
            indent=2,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Horizon metrics.
    #
    # Since spacing is exactly 10m in the prepared dataset:
    #
    # 0:10   ~= 0-100m
    # 10:30  ~= 100-300m
    # ...
    # --------------------------------------------------------

    horizons = [
        (0, 10, "0-100m"),
        (10, 30, "100-300m"),
        (30, 50, "300-500m"),
        (50, 70, "500-700m"),
        (70, 100, "700-1000m"),
    ]

    horizon_rows = []

    for start, end, name in horizons:

        model_h = metrics(
            gt[:, start:end],
            prediction[:, start:end],
        )

        dem_h = metrics(
            gt[:, start:end],
            dem[:, start:end],
        )

        improvement = (
            100.0
            * (
                dem_h["mae"]
                - model_h["mae"]
            )
            / dem_h["mae"]
        )

        horizon_rows.append(
            {
                "horizon": name,

                "model_mae":
                    model_h["mae"],

                "model_rmse":
                    model_h["rmse"],

                "model_median_ae":
                    model_h[
                        "median_ae"
                    ],

                "model_p95_ae":
                    model_h[
                        "p95_ae"
                    ],

                "dem_mae":
                    dem_h["mae"],

                "dem_rmse":
                    dem_h["rmse"],

                "improvement_pct":
                    improvement,
            }
        )

    with (
        evaluation_dir
        / "by_horizon.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=
                horizon_rows[0].keys(),
        )

        writer.writeheader()
        writer.writerows(
            horizon_rows
        )

    # --------------------------------------------------------
    # Hill metrics.
    # --------------------------------------------------------

    hill_rows = []

    for threshold in (
        2.0,
        3.0,
        4.0,
        5.0,
    ):

        for source_name, values in (
            (
                "model",
                prediction,
            ),
            (
                "dem",
                dem,
            ),
        ):

            h = hills(
                gt,
                values,
                threshold,
            )

            hill_rows.append(
                {
                    "source":
                        source_name,

                    "threshold":
                        threshold,

                    **h,
                }
            )

    with (
        evaluation_dir
        / "hill_detection.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=
                hill_rows[0].keys(),
        )

        writer.writeheader()
        writer.writerows(
            hill_rows
        )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Directories.
    # --------------------------------------------------------

    C.ensure_directories()

    checkpoint_dir = (
        C.MODEL_ROOT
        / "checkpoints"
    )

    history_dir = (
        C.MODEL_ROOT
        / "history"
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Seed.
    # --------------------------------------------------------

    seed_everything()

    # --------------------------------------------------------
    # Device.
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print("Device:", device)

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    # --------------------------------------------------------
    # Normalization.
    # --------------------------------------------------------

    normalization = (
        load_normalization()
    )

    # --------------------------------------------------------
    # Dataset.
    # --------------------------------------------------------

    (
        train_dataset,
        val_dataset,
        test_dataset,
        train_loader,
        val_loader,
        test_loader,
    ) = create_datasets_and_loaders(
        smoke_test=args.smoke_test,
    )

    print()
    print("Datasets used:")

    print(
        f"  train = "
        f"{len(train_dataset):,}"
    )

    print(
        f"  val   = "
        f"{len(val_dataset):,}"
    )

    print(
        f"  test  = "
        f"{len(test_dataset):,}"
        f" (FULL)"
    )

    # --------------------------------------------------------
    # Model.
    # --------------------------------------------------------

    model = build_model().to(
        device
    )

    parameter_count = (
        count_parameters(model)
    )

    print()
    print(
        "Parameters:",
        f"{parameter_count:,}",
    )

    # --------------------------------------------------------
    # Optimizer.
    # --------------------------------------------------------

    optimizer = (
        torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=
                WEIGHT_DECAY,
        )
    )

    scheduler = (
        torch.optim.lr_scheduler
        .ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2,
        )
    )

    # ========================================================
    # SMOKE TEST
    # ========================================================

    if args.smoke_test:

        batch = next(
            iter(train_loader)
        )

        moved = {
            key: (
                value.to(device)
                if torch.is_tensor(
                    value
                )
                else value
            )
            for key, value
            in batch.items()
        }

        prediction = model(
            moved[
                "past_sequence"
            ],
            moved[
                "future_dem_sequence"
            ],
        )

        expected_shape = (
            moved[
                "past_sequence"
            ].shape[0],
            C.FUTURE_HORIZON_POINTS,
            1,
        )

        assert (
            prediction.shape
            == expected_shape
        ), (
            prediction.shape,
            expected_shape,
        )

        loss = loss_function(
            prediction,
            moved,
            normalization,
        )

        optimizer.zero_grad()

        loss.backward()

        for parameter in (
            model.parameters()
        ):
            if (
                parameter.grad
                is not None
            ):
                assert torch.isfinite(
                    parameter.grad
                ).all()

        optimizer.step()

        print()
        print(
            "SMOKE TEST PASSED"
        )

        print(
            "Output shape:",
            tuple(
                prediction.shape
            ),
        )

        print(
            "Loss:",
            float(
                loss.detach()
            ),
        )

        return

    # ========================================================
    # TRAINING
    # ========================================================

    best_val_mae = float("inf")

    patience_counter = 0

    history = []

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        model.train()

        train_losses = []

        for batch in train_loader:

            moved = {
                key: (
                    value.to(
                        device,
                        non_blocking=True,
                    )
                    if torch.is_tensor(
                        value
                    )
                    else value
                )
                for key, value
                in batch.items()
            }

            optimizer.zero_grad(
                set_to_none=True
            )

            predicted_residual = (
                model(
                    moved[
                        "past_sequence"
                    ],
                    moved[
                        "future_dem_sequence"
                    ],
                )
            )

            loss = loss_function(
                predicted_residual,
                moved,
                normalization,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRAD_CLIP,
            )

            optimizer.step()

            train_losses.append(
                float(
                    loss
                    .detach()
                    .cpu()
                )
            )

        # ----------------------------------------------------
        # Validation.
        # ----------------------------------------------------

        val_metrics = evaluate(
            model,
            val_loader,
            device,
            normalization,
        )

        scheduler.step(
            val_metrics["mae"]
        )

        train_loss = float(
            np.mean(train_losses)
        )

        row = {
            "epoch": epoch,
            "train_loss":
                train_loss,

            **val_metrics,

            "lr":
                optimizer
                .param_groups[0][
                    "lr"
                ],
        }

        history.append(row)

        print(
            f"epoch={epoch:02d} "
            f"train={train_loss:.5f} "
            f"val_loss="
            f"{val_metrics['loss']:.5f} "
            f"valMAE="
            f"{val_metrics['mae']:.4f} "
            f"DEM="
            f"{val_metrics['dem_mae']:.4f} "
            f"imp="
            f"{val_metrics['improvement_pct']:.2f}% "
            f"hill3 P/R/F1="
            f"{val_metrics['hill3_precision']:.3f}/"
            f"{val_metrics['hill3_recall']:.3f}/"
            f"{val_metrics['hill3_f1']:.3f} "
            f"wins="
            f"{val_metrics['model_wins_pct']:.1f}% "
            f"lr="
            f"{optimizer.param_groups[0]['lr']:.2e}"
        )

        # ----------------------------------------------------
        # Last checkpoint.
        # ----------------------------------------------------

        torch.save(
            {
                "model_state":
                    model.state_dict(),

                "epoch":
                    epoch,

                "val_metrics":
                    val_metrics,

                "parameter_count":
                    parameter_count,

                "train_subset_size":
                    len(
                        train_dataset
                    ),

                "val_subset_size":
                    len(
                        val_dataset
                    ),
            },
            checkpoint_dir
            / "last.pt",
        )

        # ----------------------------------------------------
        # Best checkpoint by physical slope MAE.
        # ----------------------------------------------------

        if (
            val_metrics["mae"]
            <
            best_val_mae
            - MIN_DELTA
        ):

            best_val_mae = (
                val_metrics["mae"]
            )

            patience_counter = 0

            checkpoint = {
                "model_state":
                    model.state_dict(),

                "epoch":
                    epoch,

                "val_metrics":
                    val_metrics,

                "parameter_count":
                    parameter_count,

                "train_subset_size":
                    len(
                        train_dataset
                    ),

                "val_subset_size":
                    len(
                        val_dataset
                    ),

                "train_subset_seed":
                    TRAIN_SUBSET_SEED,

                "val_subset_seed":
                    VAL_SUBSET_SEED,
            }

            torch.save(
                checkpoint,
                checkpoint_dir
                / "best_val_mae.pt",
            )

            torch.save(
                checkpoint,
                checkpoint_dir
                / "best_model2_2_v1.pt",
            )

        else:

            patience_counter += 1

            if (
                patience_counter
                >= EARLY_STOPPING_PATIENCE
            ):

                print()
                print(
                    "Early stopping."
                )

                break

    # ========================================================
    # SAVE HISTORY
    # ========================================================

    (
        history_dir
        / "history.json"
    ).write_text(
        json.dumps(
            history,
            indent=2,
        ),
        encoding="utf-8",
    )

    with (
        history_dir
        / "history.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=
                history[0].keys(),
        )

        writer.writeheader()
        writer.writerows(
            history
        )

    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

    checkpoint = torch.load(
        checkpoint_dir
        / "best_model2_2_v1.pt",
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint[
            "model_state"
        ]
    )

    # ========================================================
    # FINAL FULL TEST
    # ========================================================

    print()
    print(
        "Evaluating FULL internal test..."
    )

    (
        test_metrics,
        gt,
        prediction,
        dem,
        residual_gt,
        residual_prediction,
    ) = evaluate(
        model,
        test_loader,
        device,
        normalization,
        collect=True,
    )

    save_test_results(
        test_metrics,
        gt,
        prediction,
        dem,
    )

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print()
    print(
        "================================"
    )

    print(
        "TRAINING COMPLETE"
    )

    print(
        "================================"
    )

    print(
        "Best epoch:",
        checkpoint["epoch"],
    )

    print(
        "Train subset:",
        f"{len(train_dataset):,}",
    )

    print(
        "Validation subset:",
        f"{len(val_dataset):,}",
    )

    print(
        "Internal test:",
        f"{len(test_dataset):,}",
        "(FULL)",
    )

    print()

    print(
        "TEST Model MAE:",
        f"{test_metrics['mae']:.6f}",
    )

    print(
        "TEST DEM MAE:",
        f"{test_metrics['dem_mae']:.6f}",
    )

    print(
        "Improvement:",
        f"{test_metrics['improvement_pct']:.2f}%",
    )

    print(
        "Model wins:",
        f"{test_metrics['model_wins_pct']:.2f}%",
    )

    print(
        "DEM wins:",
        f"{test_metrics['dem_wins_pct']:.2f}%",
    )

    print()

    print(
        "Hill >=3% P/R/F1:",
        f"{test_metrics['hill3_precision']:.4f} / "
        f"{test_metrics['hill3_recall']:.4f} / "
        f"{test_metrics['hill3_f1']:.4f}",
    )

    print()

    print(
        "Checkpoint:"
    )

    print(
        checkpoint_dir
        / "best_model2_2_v1.pt"
    )


if __name__ == "__main__":
    main()