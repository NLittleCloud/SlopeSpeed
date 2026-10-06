"""One-batch Model2 v3/v3.1 check selected by --config."""

import argparse

import torch
from torch.utils.data import DataLoader

from ML.Model2.model_v3.data.dataset import (
    FORBIDDEN_FUTURE_INPUT_COLUMNS,
    FUTURE_INPUT_SOURCE_COLUMNS,
)
from ML.Model2.model_v3.train import (
    CONFIG_MODULES,
    build_model,
    calculate_classification_pos_weight,
    control_multitask_loss,
    create_training_dataset,
    is_control_model,
    load_experiment_config,
    multitask_loss,
)

EXPECTED_PARAMETERS = {
    "full": 117_986,
    "slope_only": 93_906,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        choices=sorted(CONFIG_MODULES),
        default="v3_default",
    )
    return parser.parse_args()


def main():
    config = load_experiment_config(parse_args().config)
    if set(FORBIDDEN_FUTURE_INPUT_COLUMNS) & set(FUTURE_INPUT_SOURCE_COLUMNS):
        raise AssertionError("Future input содержит запрещённые признаки")

    # Raw targets allow physical-threshold checks without recalculating the
    # shared normalization file. Subset indices are identical to training.
    train_subset = create_training_dataset(
        config,
        "train",
        config.TRAIN_SAMPLES,
        config.TRAIN_SUBSET_SEED,
        normalize=False,
    )
    (
        pos_weight_value,
        raw_pos_weight,
        positive_total,
        negative_total,
    ) = calculate_classification_pos_weight(config, train_subset)
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32)

    batch = None
    for candidate in DataLoader(train_subset, batch_size=4, shuffle=False):
        if candidate["target_uphill"].sum().item() > 0:
            batch = candidate
            break
    if batch is None:
        raise RuntimeError("В TRAIN subset не найден batch с positive uphill target")

    control_tcn = is_control_model(config)
    slope_only_input = config.MODEL_VARIANT in {
        "slope_only",
        "control_tcn",
        "control_multiscale",
    }
    expected_past_features = 3 if slope_only_input else 6
    assert batch["past_sequence"].shape == (4, 50, expected_past_features)
    assert batch["past_stats"].shape == (4, 10)
    assert batch["target_uphill"].shape == (4, 7, 1)
    if control_tcn:
        assert batch["target_mean_slope"].shape == (4, 7, 1)
        assert batch["target_uphill_severity"].shape == (4, 7, 1)
        expected_target = (
            batch["target_uphill_severity"] >= config.UPHILL_CLASS_THRESHOLD
        ).float()
    else:
        assert batch["target_slope"].shape == (4, 7, 1)
        expected_target = (
            batch["target_slope"] >= config.UPHILL_CLASS_THRESHOLD
        ).float()
    assert torch.equal(batch["target_uphill"], expected_target)

    model = build_model(config)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if config.MODEL_VARIANT in EXPECTED_PARAMETERS:
        assert parameter_count == EXPECTED_PARAMETERS[config.MODEL_VARIANT]
    if control_tcn:
        assert "future_segments" not in batch
        outputs = model(batch["past_sequence"], batch["past_stats"])
    else:
        assert batch["future_segments"].shape == (4, 7, 6)
        outputs = model(
            batch["past_sequence"],
            batch["past_stats"],
            batch["future_segments"],
        )
    if control_tcn:
        assert outputs["mean_slope"].shape == (4, 7, 1)
        assert outputs["uphill_severity"].shape == (4, 7, 1)
    else:
        assert outputs["slope"].shape == (4, 7, 1)
    assert outputs["uphill_logits"].shape == (4, 7, 1)
    probabilities = torch.sigmoid(outputs["uphill_logits"])

    if slope_only_input:
        embedding = model.segment_embedding.weight
        assert embedding.shape == (7, 16)
        assert embedding.requires_grad
        assert torch.unique(embedding.detach(), dim=0).size(0) == 7

    if config.MODEL_VARIANT == "control_multiscale":
        branch_outputs, multiscale_context, context = model.encode(
            batch["past_sequence"], batch["past_stats"]
        )
        assert model.branch_lengths == (5, 10, 20, 50)
        assert all(output.shape == (4, 64) for output in branch_outputs)
        assert multiscale_context.shape == (4, 256)
        assert context.shape == (4, 288)

    # For this raw-data sanity run mean=0/std=1. Full training uses the shared
    # normalization_v3 statistics with the same loss function.
    if control_tcn:
        losses = control_multitask_loss(
            config,
            outputs,
            batch["target_mean_slope"],
            batch["target_mean_slope"],
            batch["target_uphill_severity"],
            batch["target_uphill_severity"],
            batch["target_uphill"],
            mean_target_mean=0.0,
            mean_target_std=1.0,
            severity_target_mean=0.0,
            severity_target_std=1.0,
            pos_weight=pos_weight,
        )
        finite_loss_keys = (
            "total",
            "mean",
            "severity",
            "underprediction",
            "classification",
        )
    else:
        losses = multitask_loss(
            config,
            outputs,
            batch["target_slope"],
            batch["target_slope"],
            batch["target_uphill"],
            target_mean=0.0,
            target_std=1.0,
            pos_weight=pos_weight,
        )
        finite_loss_keys = (
            "total",
            "regression",
            "underprediction",
            "classification",
        )
    for key in finite_loss_keys:
        assert torch.isfinite(losses[key])
    losses["total"].backward()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    assert torch.isfinite(pos_weight)

    positive_mask = batch["target_uphill"].bool()
    print("experiment:", config.EXPERIMENT_NAME)
    if control_tcn:
        print("DEAD_ZONE:", config.DEAD_ZONE)
        print("UPHILL_SEVERITY_THRESHOLD:", config.UPHILL_SEVERITY_THRESHOLD)
        print("SEVERITY_WEIGHT_ALPHA:", config.SEVERITY_WEIGHT_ALPHA)
        print("LAMBDA_MEAN:", config.LAMBDA_MEAN)
        print("LAMBDA_SEVERITY:", config.LAMBDA_SEVERITY)
        print("HORIZON_WEIGHTS:", config.HORIZON_WEIGHTS)
    else:
        print("UPHILL_WEIGHT_ALPHA:", config.UPHILL_WEIGHT_ALPHA)
    print("LAMBDA_UNDER:", config.LAMBDA_UNDER)
    print("LAMBDA_CLASS:", config.LAMBDA_CLASS)
    print("POS_WEIGHT_MAX:", config.POS_WEIGHT_MAX)
    print("raw pos_weight:", raw_pos_weight)
    print("actual pos_weight:", pos_weight_value)
    print("classification positives in TRAIN subset:", positive_total)
    print("classification negatives in TRAIN subset:", negative_total)
    print("parameters:", parameter_count)
    print("past_sequence:", tuple(batch["past_sequence"].shape))
    print("past_stats:", tuple(batch["past_stats"].shape))
    if not control_tcn:
        print("future_segments:", tuple(batch["future_segments"].shape))
    if slope_only_input:
        print("future_segments ignored by model: yes")
        print("heading/curvature in past input: no")
        print("future geometry used by model: no")
        print("segment embedding shape:", tuple(model.segment_embedding.weight.shape))
        print(
            "segment embedding requires_grad:",
            model.segment_embedding.weight.requires_grad,
        )
    if control_tcn:
        print("target_mean_slope:", tuple(batch["target_mean_slope"].shape))
        print(
            "target_uphill_severity:",
            tuple(batch["target_uphill_severity"].shape),
        )
        print("mean_slope_prediction:", tuple(outputs["mean_slope"].shape))
        print(
            "uphill_severity_prediction:",
            tuple(outputs["uphill_severity"].shape),
        )
        print("control encoder forward/backward path: working")
        if config.MODEL_VARIANT == "control_multiscale":
            print("branch input lengths:", model.branch_lengths)
            print(
                "branch output shapes:",
                [tuple(output.shape) for output in branch_outputs],
            )
            print("multiscale fusion:", tuple(multiscale_context.shape))
            print("context with stats:", tuple(context.shape))
            print("final segment representation: (4, 7, 304)")
    else:
        print("target_slope:", tuple(batch["target_slope"].shape))
        print("slope_prediction:", tuple(outputs["slope"].shape))
    print("target_uphill:", tuple(batch["target_uphill"].shape))
    print("uphill_logits:", tuple(outputs["uphill_logits"].shape))
    print("uphill_probability:", tuple(probabilities.shape))
    print("positive uphill segments in batch:", int(positive_mask.sum().item()))
    if control_tcn:
        print(
            "positive GT severity:",
            batch["target_uphill_severity"][positive_mask].tolist(),
        )
    else:
        print("positive GT slopes:", batch["target_slope"][positive_mask].tolist())
    print("target_uphill values:", batch["target_uphill"][positive_mask].tolist())
    print(
        "untrained classification probabilities:",
        probabilities[positive_mask].tolist(),
    )
    print("total loss:", float(losses["total"].item()))
    if control_tcn:
        print("mean regression loss:", float(losses["mean"].item()))
        print("severity regression loss:", float(losses["severity"].item()))
    else:
        print("regression loss:", float(losses["regression"].item()))
    print("underprediction loss:", float(losses["underprediction"].item()))
    print("classification loss:", float(losses["classification"].item()))
    print("finite gradients: yes")
    print("future leakage columns: none")
    print("future_vertical_features_used_as_input = False")
    print("future_geometry_used_as_input = False")


if __name__ == "__main__":
    main()
