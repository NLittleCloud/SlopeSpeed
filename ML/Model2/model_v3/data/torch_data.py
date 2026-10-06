"""PyTorch adapters for Model2 v3."""

import torch
from torch.utils.data import DataLoader, Dataset

from ML.Model2.model_v3.data.dataset import SlopeMultitaskForecastDataset


class TorchSlopeMultitaskForecastDataset(Dataset):
    def __init__(self, split, normalize=True, feature_mode="full"):
        self.base = SlopeMultitaskForecastDataset(
            split=split,
            normalize=normalize,
            feature_mode=feature_mode,
        )

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = self.base[index]
        result = {
            **item,
            "past_sequence": torch.from_numpy(item["past_sequence"]),
            "past_stats": torch.from_numpy(item["past_stats"]),
            "target_uphill": torch.from_numpy(item["target_uphill"]),
        }
        if "target_mean_slope" in item:
            result["target_mean_slope"] = torch.from_numpy(item["target_mean_slope"])
            result["target_uphill_severity"] = torch.from_numpy(
                item["target_uphill_severity"]
            )
        else:
            result["future_segments"] = torch.from_numpy(item["future_segments"])
            result["target_slope"] = torch.from_numpy(item["target_slope"])
        return result


def create_dataloader(
    split,
    batch_size=64,
    shuffle=False,
    num_workers=0,
    normalize=True,
    feature_mode="full",
):
    return DataLoader(
        TorchSlopeMultitaskForecastDataset(
            split=split,
            normalize=normalize,
            feature_mode=feature_mode,
        ),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
