import torch
from torch.utils.data import DataLoader, Dataset
from ML.Model2.model_v1.data.dataset import SlopeForecastDataset


class TorchSlopeForecastDataset(Dataset):
    def __init__(self, split, normalize=True):
        self.base = SlopeForecastDataset(split, normalize)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = self.base[index]
        return {
            **item,
            "past": torch.from_numpy(item["past"]),
            "future": torch.from_numpy(item["future"]),
            "target": torch.from_numpy(item["target"]),
        }


def create_dataloader(split, batch_size=64, shuffle=False, num_workers=0):
    return DataLoader(
        TorchSlopeForecastDataset(split),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
