import torch
from torch.utils.data import Dataset

from dataset import RouteWindowLoader
from normalization import normalize_sample

class RouteReconstructionDataset(Dataset):
    """
        before: Tensor shape (50, 8)
        after: Tensor shape (50, 8)
        target: Tensor shape (gap_size, 3)
        gap_size: int
        sample_id: str
    """

    def __init__(self, split: str):
        self.split = split
        self.loader = RouteWindowLoader(
            split=split
        )

        self.windows = self.loader.windows


    def __len__(self):
        return len(self.windows)


    def __getitem__(self, index: int):
    # Возвращает sample по индексу

        row = self.windows.iloc[index]
        sample_id = row["sample_id"]

        sample = self.loader.get_sample(
            sample_id
        )

        (x_before, x_after, y_gap, gap_size) = normalize_sample(sample)

        # NumPy -> PyTorch Tensor
        x_before = torch.from_numpy(x_before).float()
        x_after = torch.from_numpy(x_after).float()
        y_gap = torch.from_numpy(y_gap).float()

        return {
            "before": x_before,
            "after": x_after,
            "target": y_gap,
            "gap_size": gap_size,
            "sample_id": sample_id,
        }


# Проверка
if __name__ == "__main__":

    dataset = RouteReconstructionDataset(
        split="train"
    )

    print("=" * 70)
    print("PYTORCH DATASET TEST")
    print("=" * 70)

    print(
        "Dataset size:",
        len(dataset)
    )

    print()

    # Берём первый sample
    item = dataset[0]

    print(
        "sample_id:",
        item["sample_id"]
    )

    print(
        "gap_size:",
        item["gap_size"]
    )

    print()

    print("BEFORE")
    print(
        "shape:",
        item["before"].shape
    )
    print(
        "dtype:",
        item["before"].dtype
    )
    print(
        "device:",
        item["before"].device
    )

    print()

    print("AFTER")
    print(
        "shape:",
        item["after"].shape
    )
    print(
        "dtype:",
        item["after"].dtype
    )
    print(
        "device:",
        item["after"].device
    )

    print()

    print("TARGET")
    print(
        "shape:",
        item["target"].shape
    )
    print(
        "dtype:",
        item["target"].dtype
    )
    print(
        "device:",
        item["target"].device
    )

    print()

    print("FIRST 3 BEFORE ROWS")
    print(
        item["before"][:3]
    )

    print()

    print("FIRST 3 TARGET ROWS")
    print(
        item["target"][:3]
    )

    print()

    print("=" * 70)
    print("DONE")
    print("=" * 70)