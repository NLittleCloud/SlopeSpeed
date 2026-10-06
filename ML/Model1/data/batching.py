import torch
from torch.utils.data import DataLoader

from torch_data import RouteReconstructionDataset

def collate_route_batch(batch):
    """
    в один batch
    before: (batch_size, 50, 8)
    after: (batch_size, 50, 8)
    target:(batch_size, max_gap_size, 3)

    mask:(batch_size, max_gap_size)
    gap_size:(batch_size,)
    sample_id:список строк
    """

    # BEFORE и AFTER = длины
    before = torch.stack([item["before"] for item in batch])
    after = torch.stack([item["after"]for item in batch])

    # Размеры GAP
    gap_sizes = torch.tensor([
        item["gap_size"]
        for item in batch
    ], dtype=torch.long)

    max_gap_size = int( gap_sizes.max().item())
    batch_size = len(batch)

    # Создаём target с padding
    target = torch.zeros(
        batch_size,
        max_gap_size,
        3,
        dtype=torch.float32,
    )

    # Mask:
    # True  = настоящая точка GAP
    # False = padding
    mask = torch.zeros(
        batch_size,
        max_gap_size,
        dtype=torch.bool,
    )

    # Заполняем настоящими target
    for i, item in enumerate(batch):
        current_target = item["target"]
        current_gap_size = item["gap_size"]

        target[i,:current_gap_size,:] = current_target
        mask[i,:current_gap_size] = True

    # sample_id оставляем обычным списком
    sample_ids = [
        item["sample_id"]
        for item in batch
    ]

    return {
        "before": before,
        "after": after,
        "target": target,
        "mask": mask,
        "gap_size": gap_sizes,
        "sample_id": sample_ids,
    }


def create_dataloader(
    split: str,
    batch_size: int = 16,
    shuffle: bool = False,
):
    dataset = RouteReconstructionDataset(split=split)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_route_batch,
    )

    return loader


if __name__ == "__main__":
    loader = create_dataloader(
        split="train",
        batch_size=4,
        shuffle=False,
    )

    batch = next(iter(loader))

    print("=" * 70)
    print("DATALOADER TEST")
    print("=" * 70)

    print()

    print("BEFORE")
    print(
        "shape:",
        batch["before"].shape
    )

    print()

    print("AFTER")
    print(
        "shape:",
        batch["after"].shape
    )

    print()

    print("TARGET")
    print(
        "shape:",
        batch["target"].shape
    )

    print()

    print("MASK")
    print(
        "shape:",
        batch["mask"].shape
    )

    print()

    print("GAP SIZES")
    print(
        batch["gap_size"]
    )

    print()

    print("SAMPLE IDS")
    print(
        batch["sample_id"]
    )

    print()

    print("MASK")
    print(
        batch["mask"]
    )

    print()

    print("=" * 70)
    print("DONE")
    print("=" * 70)