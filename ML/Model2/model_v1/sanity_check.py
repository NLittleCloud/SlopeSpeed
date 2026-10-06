import torch
import sys

from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
MODEL2_DIR = CURRENT_DIR.parent
DATA_DIR = CURRENT_DIR / "data"
PROJECT_ROOT = MODEL2_DIR.parents[1]

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(DATA_DIR))
sys.path.append(str(CURRENT_DIR))

from ML.Model2.model_v1.data.torch_data import create_dataloader
from ML.Model2.model_v1.model import SlopeForecastGRU
from ML.Model2.model_v1.train import forecast_loss


def main():
    batch = next(iter(create_dataloader("train", batch_size=4, shuffle=False)))
    assert batch["past"].shape == (4, 50, 6)
    assert batch["future"].shape == (4, 70, 4)
    assert batch["target"].shape == (4, 70, 1)
    # FUTURE schema строго: heading_sin, heading_cos, curvature, relative_position.
    model = SlopeForecastGRU()
    prediction = model(batch["past"], batch["future"])
    loss = forecast_loss(prediction, batch["target"])
    loss.backward()
    assert prediction.shape == (4, 70, 1)
    assert torch.isfinite(loss)
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )
    print(
        "past",
        batch["past"].shape,
        "future",
        batch["future"].shape,
        "target",
        batch["target"].shape,
        "prediction",
        prediction.shape,
        "loss",
        loss.item(),
    )


if __name__ == "__main__":
    main()
