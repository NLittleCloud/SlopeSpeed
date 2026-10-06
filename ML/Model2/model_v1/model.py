import torch
from torch import nn


class SlopeForecastGRU(nn.Module):
    def __init__(
        self,
        past_input_size=6,
        future_input_size=4,
        past_hidden_size=128,
        future_hidden_size=64,
        dropout=0.10,
    ):
        super().__init__()
        self.past_encoder = nn.GRU(past_input_size, past_hidden_size, batch_first=True)
        self.future_encoder = nn.GRU(
            future_input_size, future_hidden_size, batch_first=True
        )
        self.predictor = nn.Sequential(
            nn.Linear(past_hidden_size + future_hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, past, future):
        _, hidden = self.past_encoder(past)
        future_states, _ = self.future_encoder(future)
        context = hidden[-1].unsqueeze(1).expand(-1, future.size(1), -1)
        return self.predictor(torch.cat([context, future_states], dim=-1))
