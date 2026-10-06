"""Multitask Model2 v3 architecture."""

from torch import nn
import torch


class SlopeUphillMultitaskGRU(nn.Module):
    def __init__(
        self,
        past_input_size=6,
        past_stats_size=10,
        future_segment_input_size=6,
        past_hidden_size=128,
        future_hidden_size=64,
        stats_hidden_size=32,
        regression_hidden_1=128,
        regression_hidden_2=64,
        classification_hidden=64,
        dropout=0.10,
    ):
        super().__init__()
        self.past_encoder = nn.GRU(
            input_size=past_input_size,
            hidden_size=past_hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.stats_encoder = nn.Sequential(
            nn.Linear(past_stats_size, stats_hidden_size),
            nn.ReLU(),
        )
        self.future_encoder = nn.GRU(
            input_size=future_segment_input_size,
            hidden_size=future_hidden_size,
            num_layers=1,
            batch_first=True,
        )

        fusion_size = past_hidden_size + stats_hidden_size + future_hidden_size
        self.regression_head = nn.Sequential(
            nn.Linear(fusion_size, regression_hidden_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(regression_hidden_1, regression_hidden_2),
            nn.ReLU(),
            nn.Linear(regression_hidden_2, 1),
        )
        self.classification_head = nn.Sequential(
            nn.Linear(fusion_size, classification_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classification_hidden, 1),
        )

    def forward(self, past_sequence, past_stats, future_segments):
        _, past_hidden = self.past_encoder(past_sequence)
        past_context = past_hidden[-1]
        stats_context = self.stats_encoder(past_stats)
        future_states, _ = self.future_encoder(future_segments)

        segment_count = future_states.size(1)
        static_context = torch.cat([past_context, stats_context], dim=-1)
        static_context = static_context.unsqueeze(1).expand(-1, segment_count, -1)
        shared = torch.cat([static_context, future_states], dim=-1)
        return {
            "slope": self.regression_head(shared),
            "uphill_logits": self.classification_head(shared),
        }


class SlopeOnlyForecastMultiTask(nn.Module):
    """Ablation model using only the known vertical profile.

    The optional ``future_segments`` argument is intentionally ignored. A
    learnable embedding identifies each of the seven forecast horizons.
    """

    def __init__(
        self,
        past_input_size=3,
        past_stats_size=10,
        past_hidden_size=128,
        stats_hidden_size=32,
        num_segments=7,
        segment_embedding_dim=16,
        regression_hidden_1=128,
        regression_hidden_2=64,
        classification_hidden=64,
        dropout=0.10,
    ):
        super().__init__()
        self.num_segments = num_segments
        self.segment_embedding_dim = segment_embedding_dim
        self.past_encoder = nn.GRU(
            input_size=past_input_size,
            hidden_size=past_hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.stats_encoder = nn.Sequential(
            nn.Linear(past_stats_size, stats_hidden_size),
            nn.ReLU(),
        )
        self.segment_embedding = nn.Embedding(
            num_embeddings=num_segments,
            embedding_dim=segment_embedding_dim,
        )

        fusion_size = past_hidden_size + stats_hidden_size + segment_embedding_dim
        self.regression_head = nn.Sequential(
            nn.Linear(fusion_size, regression_hidden_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(regression_hidden_1, regression_hidden_2),
            nn.ReLU(),
            nn.Linear(regression_hidden_2, 1),
        )
        self.classification_head = nn.Sequential(
            nn.Linear(fusion_size, classification_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classification_hidden, 1),
        )

    def forward(self, past_sequence, past_stats, future_segments=None):
        del future_segments
        _, past_hidden = self.past_encoder(past_sequence)
        past_context = past_hidden[-1]
        stats_context = self.stats_encoder(past_stats)
        shared_context = torch.cat([past_context, stats_context], dim=-1)
        shared_context = shared_context.unsqueeze(1).expand(-1, self.num_segments, -1)

        segment_ids = torch.arange(
            self.num_segments,
            device=past_sequence.device,
        )
        embeddings = self.segment_embedding(segment_ids)
        embeddings = embeddings.unsqueeze(0).expand(past_sequence.size(0), -1, -1)
        shared = torch.cat([shared_context, embeddings], dim=-1)
        return {
            "slope": self.regression_head(shared),
            "uphill_logits": self.classification_head(shared),
        }


class ResidualTCNBlock(nn.Module):
    """Length-preserving residual temporal-convolution block."""

    def __init__(self, input_channels, output_channels, dilation, dropout):
        super().__init__()
        padding = dilation
        self.conv1 = nn.Conv1d(
            input_channels,
            output_channels,
            kernel_size=3,
            dilation=dilation,
            padding=padding,
        )
        self.conv2 = nn.Conv1d(
            output_channels,
            output_channels,
            kernel_size=3,
            dilation=dilation,
            padding=padding,
        )
        self.dropout = nn.Dropout(dropout)
        self.residual = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv1d(input_channels, output_channels, kernel_size=1)
        )
        self.activation = nn.ReLU()

    def forward(self, values):
        residual = self.residual(values)
        values = self.dropout(self.activation(self.conv1(values)))
        values = self.conv2(values)
        return self.activation(values + residual)


class ControlAwareTCNMultiTask(nn.Module):
    """Control-oriented TCN using only the past vertical profile."""

    def __init__(
        self,
        past_input_size=3,
        past_stats_size=10,
        stats_hidden_size=32,
        num_segments=7,
        segment_embedding_dim=16,
        dropout=0.10,
    ):
        super().__init__()
        self.num_segments = num_segments
        self.tcn = nn.Sequential(
            ResidualTCNBlock(past_input_size, 64, dilation=1, dropout=dropout),
            ResidualTCNBlock(64, 96, dilation=2, dropout=dropout),
            ResidualTCNBlock(96, 128, dilation=4, dropout=dropout),
            ResidualTCNBlock(128, 128, dilation=8, dropout=dropout),
        )
        self.stats_encoder = nn.Sequential(
            nn.Linear(past_stats_size, stats_hidden_size),
            nn.ReLU(),
        )
        self.segment_embedding = nn.Embedding(num_segments, segment_embedding_dim)

        fusion_size = 128 + 128 + stats_hidden_size + segment_embedding_dim
        self.mean_slope_head = nn.Sequential(
            nn.Linear(fusion_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.uphill_severity_head = nn.Sequential(
            nn.Linear(fusion_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.classification_head = nn.Sequential(
            nn.Linear(fusion_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, past_sequence, past_stats, future_segments=None):
        del future_segments
        features = self.tcn(past_sequence.transpose(1, 2))
        global_context = features.mean(dim=-1)
        last_context = features[:, :, -1]
        stats_context = self.stats_encoder(past_stats)
        context = torch.cat([global_context, last_context, stats_context], dim=-1)
        context = context.unsqueeze(1).expand(-1, self.num_segments, -1)

        segment_ids = torch.arange(self.num_segments, device=past_sequence.device)
        embeddings = self.segment_embedding(segment_ids)
        embeddings = embeddings.unsqueeze(0).expand(past_sequence.size(0), -1, -1)
        shared = torch.cat([context, embeddings], dim=-1)
        return {
            "mean_slope": self.mean_slope_head(shared),
            "uphill_severity": self.uphill_severity_head(shared),
            "uphill_logits": self.classification_head(shared),
        }


class MultiScaleCNNBranch(nn.Module):
    """One vertical-profile scale ending in a 64-value representation."""

    def __init__(self, input_channels=3, dropout=0.10):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, values):
        return self.encoder(values.transpose(1, 2)).squeeze(-1)


class ControlAwareMultiScaleCNN(nn.Module):
    """Control model encoding the last 50, 100, 200 and 500 metres separately."""

    branch_lengths = (5, 10, 20, 50)

    def __init__(
        self,
        past_input_size=3,
        past_stats_size=10,
        stats_hidden_size=32,
        num_segments=7,
        segment_embedding_dim=16,
        dropout=0.10,
    ):
        super().__init__()
        self.num_segments = num_segments
        self.branches = nn.ModuleList(
            [MultiScaleCNNBranch(past_input_size, dropout) for _ in self.branch_lengths]
        )
        self.stats_encoder = nn.Sequential(
            nn.Linear(past_stats_size, stats_hidden_size),
            nn.ReLU(),
        )
        self.segment_embedding = nn.Embedding(num_segments, segment_embedding_dim)

        fusion_size = 64 * len(self.branch_lengths) + stats_hidden_size
        segment_size = fusion_size + segment_embedding_dim
        self.mean_slope_head = nn.Sequential(
            nn.Linear(segment_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.uphill_severity_head = nn.Sequential(
            nn.Linear(segment_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.classification_head = nn.Sequential(
            nn.Linear(segment_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def encode(self, past_sequence, past_stats):
        branch_outputs = [
            branch(past_sequence[:, -length:, :])
            for branch, length in zip(self.branches, self.branch_lengths)
        ]
        multiscale_context = torch.cat(branch_outputs, dim=-1)
        stats_context = self.stats_encoder(past_stats)
        context = torch.cat([multiscale_context, stats_context], dim=-1)
        return branch_outputs, multiscale_context, context

    def forward(self, past_sequence, past_stats, future_segments=None):
        del future_segments
        _, _, context = self.encode(past_sequence, past_stats)
        context = context.unsqueeze(1).expand(-1, self.num_segments, -1)
        segment_ids = torch.arange(self.num_segments, device=past_sequence.device)
        embeddings = self.segment_embedding(segment_ids)
        embeddings = embeddings.unsqueeze(0).expand(past_sequence.size(0), -1, -1)
        shared = torch.cat([context, embeddings], dim=-1)
        return {
            "mean_slope": self.mean_slope_head(shared),
            "uphill_severity": self.uphill_severity_head(shared),
            "uphill_logits": self.classification_head(shared),
        }
