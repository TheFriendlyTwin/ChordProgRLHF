"""Reward model trained on 0-5 star ratings of chord progressions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .baseline_generator import parse_progression

MAX_RATING = 5.0


@dataclass
class RewardNetworkConfig:
    vocab_size: int
    embedding_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 1
    dropout: float = 0.2
    pad_id: int = 0
    unk_id: int = 3
    max_length: int = 16


class ChordRewardModel(nn.Module):
    """Bidirectional GRU encoder with masked mean pooling and a scalar head."""

    def __init__(self, config: RewardNetworkConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.embedding_dim,
                                      padding_idx=config.pad_id)
        self.gru = nn.GRU(
            config.embedding_dim, config.hidden_dim, config.num_layers,
            batch_first=True, bidirectional=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(2 * config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Return unbounded logits, shape (batch,)."""
        lengths = lengths.clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            self.embedding(input_ids), lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True,
                                                  total_length=input_ids.size(1))
        mask = (torch.arange(input_ids.size(1), device=input_ids.device)[None, :]
                < lengths[:, None]).unsqueeze(-1)
        pooled = (out * mask).sum(1) / mask.sum(1)
        return self.head(pooled).squeeze(-1)

    @torch.no_grad()
    def predict_rating(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Predicted star rating on the 0-5 scale."""
        self.eval()
        return MAX_RATING * torch.sigmoid(self(input_ids, lengths))

    @torch.no_grad()
    def reward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Reward normalised to [0, 1] for use in PPO."""
        self.eval()
        return torch.sigmoid(self(input_ids, lengths))


def reward_model_loss(logits: torch.Tensor, ratings: torch.Tensor) -> torch.Tensor:
    """MSE between sigmoid(logits) and ratings rescaled from 0-5 to 0-1."""
    return F.mse_loss(torch.sigmoid(logits), ratings / MAX_RATING)


class RatingDataset(Dataset):
    """(progression, star rating) pairs; progressions contain chords only."""

    def __init__(self, progressions: Sequence[Any], ratings: Sequence[float],
                 chord_to_id: dict[str, int], config: RewardNetworkConfig) -> None:
        self.items: list[tuple[list[int], float]] = []
        for progression, rating in zip(progressions, ratings):
            chords = parse_progression(progression)[: config.max_length]
            if not chords or rating is None or np.isnan(float(rating)):
                continue
            rating = float(np.clip(rating, 0.0, MAX_RATING))
            self.items.append(([chord_to_id.get(c, config.unk_id) for c in chords], rating))

    @classmethod
    def from_dataframe(cls, df, chord_to_id: dict[str, int], config: RewardNetworkConfig,
                       progression_column: str = "progression",
                       rating_column: str = "rating") -> "RatingDataset":
        return cls(df[progression_column].tolist(), df[rating_column].tolist(),
                   chord_to_id, config)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        ids, rating = self.items[index]
        return torch.tensor(ids), torch.tensor(rating, dtype=torch.float32)


def collate_ratings(batch, pad_id: int):
    sequences, ratings = zip(*batch)
    lengths = torch.tensor([len(s) for s in sequences])
    padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=pad_id)
    return padded, lengths, torch.stack(ratings)


def batch_from_id_sequences(sequences: Sequence[Sequence[int]], pad_id: int,
                            max_length: int | None = None):
    """Pad generated chord-ID sequences (no special tokens) for reward scoring."""
    tensors = [torch.tensor(list(s)[:max_length] if max_length else list(s)) for s in sequences]
    lengths = torch.tensor([len(t) for t in tensors])
    return nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=pad_id), lengths


@torch.no_grad()
def evaluate_reward_model(model: ChordRewardModel, loader: DataLoader,
                          device: torch.device | str = "cpu") -> dict[str, float | None]:
    """MSE/MAE on the 0-5 scale plus Pearson and Spearman correlation."""
    import pandas as pd
    model.eval().to(device)
    predictions, targets = [], []
    for ids, lengths, ratings in loader:
        predictions.append(model.predict_rating(ids.to(device), lengths.to(device)).cpu())
        targets.append(ratings)
    predicted = torch.cat(predictions).numpy()
    actual = torch.cat(targets).numpy()

    def correlation(method: str) -> float | None:
        if len(actual) < 2 or np.std(actual) == 0 or np.std(predicted) == 0:
            return None
        return float(pd.Series(predicted).corr(pd.Series(actual), method=method))

    return {"mse": float(np.mean((predicted - actual) ** 2)),
            "mae": float(np.mean(np.abs(predicted - actual))),
            "pearson": correlation("pearson"), "spearman": correlation("spearman")}


def save_reward_model(model: ChordRewardModel, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.config), "state_dict": model.state_dict()}, path)
    return path


def load_reward_model(path: str | Path,
                      device: torch.device | str = "cpu") -> ChordRewardModel:
    checkpoint = torch.load(path, map_location=device)
    model = ChordRewardModel(RewardNetworkConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()
