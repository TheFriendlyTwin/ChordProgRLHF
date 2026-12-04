"""Train the reward model from collected 0-5 star ratings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader, random_split

from src.models.reward_model import (
    ChordRewardModel,
    RatingDataset,
    RewardNetworkConfig,
    collate_ratings,
    evaluate_reward_model,
    reward_model_loss,
    save_reward_model,
)
from .feedback_store import load_ratings


def _load_chord_to_id(vocabulary_path: str | Path) -> dict[str, int]:
    data = json.loads(Path(vocabulary_path).read_text(encoding="utf-8"))
    mapping = data.get("chord_to_id", data)
    return {str(k): int(v) for k, v in mapping.items()}


def train_reward_model_from_feedback(
    ratings_csv: str | Path = "data/feedback/user_ratings.csv",
    vocabulary_path: str | Path = "data/vocab/chord_vocabulary.json",
    checkpoint_path: str | Path = "models/reward_model/reward_model.pt",
    history_path: str | Path = "models/reward_model/training_history.json",
    embedding_dim: int = 128,
    hidden_dim: int = 128,
    num_layers: int = 1,
    dropout: float = 0.2,
    batch_size: int = 32,
    learning_rate: float = 0.0005,
    epochs: int = 20,
    max_sequence_length: int = 16,
    validation_fraction: float = 0.2,
    device: str | torch.device = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Train the reward model and return its history and validation metrics.

    Requires at least two valid ratings. The best checkpoint by validation MSE
    is saved to ``checkpoint_path``.
    """
    torch.manual_seed(seed)
    device = torch.device(device)
    chord_to_id = _load_chord_to_id(vocabulary_path)
    ratings = load_ratings(ratings_csv)

    if len(ratings) < 2:
        raise ValueError("At least two valid ratings are required.")

    config = RewardNetworkConfig(
        vocab_size=max(chord_to_id.values()) + 1,
        embedding_dim=embedding_dim, hidden_dim=hidden_dim,
        num_layers=num_layers, dropout=dropout,
        pad_id=chord_to_id["<PAD>"], unk_id=chord_to_id["<UNK>"],
        max_length=max_sequence_length,
    )
    dataset = RatingDataset.from_dataframe(ratings, chord_to_id, config)
    if len(dataset) < 2:
        raise ValueError("Fewer than two valid rated progressions were found.")

    val_size = max(1, int(len(dataset) * validation_fraction))
    train_size = len(dataset) - val_size
    if train_size < 1:
        raise ValueError("Not enough ratings for both training and validation.")
    train_set, val_set = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(seed))

    loader = lambda d, shuffle: DataLoader(
        d, batch_size=batch_size, shuffle=shuffle,
        collate_fn=lambda b: collate_ratings(b, config.pad_id))
    train_loader, val_loader = loader(train_set, True), loader(val_set, False)

    model = ChordRewardModel(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history: list[dict[str, Any]] = []
    best_mse, best_epoch = float("inf"), 0

    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for ids, lengths, ratings_tensor in train_loader:
            ids, lengths, ratings_tensor = (
                ids.to(device), lengths.to(device), ratings_tensor.to(device))
            loss = reward_model_loss(model(ids, lengths), ratings_tensor)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(ratings_tensor)
            count += len(ratings_tensor)
        metrics = evaluate_reward_model(model, val_loader, device)
        record = {"epoch": epoch, "train_loss": total / max(count, 1),
                  **{f"validation_{k}": v for k, v in metrics.items()}}
        history.append(record)
        if metrics["mse"] < best_mse:
            best_mse, best_epoch = metrics["mse"], epoch
            save_reward_model(model, checkpoint_path)

    checkpoint_path = Path(checkpoint_path)
    history_path = Path(history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False),
                            encoding="utf-8")
    return {"checkpoint_path": str(checkpoint_path), "history": history,
            "best_epoch": best_epoch, "best_validation_mse": best_mse}
