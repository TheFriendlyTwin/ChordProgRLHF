"""Supervised next-chord baseline (GRU language model) for chord progressions."""

from __future__ import annotations

import ast
import json
import math
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

NEG_INF = -1e9


@dataclass
class ChordModelConfig:
    """Architecture and token configuration shared by baseline and policy."""

    vocab_size: int
    embedding_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.2
    pad_id: int = 0
    start_id: int = 1
    end_id: int = 2
    unk_id: int = 3
    max_length: int = 16

    @classmethod
    def from_vocabulary(cls, chord_to_id: dict[str, int], **kwargs: Any) -> "ChordModelConfig":
        """Create a config from a chord_to_id mapping containing the special tokens."""
        return cls(
            vocab_size=max(chord_to_id.values()) + 1,
            pad_id=chord_to_id["<PAD>"],
            start_id=chord_to_id["<START>"],
            end_id=chord_to_id["<END>"],
            unk_id=chord_to_id["<UNK>"],
            **kwargs,
        )


def mask_logits(logits: torch.Tensor, start_step: int, min_length: int,
                config: ChordModelConfig) -> torch.Tensor:
    """Forbid special tokens as chords and forbid <END> before min_length chords.

    ``logits`` has shape (batch, time, vocab); the first time index corresponds
    to generation step ``start_step``.
    """
    logits = logits.clone()
    logits[..., [config.pad_id, config.start_id, config.unk_id]] = NEG_INF
    steps = start_step + torch.arange(logits.size(1), device=logits.device)
    too_early = steps < min_length
    if too_early.any():
        logits[:, too_early, config.end_id] = NEG_INF
    return logits


class BaselineChordGenerator(nn.Module):
    """Autoregressive GRU predicting the next chord token."""

    def __init__(self, config: ChordModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.embedding_dim,
                                      padding_idx=config.pad_id)
        self.gru = nn.GRU(
            config.embedding_dim, config.hidden_dim, config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.output = nn.Linear(config.hidden_dim, config.vocab_size)

    def features(self, input_ids: torch.Tensor, hidden: torch.Tensor | None = None):
        out, hidden = self.gru(self.dropout(self.embedding(input_ids)), hidden)
        return self.dropout(out), hidden

    def forward(self, input_ids: torch.Tensor, hidden: torch.Tensor | None = None):
        out, hidden = self.features(input_ids, hidden)
        return self.output(out), hidden

    @torch.no_grad()
    def generate(self, num_sequences: int = 1, max_length: int | None = None,
                 min_length: int = 4, temperature: float = 1.0,
                 top_k: int | None = None) -> list[list[int]]:
        """Sample chord-ID progressions (special tokens excluded)."""
        self.eval()
        cfg = self.config
        device = next(self.parameters()).device
        max_length = max_length or cfg.max_length
        current = torch.full((num_sequences,), cfg.start_id, device=device)
        finished = torch.zeros(num_sequences, dtype=torch.bool, device=device)
        hidden = None
        results: list[list[int]] = [[] for _ in range(num_sequences)]

        for step in range(max_length):
            logits, hidden = self(current.unsqueeze(1), hidden)
            logits = mask_logits(logits, step, min_length, cfg)[:, -1] / max(temperature, 1e-6)
            if top_k is not None and top_k < logits.size(-1):
                kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, NEG_INF)
            action = torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(1)
            for i in range(num_sequences):
                if finished[i]:
                    continue
                if action[i].item() == cfg.end_id:
                    finished[i] = True
                else:
                    results[i].append(int(action[i].item()))
            current = action
            if finished.all():
                break
        return results


def decode_ids(ids: Sequence[int], id_to_chord: dict[int, str]) -> list[str]:
    """Convert chord IDs to chord labels."""
    return [id_to_chord[int(i)] for i in ids]


def parse_progression(value: Any) -> list[str]:
    """Parse a progression stored as a list, a stringified list, or a spaced string."""
    if isinstance(value, (list, tuple)):
        return [str(c) for c in value]
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                return [str(c) for c in ast.literal_eval(text)]
            except (ValueError, SyntaxError):
                pass
        return text.split()
    return []


class ProgressionSequenceDataset(Dataset):
    """Full-sequence next-token dataset: input = [START]+chords, target = chords+[END]."""

    def __init__(self, progressions: Sequence[Any], chord_to_id: dict[str, int],
                 config: ChordModelConfig) -> None:
        self.config = config
        self.items: list[tuple[list[int], list[int]]] = []
        for progression in progressions:
            chords = parse_progression(progression)[: config.max_length]
            if not chords:
                continue
            ids = [chord_to_id.get(c, config.unk_id) for c in chords]
            full = [config.start_id] + ids + [config.end_id]
            self.items.append((full[:-1], full[1:]))

    @classmethod
    def from_csv(cls, path: str | Path, chord_to_id: dict[str, int],
                 config: ChordModelConfig,
                 column: str = "chord_sequence_without_bass") -> "ProgressionSequenceDataset":
        import pandas as pd
        return cls(pd.read_csv(path)[column].tolist(), chord_to_id, config)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        inputs, targets = self.items[index]
        return torch.tensor(inputs), torch.tensor(targets)


def collate_sequences(batch, pad_id: int):
    """Pad inputs and targets (targets padded with pad_id, ignored by the loss)."""
    inputs, targets = zip(*batch)
    return (
        nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=pad_id),
        nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=pad_id),
    )


def make_loader(dataset: Dataset, config: ChordModelConfig, batch_size: int = 64,
                shuffle: bool = False) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=partial(collate_sequences, pad_id=config.pad_id))


@torch.no_grad()
def evaluate_loss(model: BaselineChordGenerator, loader: DataLoader,
                  device: torch.device | str | None = None) -> dict[str, float]:
    """Token-level loss, perplexity and next-chord accuracy."""
    device = device or next(model.parameters()).device
    model.eval()
    pad = model.config.pad_id
    total_loss, total_correct, total_tokens = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        logits, _ = model(inputs)
        total_loss += F.cross_entropy(logits.transpose(1, 2), targets,
                                      ignore_index=pad, reduction="sum").item()
        valid = targets != pad
        total_correct += ((logits.argmax(-1) == targets) & valid).sum().item()
        total_tokens += valid.sum().item()
    loss = total_loss / max(total_tokens, 1)
    return {"loss": loss, "perplexity": math.exp(min(loss, 50)),
            "accuracy": total_correct / max(total_tokens, 1)}


def save_baseline(model: BaselineChordGenerator, path: str | Path,
                  extra: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.config), "state_dict": model.state_dict(),
                "extra": extra or {}}, path)
    return path


def load_baseline(path: str | Path,
                  device: torch.device | str = "cpu") -> BaselineChordGenerator:
    checkpoint = torch.load(path, map_location=device)
    model = BaselineChordGenerator(ChordModelConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def train_baseline(model: BaselineChordGenerator, train_loader: DataLoader,
                   val_loader: DataLoader | None = None, epochs: int = 20,
                   learning_rate: float = 1e-3, device: torch.device | str = "cpu",
                   checkpoint_path: str | Path | None = None,
                   history_path: str | Path | None = None,
                   grad_clip: float = 1.0, patience: int | None = 5) -> list[dict]:
    """Train with teacher forcing; keep the best checkpoint by validation loss."""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    pad = model.config.pad_id
    history: list[dict] = []
    best, stale = float("inf"), 0

    for epoch in range(1, epochs + 1):
        model.train()
        running, tokens = 0.0, 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits, _ = model(inputs)
            loss = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=pad)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            n = (targets != pad).sum().item()
            running += loss.item() * n
            tokens += n

        record = {"epoch": epoch, "train_loss": running / max(tokens, 1)}
        if val_loader is not None:
            val = evaluate_loss(model, val_loader, device)
            record.update({f"val_{k}": v for k, v in val.items()})
        history.append(record)

        score = record.get("val_loss", record["train_loss"])
        if score < best:
            best, stale = score, 0
            if checkpoint_path:
                save_baseline(model, checkpoint_path, extra={"best_epoch": epoch})
        else:
            stale += 1
            if patience and stale >= patience:
                break

    if history_path:
        Path(history_path).parent.mkdir(parents=True, exist_ok=True)
        Path(history_path).write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history
