"""Train the supervised next-chord GRU baseline.

Run from the project root:

    python scripts/train_baseline.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.baseline_generator import BaselineGenerator
from src.utils import load_json


def build_sequences(
    dataframe: pd.DataFrame,
    progression_column: str = "progression",
) -> list[list[str]]:
    """Convert space-separated chord strings into token sequences."""
    sequences = []

    for progression in dataframe[progression_column].dropna():
        chords = str(progression).strip().split()
        if len(chords) >= 2:
            sequences.append(chords)

    return sequences


def encode_sequence(
    chords: list[str],
    stoi: dict[str, int],
    max_length: int,
) -> list[int]:
    """Encode a chord sequence and append an END token."""
    unknown = stoi["<UNK>"]
    encoded = [stoi.get(chord, unknown) for chord in chords[: max_length - 1]]
    encoded.append(stoi["<END>"])
    return encoded


class ChordDataset(torch.utils.data.Dataset):
    """Next-chord prediction dataset for teacher-forced GRU training."""

    def __init__(self, encoded_sequences: list[list[int]]):
        self.sequences = encoded_sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sequence = self.sequences[index]
        inputs = torch.tensor(sequence[:-1], dtype=torch.long)
        targets = torch.tensor(sequence[1:], dtype=torch.long)
        return inputs, targets


def collate_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
    pad_index: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length sequences to the longest sequence in the batch."""
    max_length = max(len(inputs) for inputs, _ in batch)

    inputs = torch.full((len(batch), max_length), pad_index, dtype=torch.long)
    targets = torch.full((len(batch), max_length), pad_index, dtype=torch.long)
    lengths = torch.tensor([len(inputs) for inputs, _ in batch], dtype=torch.long)

    for index, (sequence_inputs, sequence_targets) in enumerate(batch):
        inputs[index, : len(sequence_inputs)] = sequence_inputs
        targets[index, : len(sequence_targets)] = sequence_targets

    return inputs, targets, lengths


def train_one_epoch(
    model: BaselineGenerator,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
    pad_index: int,
) -> float:
    """Train for one epoch and return the mean loss."""
    model.train()
    total_loss = 0.0
    total_tokens = 0

    for inputs, targets, lengths in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        lengths = lengths.to(device)

        optimizer.zero_grad()
        logits = model(inputs)

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        mask = targets != pad_index
        total_loss += loss.item() * mask.sum().item()
        total_tokens += mask.sum().item()

    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def evaluate(
    model: BaselineGenerator,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    pad_index: int,
) -> float:
    """Evaluate the model and return the mean loss."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for inputs, targets, lengths in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        lengths = lengths.to(device)

        logits = model(inputs)
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )

        mask = targets != pad_index
        total_loss += loss.item() * mask.sum().item()
        total_tokens += mask.sum().item()

    return total_loss / max(total_tokens, 1)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the supervised next-chord GRU baseline."
    )
    parser.add_argument(
        "--train-path",
        default="data/processed/train.csv",
    )
    parser.add_argument(
        "--validation-path",
        default="data/processed/validation.csv",
    )
    parser.add_argument(
        "--vocabulary-path",
        default="data/vocab/chord_vocabulary.json",
    )
    parser.add_argument(
        "--checkpoint-path",
        default="models/baseline/baseline_model.pt",
    )
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-length", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary = load_json(args.vocabulary_path)
    stoi = vocabulary["stoi"]
    itos = vocabulary["itos"]
    vocab_size = len(itos)
    pad_index = stoi["<PAD>"]

    train_frame = pd.read_csv(args.train_path)
    validation_frame = pd.read_csv(args.validation_path)

    train_sequences = build_sequences(train_frame)
    validation_sequences = build_sequences(validation_frame)

    if not train_sequences:
        raise ValueError("No valid training progressions were found.")

    train_encoded = [
        encode_sequence(sequence, stoi, args.max_length)
        for sequence in train_sequences
    ]
    validation_encoded = [
        encode_sequence(sequence, stoi, args.max_length)
        for sequence in validation_sequences
    ]

    train_dataset = ChordDataset(train_encoded)
    validation_dataset = ChordDataset(validation_encoded)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_batch(batch, pad_index),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_batch(batch, pad_index),
    )

    model = BaselineGenerator(
        vocab_size=vocab_size,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        pad_index=pad_index,
    ).to(device)

    criterion = torch.nn.CrossEntropyLoss(ignore_index=pad_index)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
    )

    checkpoint_path = Path(args.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_validation_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            pad_index=pad_index,
        )
        validation_loss = evaluate(
            model=model,
            loader=validation_loader,
            criterion=criterion,
            device=device,
            pad_index=pad_index,
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train loss: {train_loss:.4f} | "
            f"validation loss: {validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocabulary_size": vocab_size,
                    "configuration": {
                        "embedding_dim": args.embedding_dim,
                        "hidden_dim": args.hidden_dim,
                        "num_layers": args.num_layers,
                        "dropout": args.dropout,
                        "pad_index": pad_index,
                    },
                },
                checkpoint_path,
            )
            print(f"Saved improved checkpoint to {checkpoint_path}")

    print("Baseline training complete.")


if __name__ == "__main__":
    main()
