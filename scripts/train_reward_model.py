"""Train a reward model from 0-5 star human ratings.

Run from the project root:

    python scripts/train_reward_model.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feedback.feedback_store import load_ratings
from src.models.reward_model import RewardModel
from src.utils import load_json


class RatingDataset(Dataset):
    """Dataset of chord progressions paired with human ratings."""

    def __init__(
        self,
        progressions: list[list[str]],
        ratings: list[float],
        stoi: dict[str, int],
        max_length: int,
    ):
        self.examples = []

        unknown = stoi["<UNK>"]

        for progression, rating in zip(progressions, ratings):
            encoded = [
                stoi.get(chord, unknown)
                for chord in progression[:max_length]
            ]

            if encoded:
                self.examples.append(
                    (
                        torch.tensor(encoded, dtype=torch.long),
                        torch.tensor(rating, dtype=torch.float32),
                    )
                )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        return self.examples[index]


def collate_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
    pad_index: int,
):
    max_length = max(len(sequence) for sequence, _ in batch)
    inputs = torch.full(
        (len(batch), max_length), pad_index, dtype=torch.long
    )
    ratings = torch.zeros(len(batch), dtype=torch.float32)

    for index, (sequence, rating) in enumerate(batch):
        inputs[index, : len(sequence)] = sequence
        ratings[index] = rating

    return inputs, ratings


def split_ratings(
    ratings_frame: pd.DataFrame,
    validation_fraction: float,
    seed: int,
):
    shuffled = ratings_frame.sample(
        frac=1.0,
        random_state=seed,
    ).reset_index(drop=True)

    validation_size = max(1, int(len(shuffled) * validation_fraction))
    validation = shuffled.iloc[:validation_size]
    train = shuffled.iloc[validation_size:]

    return train, validation


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the reward model from human ratings."
    )
    parser.add_argument(
        "--ratings-path",
        default="data/feedback/user_ratings.csv",
    )
    parser.add_argument(
        "--vocabulary-path",
        default="data/vocab/chord_vocabulary.json",
    )
    parser.add_argument(
        "--checkpoint-path",
        default="models/reward/reward_model.pt",
    )
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-length", type=int, default=16)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary = load_json(args.vocabulary_path)
    stoi = vocabulary["stoi"]
    itos = vocabulary["itos"]
    pad_index = stoi["<PAD>"]

    ratings_frame = load_ratings(args.ratings_path)

    if len(ratings_frame) < 5:
        raise ValueError(
            "At least five ratings are required to train the reward model."
        )

    train_frame, validation_frame = split_ratings(
        ratings_frame=ratings_frame,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )

    def extract_examples(frame: pd.DataFrame):
        progressions = [
            str(progression).strip().split()
            for progression in frame["progression"]
        ]
        ratings = frame["rating"].astype(float).tolist()
        return progressions, ratings

    train_progressions, train_ratings = extract_examples(train_frame)
    validation_progressions, validation_ratings = extract_examples(
        validation_frame
    )

    train_dataset = RatingDataset(
        progressions=train_progressions,
        ratings=train_ratings,
        stoi=stoi,
        max_length=args.max_length,
    )
    validation_dataset = RatingDataset(
        progressions=validation_progressions,
        ratings=validation_ratings,
        stoi=stoi,
        max_length=args.max_length,
    )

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

    model = RewardModel(
        vocab_size=len(itos),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        pad_index=pad_index,
    ).to(device)

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
    )

    checkpoint_path = Path(args.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_validation_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0

        for inputs, ratings in train_loader:
            inputs = inputs.to(device)
            ratings = ratings.to(device)

            optimizer.zero_grad()
            predictions = model(inputs).squeeze(-1)
            loss = criterion(predictions, ratings)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * len(ratings)

        train_loss /= max(len(train_dataset), 1)

        model.eval()
        validation_loss = 0.0

        with torch.no_grad():
            for inputs, ratings in validation_loader:
                inputs = inputs.to(device)
                ratings = ratings.to(device)

                predictions = model(inputs).squeeze(-1)
                loss = criterion(predictions, ratings)
                validation_loss += loss.item() * len(ratings)

        validation_loss /= max(len(validation_dataset), 1)

        print(
            f"Epoch {epoch:03d} | "
            f"train MSE: {train_loss:.4f} | "
            f"validation MSE: {validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocabulary_size": len(itos),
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

    print("Reward-model training complete.")


if __name__ == "__main__":
    main()
