"""Split the Chordonomicon dataset by main_genre."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def split_by_genre(
    df: pd.DataFrame,
    genre_column: str = "main_genre",
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the dataset by main_genre to prevent genre leakage.

    Each genre is assigned exclusively to one of the training, validation,
    or test splits. This prevents progressions from the same genre from
    appearing in more than one split.
    """
    if genre_column not in df.columns:
        raise KeyError(f"Column '{genre_column}' was not found in the DataFrame.")

    if train_ratio + validation_ratio >= 1.0:
        raise ValueError(
            "train_ratio + validation_ratio must be less than 1.0."
        )

    genres = df[genre_column].dropna().unique().tolist()
    rng = np.random.default_rng(random_state)
    rng.shuffle(genres)

    n_genres = len(genres)
    n_train = max(1, int(n_genres * train_ratio))
    n_validation = max(1, int(n_genres * validation_ratio))

    train_genres = set(genres[:n_train])
    validation_genres = set(genres[n_train:n_train + n_validation])
    test_genres = set(genres[n_train + n_validation:])

    train_df = df[df[genre_column].isin(train_genres)].copy()
    validation_df = df[df[genre_column].isin(validation_genres)].copy()
    test_df = df[df[genre_column].isin(test_genres)].copy()

    return train_df, validation_df, test_df


def save_splits(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path = "data/processed",
) -> dict[str, Path]:
    """Save the train, validation, and test splits as CSV files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "train": output_dir / "train.csv",
        "validation": output_dir / "validation.csv",
        "test": output_dir / "test.csv",
    }

    train_df.to_csv(paths["train"], index=False)
    validation_df.to_csv(paths["validation"], index=False)
    test_df.to_csv(paths["test"], index=False)

    return paths
