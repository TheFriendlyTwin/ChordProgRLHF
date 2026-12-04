"""Load the Chordonomicon dataset and perform initial validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "chord_sequence",
    "main_genre",
]


def load_chordonomicon(
    path: str | Path,
    chord_column: str = "chord_sequence",
    genre_column: str = "main_genre",
) -> pd.DataFrame:
    """Load a Chordonomicon CSV file and validate required columns.

    Parameters
    ----------
    path:
        Path to the Chordonomicon CSV file.
    chord_column:
        Name of the column containing the chord-progression string.
    genre_column:
        Name of the column containing the main genre label.

    Returns
    -------
    pd.DataFrame
        Loaded Chordonomicon dataset.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)

    for column in [chord_column, genre_column]:
        if column not in df.columns:
            raise KeyError(
                f"Required column '{column}' was not found. "
                f"Available columns: {list(df.columns)}"
            )

    return df


def summarise_dataset(
    df: pd.DataFrame,
    chord_column: str = "chord_sequence",
    genre_column: str = "main_genre",
) -> dict:
    """Create a basic summary of the loaded Chordonomicon dataset."""
    progression_lengths = (
        df[chord_column]
        .astype(str)
        .str.split()
        .apply(len)
    )

    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_missing_chord_sequences": int(df[chord_column].isna().sum()),
        "n_missing_genres": int(df[genre_column].isna().sum()),
        "n_unique_genres": int(df[genre_column].nunique(dropna=True)),
        "min_progression_length": int(progression_lengths.min()),
        "max_progression_length": int(progression_lengths.max()),
        "mean_progression_length": float(progression_lengths.mean()),
        "genre_counts": df[genre_column].value_counts(dropna=False).to_dict(),
    }
