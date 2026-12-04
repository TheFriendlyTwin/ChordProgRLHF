"""Clean and prepare the Chordonomicon dataset before splitting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .cleaning import (
    clean_chord_sequences,
    remove_empty_or_short_progressions,
    remove_invalid_chord_progressions,
)


def preprocess_chordonomicon(
    df: pd.DataFrame,
    chord_column: str = "chord_sequence",
    output_column: str = "chord_sequence_without_bass",
    min_progression_length: int = 2,
) -> tuple[pd.DataFrame, dict]:
    """Clean chord sequences and remove invalid or short progressions.

    This function:
    1. Removes section labels without removing chord alterations.
    2. Normalises chord labels.
    3. Standardises enharmonic flat roots to sharp roots.
    4. Removes slash-bass information.
    5. Removes progressions containing invalid chords.
    6. Removes empty or very short progressions.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        Cleaned DataFrame and a dictionary containing processing statistics.
    """
    df = clean_chord_sequences(
        df,
        chord_column=chord_column,
        output_column=output_column,
    )

    df, n_invalid = remove_invalid_chord_progressions(
        df,
        sequence_column=output_column,
    )

    df, n_short = remove_empty_or_short_progressions(
        df,
        sequence_column=output_column,
        min_length=min_progression_length,
    )

    stats = {
        "rows_after_cleaning": int(len(df)),
        "invalid_progressions_removed": int(n_invalid),
        "short_progressions_removed": int(n_short),
        "min_progression_length": int(min_progression_length),
    }

    return df, stats


def save_cleaned_dataset(
    df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Save the cleaned dataset to an interim CSV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    return output_path
