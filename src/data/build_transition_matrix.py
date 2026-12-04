"""Build and save a chord-transition probability matrix."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cleaning import load_vocabulary


def build_transition_matrix(
    df: pd.DataFrame,
    chord_to_id: dict[str, int],
    sequence_column: str = "chord_sequence_without_bass",
    smoothing: float = 1.0,
) -> np.ndarray:
    """Build a smoothed chord-transition probability matrix.

    The resulting matrix has shape:

        (vocab_size, vocab_size)

    where:

        matrix[current_chord_id, next_chord_id]

    is the probability of transitioning from the current chord to the next chord.
    """
    vocab_size = len(chord_to_id)
    counts = np.full((vocab_size, vocab_size), smoothing, dtype=np.float64)

    for progression in df[sequence_column]:
        if not isinstance(progression, list):
            continue

        chord_ids = [
            chord_to_id[chord]
            for chord in progression
            if chord in chord_to_id
        ]

        for current_id, next_id in zip(chord_ids[:-1], chord_ids[1:]):
            counts[current_id, next_id] += 1

    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0

    return counts / row_sums


def build_and_save_transition_matrix(
    train_df: pd.DataFrame,
    vocabulary_path: str | Path,
    output_path: str | Path = "data/vocab/transition_matrix.npz",
    sequence_column: str = "chord_sequence_without_bass",
    smoothing: float = 1.0,
) -> tuple[np.ndarray, dict[str, int]]:
    """Build and save a transition matrix using the training split only."""
    vocabulary = load_vocabulary(vocabulary_path)
    chord_to_id = vocabulary["chord_to_id"]

    transition_matrix = build_transition_matrix(
        train_df,
        chord_to_id=chord_to_id,
        sequence_column=sequence_column,
        smoothing=smoothing,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        transition_matrix=transition_matrix,
        chord_to_id=json.dumps(chord_to_id),
        smoothing=smoothing,
    )

    return transition_matrix, chord_to_id
