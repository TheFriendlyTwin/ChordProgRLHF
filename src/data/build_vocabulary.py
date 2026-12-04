"""Build and save the chord vocabulary from the training split only."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .cleaning import (
    build_chord_vocabulary,
    create_model_vocabulary,
    create_vocabulary_mappings,
    find_unknown_chords,
    save_vocabulary,
)


def build_and_save_vocabulary(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path = "data/vocab",
    sequence_column: str = "chord_sequence_without_bass",
    min_frequency: int = 10,
    version: str = "1.0.0",
) -> dict:
    """Build a chord vocabulary from the training split and save it.

    The vocabulary is intentionally built only from the training data.
    Validation and test chords that are absent from the vocabulary are
    reported as unknown chords and can later be mapped to <UNK>.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    chord_vocabulary, chord_frequencies = build_chord_vocabulary(
        train_df,
        sequence_column=sequence_column,
        min_frequency=min_frequency,
    )

    model_vocabulary = create_model_vocabulary(chord_vocabulary)
    chord_to_id, id_to_chord = create_vocabulary_mappings(model_vocabulary)

    vocabulary_path = output_dir / "chord_vocabulary.json"

    save_vocabulary(
        output_path=vocabulary_path,
        chord_vocabulary=chord_vocabulary,
        chord_frequencies=chord_frequencies,
        min_frequency=min_frequency,
        sequence_column=sequence_column,
        version=version,
    )

    unknown_validation = find_unknown_chords(
        validation_df,
        chord_vocabulary,
        sequence_column=sequence_column,
    )

    unknown_test = find_unknown_chords(
        test_df,
        chord_vocabulary,
        sequence_column=sequence_column,
    )

    report = {
        "vocabulary_path": str(vocabulary_path),
        "chord_vocabulary_size": len(chord_vocabulary),
        "model_vocabulary_size": len(model_vocabulary),
        "min_chord_frequency": min_frequency,
        "unknown_validation_chords": dict(
            unknown_validation.most_common(100)
        ),
        "unknown_test_chords": dict(
            unknown_test.most_common(100)
        ),
    }

    report_path = output_dir / "vocabulary_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    return report
