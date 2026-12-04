"""Reproducible end-to-end data preparation pipeline for Chordonomicon.

This script orchestrates the reusable functions in ``src/data``. It does not
duplicate cleaning, vocabulary-building, splitting, or transition-matrix logic.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.build_transition_matrix import build_and_save_transition_matrix
from src.data.build_vocabulary import build_and_save_vocabulary
from src.data.load_dataset import load_chordonomicon, summarise_dataset
from src.data.preprocess_chordonomicon import (
    preprocess_chordonomicon,
    save_cleaned_dataset,
)
from src.data.split_dataset import save_splits, split_by_genre


def prepare_data(
    input_path: str | Path,
    interim_dir: str | Path = "data/interim",
    processed_dir: str | Path = "data/processed",
    vocab_dir: str | Path = "data/vocab",
    chord_column: str = "chord_sequence",
    genre_column: str = "main_genre",
    output_sequence_column: str = "chord_sequence_without_bass",
    min_progression_length: int = 2,
    min_chord_frequency: int = 10,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    random_state: int = 42,
    smoothing: float = 1.0,
    vocabulary_version: str = "1.0.0",
) -> dict:
    """Run the complete Chordonomicon data-preparation pipeline.

    The pipeline:
    1. Loads the raw Chordonomicon dataset.
    2. Cleans chord sequences and removes invalid or short progressions.
    3. Saves the cleaned interim dataset.
    4. Splits the dataset by ``main_genre``.
    5. Saves train, validation, and test CSV files.
    6. Builds the vocabulary using only the training split.
    7. Builds the chord-transition matrix using only the training split.
    8. Saves a preparation report.
    """
    input_path = Path(input_path)
    interim_dir = Path(interim_dir)
    processed_dir = Path(processed_dir)
    vocab_dir = Path(vocab_dir)

    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    vocab_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_chordonomicon(
        path=input_path,
        chord_column=chord_column,
        genre_column=genre_column,
    )

    raw_summary = summarise_dataset(
        raw_df,
        chord_column=chord_column,
        genre_column=genre_column,
    )

    cleaned_df, cleaning_stats = preprocess_chordonomicon(
        raw_df,
        chord_column=chord_column,
        output_column=output_sequence_column,
        min_progression_length=min_progression_length,
    )

    interim_path = interim_dir / "chordonomicon_clean.csv"

    save_cleaned_dataset(
        cleaned_df,
        output_path=interim_path,
    )

    train_df, validation_df, test_df = split_by_genre(
        cleaned_df,
        genre_column=genre_column,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        random_state=random_state,
    )

    split_paths = save_splits(
        train_df=train_df,
        validation_df=validation_df,
        test_df=test_df,
        output_dir=processed_dir,
    )

    vocabulary_report = build_and_save_vocabulary(
        train_df=train_df,
        validation_df=validation_df,
        test_df=test_df,
        output_dir=vocab_dir,
        sequence_column=output_sequence_column,
        min_frequency=min_chord_frequency,
        version=vocabulary_version,
    )

    transition_matrix, chord_to_id = build_and_save_transition_matrix(
        train_df=train_df,
        vocabulary_path=vocab_dir / "chord_vocabulary.json",
        output_path=vocab_dir / "transition_matrix.npz",
        sequence_column=output_sequence_column,
        smoothing=smoothing,
    )

    preparation_report = {
        "input_path": str(input_path),
        "interim_path": str(interim_path),
        "processed_paths": {
            name: str(path)
            for name, path in split_paths.items()
        },
        "vocabulary_path": str(vocab_dir / "chord_vocabulary.json"),
        "transition_matrix_path": str(
            vocab_dir / "transition_matrix.npz"
        ),
        "raw_summary": raw_summary,
        "cleaning_stats": cleaning_stats,
        "split_sizes": {
            "train": int(len(train_df)),
            "validation": int(len(validation_df)),
            "test": int(len(test_df)),
        },
        "vocabulary_report": vocabulary_report,
        "transition_matrix_shape": list(transition_matrix.shape),
        "parameters": {
            "min_progression_length": min_progression_length,
            "min_chord_frequency": min_chord_frequency,
            "train_ratio": train_ratio,
            "validation_ratio": validation_ratio,
            "random_state": random_state,
            "smoothing": smoothing,
            "vocabulary_version": vocabulary_version,
        },
    }

    report_path = processed_dir / "preparation_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            preparation_report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    return preparation_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the Chordonomicon dataset for chord-progression "
            "generation and RLHF."
        )
    )

    parser.add_argument(
        "--input",
        default="data/raw/chordonomicon/chordonomicon.csv",
        help="Path to the raw Chordonomicon CSV file.",
    )

    parser.add_argument(
        "--interim-dir",
        default="data/interim",
        help="Directory where the cleaned dataset will be saved.",
    )

    parser.add_argument(
        "--processed-dir",
        default="data/processed",
        help="Directory where train, validation, and test CSV files will be saved.",
    )

    parser.add_argument(
        "--vocab-dir",
        default="data/vocab",
        help=(
            "Directory where the chord vocabulary and transition matrix "
            "will be saved."
        ),
    )

    parser.add_argument(
        "--min-progression-length",
        type=int,
        default=2,
        help="Minimum number of chords required in a progression.",
    )

    parser.add_argument(
        "--min-chord-frequency",
        type=int,
        default=10,
        help=(
            "Minimum training frequency required for a chord to be included "
            "in the vocabulary."
        ),
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Proportion of genres assigned to the training split.",
    )

    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.1,
        help="Proportion of genres assigned to the validation split.",
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed used when shuffling genres before splitting.",
    )

    parser.add_argument(
        "--smoothing",
        type=float,
        default=1.0,
        help="Laplace smoothing value used for the transition matrix.",
    )

    args = parser.parse_args()

    report = prepare_data(
        input_path=args.input,
        interim_dir=args.interim_dir,
        processed_dir=args.processed_dir,
        vocab_dir=args.vocab_dir,
        min_progression_length=args.min_progression_length,
        min_chord_frequency=args.min_chord_frequency,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        random_state=args.random_state,
        smoothing=args.smoothing,
    )

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
