"""
Functions for cleaning, standardising, validating, and vocabulary-building
for symbolic chord progressions from the Chordonomicon dataset.

Key design decisions:
- Parentheses containing chord alterations are preserved, e.g. C7(b9), Ab(#11).
- Parentheses containing section labels are removed, e.g. (Intro), (Chorus).
- Slash-bass information is removed to reduce vocabulary sparsity.
- Enharmonic flat roots are standardised to sharp roots by default.
- The chord vocabulary should be built from the training split only.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd


CHORD_REPLACEMENTS = {
    "majs911s": "maj9#11",
    "majs9": "maj9",
    "maj1311s": "maj13#11",
    "11s": "#11",
    "m1113b": "m11(b13)",
    "no3d": "no3",
}

INVALID_CHORDS = {"sC"}

# Enharmonic roots are standardised from flats to sharps.
# This reduces vocabulary fragmentation while preserving pitch class.
ENHARMONIC_ROOT_MAP = {
    "Bb": "A#",
    "Db": "C#",
    "Eb": "D#",
    "Gb": "F#",
    "Ab": "G#",
}

SECTION_LABEL_RE = re.compile(
    r"\(\s*(?:intro|verse|chorus|bridge|pre-?chorus|outro|refrão|verso|ponte)"
    r"(?:\s*\d+)?\s*\)",
    flags=re.IGNORECASE,
)


def remove_section_labels(chord_string: str) -> str:
    """Remove section labels without removing chord alterations in parentheses."""
    chord_string = str(chord_string).strip()

    # Remove angle-bracket section labels: <intro_1>, <verse_1>, etc.
    chord_string = re.sub(r"<[^>]*>", " ", chord_string)

    # Remove square-bracket labels such as [Intro].
    chord_string = re.sub(r"\[[^\]]*\]", " ", chord_string)

    # Remove only parenthesised section labels, preserving (b9), (#11), etc.
    chord_string = SECTION_LABEL_RE.sub(" ", chord_string)

    # Remove leading labels such as "Verse 1:" or "Chorus:".
    chord_string = re.sub(
        r"^(?:intro|verse|chorus|bridge|pre-?chorus|outro|refrão|verso|ponte)"
        r"(?:\s*\d+)?\s*:\s*",
        " ",
        chord_string,
        flags=re.IGNORECASE,
    )

    return re.sub(r"\s+", " ", chord_string).strip()


def standardise_enharmonic_root(chord: str) -> str:
    """Standardise flat chord roots to sharp equivalents.

    Examples:
        Bbm -> A#m
        Db7 -> C#7
        Ebmaj7 -> D#maj7
        Gb -> F#
        Abm -> G#m
    """
    chord = chord.strip()

    # Match a root consisting of a note letter optionally followed by b or #.
    match = re.match(r"^([A-G][b#]?)(.*)$", chord)
    if not match:
        return chord

    root, quality = match.groups()
    standard_root = ENHARMONIC_ROOT_MAP.get(root, root)

    return f"{standard_root}{quality}"


def normalize_chord_label(chord: str) -> str:
    """Normalise one chord label while retaining slash-bass information."""
    chord = str(chord).strip()

    if chord in INVALID_CHORDS:
        return chord

    for malformed, corrected in CHORD_REPLACEMENTS.items():
        chord = chord.replace(malformed, corrected)

    # Correct a missing "s" in "us2" / "us4", but do not alter valid "sus2"/"sus4".
    chord = re.sub(r"(?<!s)us2\b", "sus2", chord)
    chord = re.sub(r"(?<!s)us4\b", "sus4", chord)

    # Map chord roots written with "s" to sharp notation, e.g. Fs -> F#.
    chord = re.sub(
        r"(^|/)([A-G])s(?![a-zA-Z])",
        r"\1\2#",
        chord,
    )

    # Replace a standalone "min" quality with "m", without damaging "dim".
    chord = re.sub(r"(?<!di)min(?![a-zA-Z])", "m", chord)

    # Standardise enharmonic flat roots to sharp roots.
    chord = standardise_enharmonic_root(chord)

    return chord


def remove_bass_note(chord: str) -> str:
    """Remove slash-bass information from a chord label.

    Example: C/E -> C
    """
    chord = str(chord).strip()
    return chord.split("/", 1)[0].strip()


def normalize_chord_sequence(chord_string: str) -> list[str]:
    """Normalise a whitespace-separated chord-progression string."""
    cleaned_string = remove_section_labels(chord_string)
    cleaned_string = re.sub(r"\s*/\s*", "/", cleaned_string)

    chords = cleaned_string.split()

    return [
        remove_bass_note(normalize_chord_label(chord))
        for chord in chords
    ]


def clean_chord_sequences(
    df: pd.DataFrame,
    chord_column: str = "chord_sequence",
    output_column: str = "chord_sequence_without_bass",
) -> pd.DataFrame:
    """Create a cleaned, bass-note-free chord-sequence column."""
    if chord_column not in df.columns:
        raise KeyError(f"Column '{chord_column}' was not found in the DataFrame.")

    cleaned_df = df.copy()
    cleaned_df[output_column] = cleaned_df[chord_column].apply(
        lambda value: normalize_chord_sequence(value)
        if isinstance(value, str)
        else []
    )

    return cleaned_df


def remove_invalid_chord_progressions(
    df: pd.DataFrame,
    sequence_column: str = "chord_sequence_without_bass",
    invalid_chords: Iterable[str] = INVALID_CHORDS,
) -> tuple[pd.DataFrame, int]:
    """Remove progressions containing explicitly invalid chord labels."""
    invalid_chords = set(invalid_chords)

    invalid_mask = df[sequence_column].apply(
        lambda sequence: (
            isinstance(sequence, list)
            and any(chord in invalid_chords for chord in sequence)
        )
    )

    n_removed = int(invalid_mask.sum())
    filtered_df = df[~invalid_mask].copy()

    return filtered_df, n_removed


def remove_empty_or_short_progressions(
    df: pd.DataFrame,
    sequence_column: str = "chord_sequence_without_bass",
    min_length: int = 2,
) -> tuple[pd.DataFrame, int]:
    """Remove progressions with fewer than `min_length` chords."""
    valid_mask = df[sequence_column].apply(
        lambda sequence: isinstance(sequence, list) and len(sequence) >= min_length
    )

    n_removed = int((~valid_mask).sum())
    filtered_df = df[valid_mask].copy()

    return filtered_df, n_removed


def get_chord_frequencies(
    df: pd.DataFrame,
    sequence_column: str = "chord_sequence_without_bass",
) -> Counter:
    """Count chord occurrences across all cleaned progressions."""
    return Counter(
        chord
        for progression in df[sequence_column]
        if isinstance(progression, list)
        for chord in progression
    )


def build_chord_vocabulary(
    df: pd.DataFrame,
    sequence_column: str = "chord_sequence_without_bass",
    min_frequency: int = 1,
) -> tuple[list[str], Counter]:
    """Build a deterministic chord vocabulary from a dataset split.

    Important:
    Use only the training split when building the final vocabulary.
    Validation and test chords not present in this vocabulary should be
    mapped to <UNK> or removed, depending on the project policy.
    """
    frequencies = get_chord_frequencies(df, sequence_column)

    vocabulary = sorted(
        chord
        for chord, frequency in frequencies.items()
        if frequency >= min_frequency
    )

    return vocabulary, frequencies


def find_unknown_chords(
    df: pd.DataFrame,
    vocabulary: Iterable[str],
    sequence_column: str = "chord_sequence_without_bass",
) -> Counter:
    """Find chord labels that are not present in the supplied vocabulary."""
    vocabulary = set(vocabulary)

    return Counter(
        chord
        for progression in df[sequence_column]
        if isinstance(progression, list)
        for chord in progression
        if chord not in vocabulary
    )


def create_model_vocabulary(
    chord_vocabulary: Iterable[str],
    include_special_tokens: bool = True,
) -> list[str]:
    """Create the model vocabulary by adding special tokens before chord tokens."""
    special_tokens = ["<PAD>", "<START>", "<END>", "<UNK>"]

    if include_special_tokens:
        return special_tokens + list(chord_vocabulary)

    return list(chord_vocabulary)


def create_vocabulary_mappings(model_vocabulary: Iterable[str]) -> tuple[dict, dict]:
    """Create deterministic chord-to-ID and ID-to-chord mappings."""
    chord_to_id = {chord: index for index, chord in enumerate(model_vocabulary)}
    id_to_chord = {index: chord for chord, index in chord_to_id.items()}

    return chord_to_id, id_to_chord


def save_vocabulary(
    output_path: str | Path,
    chord_vocabulary: Iterable[str],
    chord_frequencies: Counter,
    min_frequency: int = 1,
    source_column: str = "chord_sequence_without_bass",
    enharmonic_standardisation: str = "flats_to_sharps",
    version: str = "1.0.0",
) -> None:
    """Save a versioned vocabulary file with IDs, frequencies, and metadata."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_vocabulary = create_model_vocabulary(chord_vocabulary)
    chord_to_id, id_to_chord = create_vocabulary_mappings(model_vocabulary)

    vocabulary_data = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_column": source_column,
        "min_chord_frequency": min_frequency,
        "enharmonic_standardisation": enharmonic_standardisation,
        "special_tokens": {
            "<PAD>": chord_to_id["<PAD>"],
            "<START>": chord_to_id["<START>"],
            "<END>": chord_to_id["<END>"],
            "<UNK>": chord_to_id["<UNK>"],
        },
        "chord_to_id": chord_to_id,
        "id_to_chord": {str(k): v for k, v in id_to_chord.items()},
        "chord_frequencies": {
            chord: int(chord_frequencies.get(chord, 0))
            for chord in chord_vocabulary
        },
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(vocabulary_data, file, ensure_ascii=False, indent=2)


def load_vocabulary(path: str | Path) -> dict:
    """Load a vocabulary file created by save_vocabulary."""
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)
