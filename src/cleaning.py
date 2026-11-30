"""Functions for cleaning and normalizing symbolic chord progressions."""

from __future__ import annotations

import re
from collections import Counter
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


def remove_section_labels(chord_string):
    """Remove section labels from a chord-progression string."""
    chord_string = str(chord_string).strip()

    # Remove angle-bracket section labels:
    # "<intro_1>", "<verse_1>", "<chorus>", etc.
    chord_string = re.sub(r"<[^>]*>", " ", chord_string)

    # Remove square-bracket labels such as "[Intro]".
    chord_string = re.sub(r"\[[^\]]*\]", " ", chord_string)

    # Remove parenthesised labels such as "(Intro)".
    chord_string = re.sub(r"\([^)]*\)", " ", chord_string)

    # Remove leading labels such as "Verse 1:" or "Chorus:".
    chord_string = re.sub(
        r"^(?:intro|verse|chorus|bridge|pre-?chorus|outro|refrão|verso|ponte)"
        r"(?:\s*\d+)?\s*:\s*",
        " ",
        chord_string,
        flags=re.IGNORECASE,
    )

    return re.sub(r"\s+", " ", chord_string).strip()


def normalize_chord_label(chord):
    """Normalize one chord label while retaining slash-bass information."""
    chord = str(chord).strip()

    if chord in INVALID_CHORDS:
        return chord

    for malformed, corrected in CHORD_REPLACEMENTS.items():
        chord = chord.replace(malformed, corrected)

    # Correct a missing "s" in "sus2" / "sus4",
    # but do not alter an already valid "sus2" / "sus4".
    chord = re.sub(r"(?<!s)us2\b", "sus2", chord)
    chord = re.sub(r"(?<!s)us4\b", "sus4", chord)

    chord = re.sub(
        r"(^|/)([A-G])s(?![a-zA-Z])",
        r"\1\2#",
        chord,
    )

    chord = chord.replace("min", "m")

    return chord


def remove_bass_note(chord):
    """Remove slash-bass information from a chord label."""
    chord = str(chord).strip()
    return chord.split("/", 1)[0].strip()


def normalize_chord_sequence(chord_string):
    """Normalize a whitespace-separated chord-progression string."""
    cleaned_string = remove_section_labels(chord_string)
    cleaned_string = re.sub(r"\s*/\s*", "/", cleaned_string)

    chords = cleaned_string.split()

    return [
        remove_bass_note(normalize_chord_label(chord))
        for chord in chords
    ]


def clean_chord_sequences(
    df,
    chord_column="chord_sequence",
    output_column="chord_sequence_without_bass",
):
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
    df,
    sequence_column="chord_sequence_without_bass",
    invalid_chords=INVALID_CHORDS,
):
    """Remove progressions containing invalid chord labels."""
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


def build_chord_vocabulary(
    df,
    sequence_column="chord_sequence_without_bass",
):
    """Build a sorted vocabulary from cleaned chord sequences."""
    return sorted(
        {
            chord.strip()
            for progression in df[sequence_column]
            if isinstance(progression, list)
            for chord in progression
            if isinstance(chord, str) and chord.strip()
        }
    )


def get_chord_frequencies(
    df,
    sequence_column="chord_sequence_without_bass",
):
    """Count chord occurrences across all cleaned progressions."""
    return Counter(
        chord
        for progression in df[sequence_column]
        if isinstance(progression, list)
        for chord in progression
    )