"""Tests for chord cleaning and normalisation utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cleaning import clean_chord_label


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("C", "C"),
        ("c", "C"),
        ("Cmaj", "C"),
        ("C major", "C"),
        ("Am", "Am"),
        ("A min", "Am"),
        ("G7", "G7"),
        ("Cmaj7", "Cmaj7"),
        ("C7(b9)", "C7(b9)"),
        ("F#m7b5", "F#m7b5"),
        ("Db", "Db"),
    ],
)
def test_clean_chord_label_valid_labels(raw: str, expected: str) -> None:
    assert clean_chord_label(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "123", "!!!", "H", "C###"],
)
def test_clean_chord_label_invalid_labels(raw: str) -> None:
    with pytest.raises((ValueError, TypeError)):
        clean_chord_label(raw)


def test_clean_chord_label_preserves_common_extensions() -> None:
    chord = clean_chord_label("Cmaj9(#11)")
    assert chord == "Cmaj9(#11)"


def test_cleaning_handles_dataframe_column() -> None:
    frame = pd.DataFrame({"chord": ["C", "c", "G7", ""]})

    cleaned = [
        clean_chord_label(chord)
        for chord in frame["chord"]
        if chord.strip()
    ]

    assert cleaned == ["C", "C", "G7"]
