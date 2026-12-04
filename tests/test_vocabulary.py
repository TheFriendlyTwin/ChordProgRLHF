"""Tests for chord-vocabulary construction and encoding."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.vocabulary import build_chord_vocabulary


SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<START>", "<END>"]


def test_build_chord_vocabulary_contains_special_tokens() -> None:
    vocabulary = build_chord_vocabulary(["C", "G", "Am"])

    for token in SPECIAL_TOKENS:
        assert token in vocabulary["stoi"]
        assert token in vocabulary["itos"]


def test_build_chord_vocabulary_has_consistent_mappings() -> None:
    chords = ["C", "G", "Am", "F"]
    vocabulary = build_chord_vocabulary(chords)
    stoi = vocabulary["stoi"]
    itos = vocabulary["itos"]

    for chord in chords:
        index = stoi[chord]
        assert itos[index] == chord

    assert len(stoi) == len(itos)


def test_build_chord_vocabulary_handles_duplicates() -> None:
    vocabulary = build_chord_vocabulary(["C", "C", "G", "G"])

    assert vocabulary["stoi"]["C"] == vocabulary["stoi"]["C"]
    assert vocabulary["stoi"]["G"] == vocabulary["stoi"]["G"]
    assert vocabulary["itos"].count("C") == 1
    assert vocabulary["itos"].count("G") == 1


def test_build_chord_vocabulary_serialisable() -> None:
    vocabulary = build_chord_vocabulary(["C", "G", "Am"])
    serialised = json.dumps(vocabulary)

    assert isinstance(serialised, str)
    assert "C" in serialised
