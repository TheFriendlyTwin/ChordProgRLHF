"""Tests for chord-transition matrix construction."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.transition_matrix import build_transition_matrix


def test_transition_matrix_shape_matches_vocabulary() -> None:
    chords = ["C", "G", "Am"]
    vocabulary = {"stoi": {chord: index for index, chord in enumerate(chords)}}

    matrix = build_transition_matrix(
        progressions=[["C", "G", "Am"]],
        vocabulary=vocabulary,
    )

    assert matrix.shape == (len(chords), len(chords))


def test_transition_matrix_counts_expected_transitions() -> None:
    chords = ["C", "G", "Am"]
    vocabulary = {"stoi": {chord: index for index, chord in enumerate(chords)}}

    matrix = build_transition_matrix(
        progressions=[
            ["C", "G"],
            ["G", "Am"],
            ["C", "G"],
        ],
        vocabulary=vocabulary,
    )

    assert matrix[0, 1] == 2
    assert matrix[1, 2] == 1
    assert matrix.sum() == 3


def test_transition_matrix_ignores_unknown_chords() -> None:
    chords = ["C", "G"]
    vocabulary = {"stoi": {chord: index for index, chord in enumerate(chords)}}

    matrix = build_transition_matrix(
        progressions=[["C", "G", "X"]],
        vocabulary=vocabulary,
    )

    assert matrix[0, 1] == 1
    assert matrix.sum() == 1


def test_transition_matrix_empty_progressions() -> None:
    chords = ["C", "G"]
    vocabulary = {"stoi": {chord: index for index, chord in enumerate(chords)}}

    matrix = build_transition_matrix(
        progressions=[],
        vocabulary=vocabulary,
    )

    assert matrix.shape == (2, 2)
    assert matrix.sum() == 0
