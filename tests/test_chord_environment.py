"""Tests for the reinforcement-learning chord environment."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rl.chord_environment import ChordEnvironment


@pytest.fixture
def vocabulary():
    chords = ["C", "G", "Am", "F"]
    return {
        "itos": chords,
        "stoi": {chord: index for index, chord in enumerate(chords)},
    }


def test_environment_resets_with_valid_seed(vocabulary) -> None:
    environment = ChordEnvironment(
        vocabulary=vocabulary,
        max_steps=4,
    )

    state = environment.reset(seed_chord="C")

    assert state is not None
    assert environment.current_length == 1


def test_environment_rejects_unknown_seed(vocabulary) -> None:
    environment = ChordEnvironment(
        vocabulary=vocabulary,
        max_steps=4,
    )

    with pytest.raises((ValueError, KeyError)):
        environment.reset(seed_chord="NOT_A_CHORD")


def test_environment_generates_expected_number_of_chords(vocabulary) -> None:
    environment = ChordEnvironment(
        vocabulary=vocabulary,
        max_steps=4,
    )

    environment.reset(seed_chord="C")

    for _ in range(3):
        state, reward, done, info = environment.step(action=1)

    assert environment.current_length == 4
    assert done is True


def test_environment_invalid_action_is_handled(vocabulary) -> None:
    environment = ChordEnvironment(
        vocabulary=vocabulary,
        max_steps=4,
    )

    environment.reset(seed_chord="C")

    invalid_action = len(vocabulary["itos"]) + 10

    with pytest.raises((IndexError, ValueError, AssertionError)):
        environment.step(action=invalid_action)


def test_environment_returns_done_at_max_steps(vocabulary) -> None:
    environment = ChordEnvironment(
        vocabulary=vocabulary,
        max_steps=2,
    )

    environment.reset(seed_chord="C")
    _, _, done, _ = environment.step(action=0)

    assert done is True
