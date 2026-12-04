"""Tests for MIDI generation from chord progressions."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from mido import MidiFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.midi.midi_generator import (
    progression_to_midi,
    save_progression_midi,
)


def test_progression_to_midi_returns_midi_file() -> None:
    midi = progression_to_midi(["C", "G", "Am", "F"])

    assert isinstance(midi, MidiFile)
    assert len(midi.tracks) == 1


def test_progression_to_midi_contains_note_events() -> None:
    midi = progression_to_midi(["C", "G"])

    message_types = [message.type for message in midi.tracks[0]]

    assert "note_on" in message_types
    assert "note_off" in message_types


def test_progression_to_midi_rejects_empty_progression() -> None:
    with pytest.raises(ValueError):
        progression_to_midi([])


def test_save_progression_midi_creates_file(tmp_path: Path) -> None:
    output_path = tmp_path / "progression.mid"

    saved_path = save_progression_midi(
        progression=["C", "G", "Am"],
        output_path=output_path,
    )

    assert saved_path.exists()
    assert saved_path == output_path

    loaded = MidiFile(output_path)
    assert len(loaded.tracks) == 1


def test_save_progression_midi_creates_parent_directory(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "nested" / "directory" / "progression.mid"

    saved_path = save_progression_midi(
        progression=["C", "G"],
        output_path=output_path,
    )

    assert saved_path.exists()
