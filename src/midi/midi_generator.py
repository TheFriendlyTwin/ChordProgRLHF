"""Render chord progressions as simple MIDI files."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from mido import Message, MidiFile, MidiTrack, bpm2tempo

from .chord_parser import chord_to_pitch_classes, parse_progression

DEFAULT_TEMPO = 100
DEFAULT_BEATS_PER_CHORD = 2
DEFAULT_TICKS_PER_BEAT = 480
DEFAULT_VELOCITY = 80
DEFAULT_PROGRAM = 0


def progression_to_midi(
    progression: Sequence[str] | str,
    tempo: int = DEFAULT_TEMPO,
    beats_per_chord: int = DEFAULT_BEATS_PER_CHORD,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    velocity: int = DEFAULT_VELOCITY,
    program: int = DEFAULT_PROGRAM,
) -> MidiFile:
    """Convert a chord progression into a simple block-chord MIDI file.

    Each chord lasts ``beats_per_chord`` beats. Chords are rendered as three
    or four simultaneous notes in a comfortable middle register.
    """
    chords = parse_progression(progression)

    if not chords:
        raise ValueError("Cannot generate MIDI from an empty chord progression.")

    midi = MidiFile(ticks_per_beat=ticks_per_beat)
    track = MidiTrack()
    midi.tracks.append(track)

    track.append(Message(
        "program_change", channel=0, program=program, time=0
    ))

    chord_ticks = beats_per_chord * ticks_per_beat

    for chord in chords:
        pitch_classes = chord_to_pitch_classes(chord)
        notes = [60 + pitch_class for pitch_class in pitch_classes]

        for note in notes:
            track.append(Message(
                "note_on", channel=0, note=note,
                velocity=velocity, time=0
            ))

        for index, note in enumerate(notes):
            track.append(Message(
                "note_off", channel=0, note=note, velocity=0,
                time=chord_ticks if index == 0 else 0
            ))

    return midi


def save_progression_midi(
    progression: Sequence[str] | str,
    output_path: str | Path,
    tempo: int = DEFAULT_TEMPO,
    beats_per_chord: int = DEFAULT_BEATS_PER_CHORD,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    velocity: int = DEFAULT_VELOCITY,
    program: int = DEFAULT_PROGRAM,
) -> Path:
    """Generate and save a MIDI file for a chord progression."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    midi = progression_to_midi(
        progression,
        tempo=tempo,
        beats_per_chord=beats_per_chord,
        ticks_per_beat=ticks_per_beat,
        velocity=velocity,
        program=program,
    )

    midi.save(output_path)

    return output_path
