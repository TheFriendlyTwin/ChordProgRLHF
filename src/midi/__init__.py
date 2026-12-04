"""Chord parsing, MIDI generation, and Streamlit playback."""

from .chord_parser import (
    ChordParseError,
    chord_to_pitch_classes,
    chord_to_root_and_quality,
    parse_chord_label,
    parse_progression,
)
from .midi_generator import (
    DEFAULT_BEATS_PER_CHORD,
    DEFAULT_TEMPO,
    DEFAULT_TICKS_PER_BEAT,
    progression_to_midi,
    save_progression_midi,
)
from .midi_player import (
    midi_to_base64_audio,
    render_midi_player,
    save_uploaded_midi,
)

__all__ = [
    "ChordParseError",
    "DEFAULT_BEATS_PER_CHORD",
    "DEFAULT_TEMPO",
    "DEFAULT_TICKS_PER_BEAT",
    "chord_to_pitch_classes",
    "chord_to_root_and_quality",
    "midi_to_base64_audio",
    "parse_chord_label",
    "parse_progression",
    "progression_to_midi",
    "render_midi_player",
    "save_progression_midi",
    "save_uploaded_midi",
]
