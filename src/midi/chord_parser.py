"""Parse chord labels into pitch classes for MIDI rendering."""

from __future__ import annotations

import re
from typing import Sequence

NOTE_TO_PC = {
    "C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5,
    "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11,
}
FLAT_TO_SHARP = {
    "Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#",
}
CHORD_PATTERN = re.compile(
    r"^([A-G](?:#|b)?)"
    r"(m|min|maj|dim|aug|sus|add)?"
    r"((?:\d+|[b#]\d+)*)"
    r"(?:\(([^)]*)\))?"
    r"(?:/.*)?$"
)
INTERVALS = {
    "": [0, 4, 7],
    "m": [0, 3, 7],
    "min": [0, 3, 7],
    "maj": [0, 4, 7],
    "dim": [0, 3, 6],
    "aug": [0, 4, 8],
    "sus": [0, 5, 7],
    "add": [0, 4, 7, 14],
}
EXTENSION_INTERVALS = {
    "6": 9, "7": 10, "9": 14, "11": 17, "13": 21,
}
ALTERATION_INTERVALS = {
    "b9": 13, "#9": 15, "b11": 16, "#11": 18, "b13": 20, "#13": 22,
    "b5": 6, "#5": 8, "add9": 14, "add11": 17, "add13": 21,
}


class ChordParseError(ValueError):
    """Raised when a chord label cannot be interpreted."""


def parse_chord_label(label: str) -> dict:
    """Parse a chord label into root, quality, extension, and alterations.

    Supports common triads, seventh chords, extensions, alterations, and slash
    chords. Slash-bass information is ignored for rendering.
    """
    label = label.strip()
    match = CHORD_PATTERN.match(label)
    if not match:
        raise ChordParseError(f"Unrecognised chord label: {label!r}")

    root, quality, suffix, alterations = match.groups()
    root = FLAT_TO_SHARP.get(root, root)

    if root not in NOTE_TO_PC:
        raise ChordParseError(f"Unknown chord root in {label!r}")

    quality_map = {
        "m": "m", "min": "m", "maj": "maj",
        "dim": "dim", "aug": "aug", "sus": "sus", "add": "add",
    }
    base_quality = quality_map.get(quality, "")
    intervals = list(INTERVALS.get(base_quality, INTERVALS[""]))

    numbers = re.findall(r"\d+", suffix or "")

    # Infer triad/seventh quality from compact suffixes such as m7, m7b5, dim7.
    if base_quality == "m" and any(n in ("7", "9", "11", "13") for n in numbers):
        intervals = [0, 3, 7]
    elif base_quality == "dim" and any(n in ("7", "9", "11", "13") for n in numbers):
        intervals = [0, 3, 6]
    elif base_quality == "aug" and any(n in ("7", "9", "11", "13") for n in numbers):
        intervals = [0, 4, 8]

    for number in numbers:
        if number in EXTENSION_INTERVALS:
            intervals.append(EXTENSION_INTERVALS[number])

    if alterations:
        for alteration in re.split(r"[,\s]+", alterations):
            if alteration in ALTERATION_INTERVALS:
                intervals.append(ALTERATION_INTERVALS[alteration])

    # Compact half-diminished notation, e.g. A#m7b5.
    if "b5" in (suffix or ""):
        intervals = [interval for interval in intervals if interval != 7]
        intervals.append(6)

    root_pc = NOTE_TO_PC[root]
    pitch_classes = sorted({(root_pc + interval) % 12 for interval in intervals})

    return {
        "label": label,
        "root": root,
        "root_pitch_class": root_pc,
        "quality": base_quality,
        "intervals": intervals,
        "pitch_classes": pitch_classes,
    }


def chord_to_root_and_quality(label: str) -> tuple[str, str]:
    """Return (root, quality) for a chord label."""
    parsed = parse_chord_label(label)
    return parsed["root"], parsed["quality"]


def chord_to_pitch_classes(label: str) -> list[int]:
    """Return the MIDI pitch classes used to render a chord."""
    return parse_chord_label(label)["pitch_classes"]


def parse_progression(progression: Sequence[str] | str) -> list[str]:
    """Normalise a progression into a list of chord labels."""
    if isinstance(progression, str):
        progression = progression.split()
    return [chord for chord in progression if chord]
