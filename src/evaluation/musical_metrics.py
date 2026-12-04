"""Musical and statistical metrics for generated chord progressions."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

NOTE_TO_PC = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5,
              "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
FLAT_TO_SHARP = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
ROOT_PATTERN = re.compile(r"^([A-G](?:#|b)?)(.*)$")
DIATONIC = {(0, "maj"), (2, "min"), (4, "min"), (5, "maj"),
            (7, "maj"), (9, "min"), (11, "dim")}


def parse_chord(label: str) -> tuple[int, str] | None:
    """Return (root pitch class, quality class) or None for unparseable chords."""
    match = ROOT_PATTERN.match(label.strip())
    if not match:
        return None
    root, rest = match.groups()
    root = FLAT_TO_SHARP.get(root, root)
    if root not in NOTE_TO_PC:
        return None
    if rest.startswith(("dim", "o", "\u00f8", "m7b5")):
        quality = "dim"
    elif rest.startswith("m") and not rest.startswith("maj"):
        quality = "min"
    else:
        quality = "maj"
    return NOTE_TO_PC[root], quality


def unique_chord_ratio(chords: Sequence[str]) -> float:
    """Fraction of distinct chords in a progression."""
    return len(set(chords)) / len(chords) if chords else 0.0


def bigram_novelty(chords: Sequence[str]) -> float:
    """Fraction of unique adjacent chord pairs."""
    bigrams = list(zip(chords[:-1], chords[1:]))
    return len(set(bigrams)) / len(bigrams) if bigrams else 1.0


def repetition_rate(chords: Sequence[str], n: int = 2) -> float:
    """1 - novelty of n-grams; 0 means all n-grams are unique."""
    if len(chords) < n:
        return 0.0
    ngrams = [tuple(chords[i:i + n]) for i in range(len(chords) - n + 1)]
    return 1.0 - len(set(ngrams)) / len(ngrams)


def chord_coverage(chords: Sequence[str], vocabulary: Sequence[str]) -> float:
    """Fraction of generated chords present in the reference vocabulary."""
    if not chords:
        return 0.0
    vocabulary_set = set(vocabulary)
    return sum(chord in vocabulary_set for chord in chords) / len(chords)


def diatonic_consistency(chords: Sequence[str]) -> float:
    """Best fraction of chords fitting the diatonic triads of any major key.

    Relative minor keys share the same chord set, so they are covered.
    """
    parsed = [parse_chord(c) for c in chords]
    if not chords:
        return 0.0
    best = 0
    for tonic in range(12):
        fits = sum(1 for p in parsed
                   if p is not None and ((p[0] - tonic) % 12, p[1]) in DIATONIC)
        best = max(best, fits)
    return best / len(chords)


def transition_log_likelihood(
    chord_ids: Sequence[int], transition_matrix: np.ndarray | None,
) -> float | None:
    """Mean log P(next | current); None if no matrix or too few transitions."""
    if transition_matrix is None or len(chord_ids) < 2:
        return None
    if max(chord_ids) >= transition_matrix.shape[0]:
        return None
    probs = np.array([transition_matrix[a, b]
                      for a, b in zip(chord_ids[:-1], chord_ids[1:])])
    return float(np.log(np.clip(probs, 1e-12, 1.0)).mean())


@dataclass
class MusicalMetrics:
    """Aggregate metrics over a set of generated progressions."""

    n_progressions: int = 0
    mean_length: float = 0.0
    unique_chord_ratio: float = 0.0
    bigram_novelty: float = 0.0
    repetition_rate: float = 0.0
    chord_coverage: float = 0.0
    diatonic_consistency: float = 0.0
    transition_log_likelihood: float | None = None
    transition_perplexity: float | None = None
    validity_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_progressions(
    progressions: Sequence[Sequence[str]],
    vocabulary: Sequence[str],
    transition_matrix: np.ndarray | None = None,
    chord_to_id: dict[str, int] | None = None,
    min_length: int = 4,
    max_length: int = 16,
) -> MusicalMetrics:
    """Evaluate a list of chord-label progressions.

    ``progressions`` must contain chord labels only (no <START>/<END> tokens).
    """
    if not progressions:
        return MusicalMetrics()

    vocabulary = list(vocabulary)
    lengths = [len(p) for p in progressions]
    unique_ratios = [unique_chord_ratio(p) for p in progressions]
    bigram_scores = [bigram_novelty(p) for p in progressions]
    repetition_scores = [repetition_rate(p, n=2) for p in progressions]
    coverage_scores = [chord_coverage(p, vocabulary) for p in progressions]
    diatonic_scores = [diatonic_consistency(p) for p in progressions]
    valid = [min_length <= len(p) <= max_length for p in progressions]

    log_likelihoods: list[float] = []
    if transition_matrix is not None and chord_to_id is not None:
        for progression in progressions:
            ids = [chord_to_id.get(c) for c in progression]
            if all(i is not None for i in ids):
                value = transition_log_likelihood(
                    [int(i) for i in ids], transition_matrix)
                if value is not None:
                    log_likelihoods.append(value)

    mean_log_likelihood = (
        float(np.mean(log_likelihoods)) if log_likelihoods else None)
    perplexity = (
        float(np.exp(-mean_log_likelihood)) if mean_log_likelihood is not None else None)

    return MusicalMetrics(
        n_progressions=len(progressions),
        mean_length=float(np.mean(lengths)),
        unique_chord_ratio=float(np.mean(unique_ratios)),
        bigram_novelty=float(np.mean(bigram_scores)),
        repetition_rate=float(np.mean(repetition_scores)),
        chord_coverage=float(np.mean(coverage_scores)),
        diatonic_consistency=float(np.mean(diatonic_scores)),
        transition_log_likelihood=mean_log_likelihood,
        transition_perplexity=perplexity,
        validity_rate=float(np.mean(valid)),
    )
