"""Composite reward: human preference + musical heuristics.

Every component is scored in [0, 1]; the repetition term is a penalty in [0, 1].
Heuristic components are documented approximations, not music-theory ground truth.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

NOTE_TO_PC = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5,
              "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
FLAT_TO_SHARP = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
# Diatonic triads of a major key: (semitones above tonic, quality class)
DIATONIC = {(0, "maj"), (2, "min"), (4, "min"), (5, "maj"), (7, "maj"), (9, "min"), (11, "dim")}
ROOT_PATTERN = re.compile(r"^([A-G](?:#|b)?)(.*)$")


@dataclass
class RewardWeights:
    human_preference: float = 1.0
    transition_plausibility: float = 0.3
    diversity: float = 0.2
    harmonic_coherence: float = 0.2
    validity: float = 0.5
    repetition_penalty: float = 0.2

    @classmethod
    def from_config(cls, reward_config: Any) -> "RewardWeights":
        """Build from ``AppConfig.reward`` (src/config.py)."""
        return cls(
            human_preference=reward_config.human_preference_weight,
            transition_plausibility=reward_config.transition_plausibility_weight,
            diversity=reward_config.diversity_weight,
            harmonic_coherence=reward_config.harmonic_coherence_weight,
            validity=reward_config.validity_weight,
            repetition_penalty=reward_config.repetition_penalty,
        )


def parse_chord(label: str) -> tuple[int, str] | None:
    """Return (root pitch class, quality class: maj/min/dim) or None if unparseable."""
    match = ROOT_PATTERN.match(label)
    if not match:
        return None
    root, rest = match.groups()
    root = FLAT_TO_SHARP.get(root, root)
    if root not in NOTE_TO_PC:
        return None
    if rest.startswith(("dim", "o", "m7b5", "\u00f8")):
        quality = "dim"
    elif rest.startswith("m") and not rest.startswith("maj"):
        quality = "min"
    else:
        quality = "maj"
    return NOTE_TO_PC[root], quality


def diatonic_consistency(chords: Sequence[str]) -> float:
    """Best fraction of chords fitting the diatonic triads of any major key.

    Relative minor keys share the same chord set, so they are covered.
    Chords with dominant/extended qualities are classed by their triad quality.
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


def diversity_score(ids: Sequence[int]) -> float:
    """Mean of unique-chord ratio and (1 - repeated bigram rate)."""
    if not ids:
        return 0.0
    unique_ratio = len(set(ids)) / len(ids)
    bigrams = list(zip(ids[:-1], ids[1:]))
    bigram_novelty = len(set(bigrams)) / len(bigrams) if bigrams else 1.0
    return 0.5 * unique_ratio + 0.5 * bigram_novelty


def repetition_score(ids: Sequence[int]) -> float:
    """Penalty in [0, 1]: share of consecutive identical chords and repeated trigrams."""
    if len(ids) < 2:
        return 0.0
    immediate = sum(a == b for a, b in zip(ids[:-1], ids[1:])) / (len(ids) - 1)
    trigrams = list(zip(ids[:-2], ids[1:-1], ids[2:]))
    repeated = 1 - len(set(trigrams)) / len(trigrams) if trigrams else 0.0
    return 0.5 * immediate + 0.5 * repeated


class CompositeReward:
    """Scores chord-ID progressions (special tokens already stripped)."""

    def __init__(self, id_to_chord: dict[int, str], special_ids: Sequence[int],
                 weights: RewardWeights | None = None,
                 transition_matrix: np.ndarray | None = None,
                 reward_model: Any = None, device: Any = "cpu",
                 min_length: int = 4, max_length: int = 16, pad_id: int = 0) -> None:
        self.id_to_chord = {int(k): v for k, v in id_to_chord.items()}
        self.special_ids = set(int(i) for i in special_ids)
        self.weights = weights or RewardWeights()
        self.transition_matrix = transition_matrix
        self.reward_model = reward_model
        self.device = device
        self.min_length = min_length
        self.max_length = max_length
        self.pad_id = pad_id

    def is_valid(self, ids: Sequence[int]) -> bool:
        return (len(ids) >= self.min_length and len(ids) <= self.max_length
                and all(i in self.id_to_chord and i not in self.special_ids for i in ids))

    def transition_plausibility(self, ids: Sequence[int]) -> float:
        """1 + mean log P(next|current) / log(V), clipped to [0, 1] (uniform = 0)."""
        matrix = self.transition_matrix
        if matrix is None or len(ids) < 2 or max(ids) >= matrix.shape[0]:
            return 0.0
        probs = np.array([matrix[a, b] for a, b in zip(ids[:-1], ids[1:])])
        mean_log = float(np.log(np.clip(probs, 1e-12, 1.0)).mean())
        return float(np.clip(1.0 + mean_log / np.log(matrix.shape[0]), 0.0, 1.0))

    def human_scores(self, sequences: Sequence[Sequence[int]]) -> np.ndarray:
        """Reward-model output in [0, 1]; zeros for empty sequences."""
        scores = np.zeros(len(sequences))
        if self.reward_model is None:
            return scores
        import torch
        from src.models.reward_model import batch_from_id_sequences
        index = [i for i, s in enumerate(sequences) if len(s) > 0]
        if not index:
            return scores
        ids, lengths = batch_from_id_sequences(
            [sequences[i] for i in index], self.pad_id, self.max_length)
        with torch.no_grad():
            values = self.reward_model.reward(ids.to(self.device), lengths.to(self.device))
        scores[index] = values.cpu().numpy()
        return scores

    def score(self, sequences: Sequence[Sequence[int]]) -> dict[str, Any]:
        """Return total rewards and per-component arrays."""
        w = self.weights
        human = self.human_scores(sequences)
        components = {
            "human_preference": human,
            "transition_plausibility": np.array([self.transition_plausibility(s) for s in sequences]),
            "diversity": np.array([diversity_score(s) for s in sequences]),
            "harmonic_coherence": np.array([
                diatonic_consistency([self.id_to_chord.get(i, "?") for i in s]) for s in sequences]),
            "validity": np.array([float(self.is_valid(s)) for s in sequences]),
            "repetition": np.array([repetition_score(s) for s in sequences]),
        }
        weights = {
            "human_preference": w.human_preference if self.reward_model is not None else 0.0,
            "transition_plausibility": w.transition_plausibility if self.transition_matrix is not None else 0.0,
            "diversity": w.diversity,
            "harmonic_coherence": w.harmonic_coherence,
            "validity": w.validity,
        }
        total_weight = sum(weights.values()) or 1.0
        total = sum(weights[k] * components[k] for k in weights) / total_weight
        total = total - w.repetition_penalty * components["repetition"]
        total = np.where(components["validity"] > 0, total, total - 1.0)
        return {"total": np.asarray(total, dtype=np.float32), "components": components}

    def __call__(self, sequences: Sequence[Sequence[int]]) -> np.ndarray:
        return self.score(sequences)["total"]
