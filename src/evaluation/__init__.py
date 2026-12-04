"""Evaluation metrics, model evaluation, and baseline-vs-RLHF comparison."""

from .musical_metrics import (
    MusicalMetrics,
    bigram_novelty,
    chord_coverage,
    diatonic_consistency,
    evaluate_progressions,
    repetition_rate,
    transition_log_likelihood,
    unique_chord_ratio,
)
from .evaluate_baseline import evaluate_baseline
from .evaluate_rlhf import evaluate_rlhf
from .compare_models import compare_models

__all__ = [
    "MusicalMetrics", "bigram_novelty", "chord_coverage",
    "diatonic_consistency", "evaluate_progressions", "repetition_rate",
    "transition_log_likelihood", "unique_chord_ratio",
    "evaluate_baseline", "evaluate_rlhf", "compare_models",
]
