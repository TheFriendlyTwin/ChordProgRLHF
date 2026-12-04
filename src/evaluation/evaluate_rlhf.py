"""Evaluate the RLHF policy on the test split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.models.baseline_generator import ChordModelConfig, load_baseline
from src.models.policy_network import ChordPolicyNetwork, load_policy
from src.evaluation.musical_metrics import evaluate_progressions


def _load_vocabulary(path: str | Path) -> dict[str, int]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    mapping = data.get("chord_to_id", data)
    return {str(k): int(v) for k, v in mapping.items()}


def _load_transition_matrix(path: str | Path) -> np.ndarray:
    return np.load(path, allow_pickle=True)["transition_matrix"]


def evaluate_rlhf(
    policy_path: str | Path = "models/ppo/ppo_policy.pt",
    vocabulary_path: str | Path = "data/vocab/chord_vocabulary.json",
    transition_matrix_path: str | Path = "data/vocab/transition_matrix.npz",
    test_csv: str | Path = "data/processed/test.csv",
    output_path: str | Path = "outputs/evaluation/rlhf_metrics.csv",
    n_progressions: int = 100,
    min_length: int = 4,
    max_length: int = 16,
    temperature: float = 1.0,
    top_k: int | None = 20,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Generate progressions from the RLHF policy and compute musical metrics."""
    torch.manual_seed(seed)
    chord_to_id = _load_vocabulary(vocabulary_path)
    id_to_chord = {i: c for c, i in chord_to_id.items()}
    matrix = _load_transition_matrix(transition_matrix_path)

    policy: ChordPolicyNetwork = load_policy(policy_path, device)
    config: ChordModelConfig = policy.config

    generated_ids = policy.generate(
        num_sequences=n_progressions, max_length=max_length,
        min_length=min_length, temperature=temperature, top_k=top_k)

    progressions = [
        [id_to_chord[i] for i in ids if i in id_to_chord]
        for ids in generated_ids
    ]

    metrics = evaluate_progressions(
        progressions=progressions,
        vocabulary=list(chord_to_id.keys()),
        transition_matrix=matrix,
        chord_to_id=chord_to_id,
        min_length=min_length,
        max_length=max_length,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics.to_dict()]).to_csv(output_path, index=False)

    return {"metrics": metrics.to_dict(), "progressions": progressions,
            "output_path": str(output_path)}
