"""Update the PPO policy using newly collected user feedback.

This module re-runs PPO fine-tuning with the latest reward-model checkpoint.
It is a thin orchestration layer around ``src.rl.train_ppo.run_ppo_training``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from src.rl.ppo_trainer import PPOHyperparameters
from src.rl.rewards import RewardWeights
from src.rl.train_ppo import run_ppo_training
from .feedback_store import load_ratings


def update_policy_with_feedback(
    baseline_path: str | Path = "models/baseline/baseline_model.pt",
    vocabulary_path: str | Path = "data/vocab/chord_vocabulary.json",
    transition_matrix_path: str | Path = "data/vocab/transition_matrix.npz",
    reward_model_path: str | Path = "models/reward_model/reward_model.pt",
    output_path: str | Path = "models/ppo/ppo_policy.pt",
    ratings_csv: str | Path = "data/feedback/user_ratings.csv",
    iterations: int = 100,
    learning_rate: float = 0.0001,
    rollout_batch_size: int = 64,
    clip_epsilon: float = 0.2,
    entropy_coefficient: float = 0.01,
    value_loss_coefficient: float = 0.5,
    kl_coefficient: float = 0.1,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    max_progression_length: int = 16,
    min_progression_length: int = 4,
    human_preference_weight: float = 1.0,
    transition_plausibility_weight: float = 0.3,
    diversity_weight: float = 0.2,
    harmonic_coherence_weight: float = 0.2,
    validity_weight: float = 0.5,
    repetition_penalty: float = 0.2,
    device: str | torch.device = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Retrain the PPO policy after new ratings are collected.

    Raises ``ValueError`` if fewer than two valid ratings exist, since the
    reward model cannot be trained from fewer than two examples.
    """
    ratings = load_ratings(ratings_csv)
    if len(ratings) < 2:
        raise ValueError(
            "At least two valid ratings are required before updating the policy."
        )

    torch.manual_seed(seed)
    hyperparameters = PPOHyperparameters(
        learning_rate=learning_rate, gamma=gamma, gae_lambda=gae_lambda,
        clip_epsilon=clip_epsilon, entropy_coefficient=entropy_coefficient,
        value_loss_coefficient=value_loss_coefficient,
        kl_coefficient=kl_coefficient, rollout_batch_size=rollout_batch_size,
        max_length=max_progression_length,
    )
    weights = RewardWeights(
        human_preference=human_preference_weight,
        transition_plausibility=transition_plausibility_weight,
        diversity=diversity_weight,
        harmonic_coherence=harmonic_coherence_weight,
        validity=validity_weight,
        repetition_penalty=repetition_penalty,
    )

    history = run_ppo_training(
        baseline_path=baseline_path, vocabulary_path=vocabulary_path,
        output_path=output_path, transition_matrix_path=transition_matrix_path,
        reward_model_path=reward_model_path, iterations=iterations,
        hyperparameters=hyperparameters, weights=weights,
        device=device,
    )
    return {
        "output_path": str(output_path),
        "n_ratings": int(len(ratings)),
        "iterations": iterations,
        "history": history,
    }
