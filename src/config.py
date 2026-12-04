"""Configuration loading utilities for the chord-progression RLHF project."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    """Configuration for data preparation and dataset loading."""

    raw_path: str = "data/raw/chordonomicon/chordonomicon.csv"
    interim_path: str = "data/interim/chordonomicon_clean.csv"
    processed_dir: str = "data/processed"
    vocab_dir: str = "data/vocab"

    chord_column: str = "chord_sequence"
    genre_column: str = "main_genre"
    output_sequence_column: str = "chord_sequence_without_bass"

    min_progression_length: int = 2
    min_chord_frequency: int = 10

    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    random_state: int = 42


@dataclass
class ModelConfig:
    """Configuration for the supervised baseline model."""

    embedding_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.2

    batch_size: int = 64
    learning_rate: float = 0.001
    epochs: int = 20
    max_sequence_length: int = 16

    checkpoint_path: str = "models/baseline/baseline_model.pt"
    history_path: str = "models/baseline/training_history.json"


@dataclass
class RewardModelConfig:
    """Configuration for the human-feedback reward model."""

    embedding_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.2

    batch_size: int = 32
    learning_rate: float = 0.0005
    epochs: int = 20
    max_sequence_length: int = 16

    checkpoint_path: str = "models/reward_model/reward_model.pt"
    history_path: str = "models/reward_model/training_history.json"


@dataclass
class PPOConfig:
    """Configuration for PPO-based RLHF training."""

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_loss_coefficient: float = 0.5

    learning_rate: float = 3e-4
    batch_size: int = 64
    epochs_per_update: int = 4
    max_progression_length: int = 16
    total_timesteps: int = 100000

    policy_path: str = "models/ppo/ppo_policy.zip"
    value_path: str = "models/ppo/ppo_value.zip"
    log_dir: str = "models/ppo/training_logs"


@dataclass
class RewardConfig:
    """Configuration for the composite reward function."""

    human_preference_weight: float = 1.0
    transition_plausibility_weight: float = 0.3
    diversity_weight: float = 0.2
    harmonic_coherence_weight: float = 0.2
    validity_weight: float = 0.5

    kl_divergence_weight: float = 0.1
    repetition_penalty: float = 0.2


@dataclass
class MIDIConfig:
    """Configuration for MIDI generation."""

    output_dir: str = "outputs/midi/generated_progressions"
    tempo: int = 100
    beats_per_chord: int = 2
    ticks_per_beat: int = 480
    program: int = 0


@dataclass
class FeedbackConfig:
    """Configuration for user feedback collection."""

    ratings_path: str = "data/feedback/user_ratings.csv"
    progressions_path: str = "data/feedback/generated_progressions.csv"
    minimum_ratings_per_progression: int = 1


@dataclass
class EvaluationConfig:
    """Configuration for evaluation outputs."""

    output_dir: str = "outputs/evaluation"
    figures_dir: str = "outputs/figures"
    baseline_metrics_path: str = "outputs/evaluation/baseline_metrics.csv"
    rlhf_metrics_path: str = "outputs/evaluation/rlhf_metrics.csv"
    comparison_report_path: str = "outputs/evaluation/comparison_report.md"


@dataclass
class AppConfig:
    """Top-level application configuration."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    reward_model: RewardModelConfig = field(default_factory=RewardModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    midi: MIDIConfig = field(default_factory=MIDIConfig)
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    seed: int = 42
    device: str = "auto"


def _update_dataclass(instance: Any, values: dict) -> None:
    """Recursively update a dataclass instance from a dictionary."""
    if not isinstance(values, dict):
        return

    for key, value in values.items():
        if not hasattr(instance, key):
            continue

        current_value = getattr(instance, key)

        if hasattr(current_value, "__dataclass_fields__") and isinstance(value, dict):
            _update_dataclass(current_value, value)
        else:
            setattr(instance, key, value)


def load_config(
    config_path: str | Path = "config.yaml",
) -> AppConfig:
    """Load application configuration from a YAML file.

    Missing keys retain their defaults, allowing the YAML file to contain
    only the settings that need to be overridden.
    """
    config_path = Path(config_path)

    config = AppConfig()

    if not config_path.exists():
        return config

    with config_path.open("r", encoding="utf-8") as file:
        values = yaml.safe_load(file) or {}

    _update_dataclass(config, values)

    return config


def save_config(
    config: AppConfig,
    output_path: str | Path = "config.yaml",
) -> Path:
    """Save an AppConfig object to a YAML file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def to_dict(obj: Any) -> Any:
        if hasattr(obj, "__dataclass_fields__"):
            return {
                key: to_dict(value)
                for key, value in obj.__dict__.items()
            }

        return obj

    with output_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(
            to_dict(config),
            file,
            sort_keys=False,
            allow_unicode=True,
        )

    return output_path
