"""Neural models for chord-progression generation and RLHF."""

from .baseline_generator import (
    BaselineChordGenerator,
    ChordModelConfig,
    ProgressionSequenceDataset,
    collate_sequences,
    decode_ids,
    evaluate_loss,
    load_baseline,
    parse_progression,
    save_baseline,
    train_baseline,
)
from .policy_network import ChordPolicyNetwork, load_policy, save_policy
from .reward_model import (
    ChordRewardModel,
    RatingDataset,
    RewardNetworkConfig,
    batch_from_id_sequences,
    collate_ratings,
    evaluate_reward_model,
    load_reward_model,
    reward_model_loss,
    save_reward_model,
)

__all__ = [
    "BaselineChordGenerator", "ChordModelConfig", "ProgressionSequenceDataset",
    "collate_sequences", "decode_ids", "evaluate_loss", "load_baseline",
    "parse_progression", "save_baseline", "train_baseline",
    "ChordPolicyNetwork", "load_policy", "save_policy",
    "ChordRewardModel", "RatingDataset", "RewardNetworkConfig",
    "batch_from_id_sequences", "collate_ratings", "evaluate_reward_model",
    "load_reward_model", "reward_model_loss", "save_reward_model",
]
