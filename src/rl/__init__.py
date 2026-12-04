"""Reinforcement-learning components (environment, rewards, PPO)."""

from .chord_environment import ChordEnvironment
from .ppo_trainer import PPOHyperparameters, PPOTrainer
from .rewards import CompositeReward, RewardWeights
from .train_ppo import run_ppo_training

__all__ = [
    "ChordEnvironment",
    "CompositeReward",
    "PPOHyperparameters",
    "PPOTrainer",
    "RewardWeights",
    "run_ppo_training",
]
