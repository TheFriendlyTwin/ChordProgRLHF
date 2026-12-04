"""PPO with GAE, a value head, and a per-step KL penalty to the baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from src.models.policy_network import ChordPolicyNetwork
from .chord_environment import ChordEnvironment


@dataclass
class PPOHyperparameters:
    learning_rate: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_loss_coefficient: float = 0.5
    kl_coefficient: float = 0.1
    epochs_per_update: int = 4
    minibatch_size: int = 32
    rollout_batch_size: int = 64
    max_length: int = 16
    min_length: int = 4
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.05

    @classmethod
    def from_app_config(cls, app_config: Any) -> "PPOHyperparameters":
        """Map ``AppConfig`` (src/config.py) onto PPO hyperparameters."""
        ppo = app_config.ppo
        return cls(
            learning_rate=ppo.learning_rate, gamma=ppo.gamma, gae_lambda=ppo.gae_lambda,
            clip_epsilon=ppo.clip_epsilon, entropy_coefficient=ppo.entropy_coefficient,
            value_loss_coefficient=ppo.value_loss_coefficient,
            kl_coefficient=app_config.reward.kl_divergence_weight,
            epochs_per_update=ppo.epochs_per_update, minibatch_size=ppo.batch_size,
            max_length=ppo.max_progression_length,
        )


class PPOTrainer:
    """Optimises a ``ChordPolicyNetwork`` against an environment's reward.

    The policy stays in eval mode (dropout off) so old and new log-probs are
    comparable; gradients are still computed.
    """

    def __init__(self, policy: ChordPolicyNetwork, environment: ChordEnvironment,
                 hyperparameters: PPOHyperparameters | None = None,
                 reference: nn.Module | None = None,
                 device: torch.device | str = "cpu") -> None:
        self.policy = policy.to(device)
        self.environment = environment
        self.hp = hyperparameters or PPOHyperparameters()
        self.device = torch.device(device)
        self.reference = (reference or policy.reference_copy()).to(self.device).eval()
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.hp.learning_rate)
        self.history: list[dict[str, float]] = []

    def compute_advantages(self, sequence_rewards: torch.Tensor, kl: torch.Tensor,
                           values: torch.Tensor, mask: torch.Tensor):
        """Token rewards = -beta*KL at every step + terminal reward at the last step."""
        hp = self.hp
        maskf = mask.float()
        rewards = -hp.kl_coefficient * kl * maskf
        last = (mask.sum(1) - 1).clamp(min=0)
        rewards[torch.arange(rewards.size(0)), last] += sequence_rewards

        steps = rewards.size(1)
        advantages = torch.zeros_like(rewards)
        gae = torch.zeros(rewards.size(0), device=rewards.device)
        for t in reversed(range(steps)):
            if t + 1 < steps:
                next_value, non_terminal = values[:, t + 1], maskf[:, t + 1]
            else:
                next_value, non_terminal = torch.zeros_like(gae), torch.zeros_like(gae)
            delta = rewards[:, t] + hp.gamma * next_value * non_terminal - values[:, t]
            gae = delta + hp.gamma * hp.gae_lambda * non_terminal * gae
            advantages[:, t] = gae * maskf[:, t]
        returns = advantages + values * maskf
        return advantages, returns

    def collect(self) -> dict[str, Any]:
        """Sample episodes, score them, and compute advantages."""
        hp = self.hp
        self.policy.eval()
        rollout = self.policy.rollout(hp.rollout_batch_size, hp.max_length, hp.min_length)
        rewards, progressions = self.environment.score_rollout(rollout)
        kl = self.policy.kl_to_reference(
            self.reference, rollout["actions"], rollout["mask"], hp.min_length)
        advantages, returns = self.compute_advantages(
            rewards, kl, rollout["values"], rollout["mask"])
        valid = advantages[rollout["mask"]]
        advantages = (advantages - valid.mean()) / (valid.std() + 1e-8) * rollout["mask"].float()
        return {**rollout, "advantages": advantages, "returns": returns,
                "sequence_rewards": rewards, "kl": kl, "progressions": progressions}

    def update(self, batch: dict[str, Any]) -> dict[str, float]:
        hp = self.hp
        self.policy.eval()
        size = batch["actions"].size(0)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}
        updates = 0
        for _ in range(hp.epochs_per_update):
            order = torch.randperm(size, device=self.device)
            stop = False
            for start in range(0, size, hp.minibatch_size):
                idx = order[start:start + hp.minibatch_size]
                mask = batch["mask"][idx]
                maskf = mask.float()
                denom = maskf.sum().clamp(min=1.0)
                new_logp, entropy, new_values = self.policy.evaluate_sequences(
                    batch["actions"][idx], mask, hp.min_length)
                log_ratio = (new_logp - batch["log_probs"][idx]) * maskf
                ratio = log_ratio.exp()
                adv = batch["advantages"][idx]
                surrogate = torch.min(
                    ratio * adv,
                    torch.clamp(ratio, 1 - hp.clip_epsilon, 1 + hp.clip_epsilon) * adv)
                policy_loss = -(surrogate * maskf).sum() / denom
                value_loss = (((new_values - batch["returns"][idx]) ** 2) * maskf).sum() / denom
                entropy_mean = (entropy * maskf).sum() / denom
                loss = (policy_loss + hp.value_loss_coefficient * value_loss
                        - hp.entropy_coefficient * entropy_mean)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), hp.max_grad_norm)
                self.optimizer.step()

                approx_kl = (((ratio - 1) - log_ratio) * maskf).sum().item() / denom.item()
                for key, value in (("policy_loss", policy_loss), ("value_loss", value_loss),
                                   ("entropy", entropy_mean)):
                    stats[key] += value.item()
                stats["approx_kl"] += approx_kl
                updates += 1
                if hp.target_kl is not None and approx_kl > 1.5 * hp.target_kl:
                    stop = True
                    break
            if stop:
                break
        return {k: v / max(updates, 1) for k, v in stats.items()}

    def train_iteration(self) -> dict[str, float]:
        batch = self.collect()
        stats = self.update(batch)
        mask = batch["mask"]
        stats.update({
            "mean_reward": batch["sequence_rewards"].mean().item(),
            "mean_kl_to_reference": (batch["kl"].sum() / mask.sum().clamp(min=1)).item(),
            "mean_length": batch["progressions"] and sum(map(len, batch["progressions"])) / len(batch["progressions"]),
        })
        stats["iteration"] = len(self.history) + 1
        self.history.append(stats)
        return stats
