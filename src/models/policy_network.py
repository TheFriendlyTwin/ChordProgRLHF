"""Actor-critic policy for PPO, initialised from the supervised baseline."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .baseline_generator import (
    BaselineChordGenerator,
    ChordModelConfig,
    mask_logits,
)


class ChordPolicyNetwork(BaselineChordGenerator):
    """GRU policy (actor) with a value head (critic).

    The backbone has the same parameter names as the baseline, so baseline
    weights can be loaded directly with ``from_baseline``.
    """

    def __init__(self, config: ChordModelConfig) -> None:
        super().__init__(config)
        self.value_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(config.hidden_dim // 2, 1),
        )

    @classmethod
    def from_baseline(cls, baseline: BaselineChordGenerator) -> "ChordPolicyNetwork":
        policy = cls(baseline.config)
        policy.load_state_dict(baseline.state_dict(), strict=False)
        return policy

    def reference_copy(self) -> BaselineChordGenerator:
        """Frozen baseline-style copy used for the KL penalty."""
        reference = BaselineChordGenerator(self.config)
        reference.load_state_dict(self.state_dict(), strict=False)
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
        return reference.to(next(self.parameters()).device).eval()

    def act(self, previous_ids: torch.Tensor, hidden: torch.Tensor | None,
            step: int, min_length: int = 4, greedy: bool = False):
        """One environment step. Returns action, log_prob, entropy, value, hidden."""
        features, hidden = self.features(previous_ids.unsqueeze(1), hidden)
        logits = mask_logits(self.output(features), step, min_length, self.config)[:, 0]
        value = self.value_head(features)[:, 0, 0]
        dist = Categorical(logits=logits)
        action = logits.argmax(-1) if greedy else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value, hidden

    @torch.no_grad()
    def rollout(self, batch_size: int, max_length: int | None = None,
                min_length: int = 4, greedy: bool = False) -> dict[str, torch.Tensor]:
        """Sample full episodes (temperature 1). Tensors have shape (batch, time).

        ``mask`` marks valid steps; the <END> action is a valid step and its ID
        should be stripped before scoring or rendering the progression.
        """
        self.eval()
        cfg = self.config
        device = next(self.parameters()).device
        steps = max_length or cfg.max_length
        previous = torch.full((batch_size,), cfg.start_id, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        hidden = None

        actions = torch.full((batch_size, steps), cfg.pad_id, device=device)
        log_probs = torch.zeros(batch_size, steps, device=device)
        values = torch.zeros(batch_size, steps, device=device)
        entropies = torch.zeros(batch_size, steps, device=device)
        mask = torch.zeros(batch_size, steps, dtype=torch.bool, device=device)

        for t in range(steps):
            action, log_prob, entropy, value, hidden = self.act(
                previous, hidden, t, min_length, greedy)
            active = ~finished
            actions[:, t] = torch.where(active, action, actions[:, t])
            log_probs[:, t] = torch.where(active, log_prob, log_probs[:, t])
            values[:, t] = torch.where(active, value, values[:, t])
            entropies[:, t] = torch.where(active, entropy, entropies[:, t])
            mask[:, t] = active
            finished = finished | (action == cfg.end_id)
            previous = action
            if finished.all():
                break
        return {"actions": actions, "log_probs": log_probs, "values": values,
                "entropies": entropies, "mask": mask}

    def evaluate_sequences(self, actions: torch.Tensor, mask: torch.Tensor,
                           min_length: int = 4):
        """Recompute log-probs, entropies and values for stored actions (with grad)."""
        cfg = self.config
        start = torch.full((actions.size(0), 1), cfg.start_id, device=actions.device)
        inputs = torch.cat([start, actions[:, :-1]], dim=1)
        features, _ = self.features(inputs)
        logits = mask_logits(self.output(features), 0, min_length, cfg)
        values = self.value_head(features).squeeze(-1)
        log_p = F.log_softmax(logits, dim=-1)
        action_log_probs = log_p.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        entropy = -(log_p.exp() * log_p).sum(-1)
        zeros = torch.zeros_like(action_log_probs)
        return (torch.where(mask, action_log_probs, zeros),
                torch.where(mask, entropy, zeros),
                torch.where(mask, values, zeros))

    @torch.no_grad()
    def kl_to_reference(self, reference: BaselineChordGenerator, actions: torch.Tensor,
                        mask: torch.Tensor, min_length: int = 4) -> torch.Tensor:
        """Per-step KL(policy || reference) over valid steps, shape (batch, time)."""
        cfg = self.config
        start = torch.full((actions.size(0), 1), cfg.start_id, device=actions.device)
        inputs = torch.cat([start, actions[:, :-1]], dim=1)
        policy_logits = mask_logits(self(inputs)[0], 0, min_length, cfg)
        reference_logits = mask_logits(reference(inputs)[0], 0, min_length, cfg)
        log_p = F.log_softmax(policy_logits, dim=-1)
        log_q = F.log_softmax(reference_logits, dim=-1)
        kl = (log_p.exp() * (log_p - log_q)).sum(-1)
        return torch.where(mask, kl, torch.zeros_like(kl))


def save_policy(policy: ChordPolicyNetwork, path: str | Path) -> Path:
    from dataclasses import asdict
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(policy.config), "state_dict": policy.state_dict()}, path)
    return path


def load_policy(path: str | Path, device: torch.device | str = "cpu") -> ChordPolicyNetwork:
    checkpoint = torch.load(path, map_location=device)
    policy = ChordPolicyNetwork(ChordModelConfig(**checkpoint["config"]))
    policy.load_state_dict(checkpoint["state_dict"])
    return policy.to(device)
