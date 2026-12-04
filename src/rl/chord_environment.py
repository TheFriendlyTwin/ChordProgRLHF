"""Batched chord-generation environment with sequence-level terminal reward."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import torch

from src.models.baseline_generator import ChordModelConfig

INVALID_ACTION_REWARD = -1.0


class ChordEnvironment:
    """State = chords so far; action = next chord ID (or <END>).

    Rewards are given once, when an episode ends. ``reward_fn`` receives a list
    of chord-ID lists (special tokens stripped) and returns one reward each,
    e.g. ``CompositeReward``.
    """

    def __init__(self, config: ChordModelConfig,
                 reward_fn: Callable[[Sequence[Sequence[int]]], Any],
                 min_length: int = 4, max_length: int = 16,
                 device: torch.device | str = "cpu") -> None:
        self.config = config
        self.reward_fn = reward_fn
        self.min_length = min_length
        self.max_length = max_length
        self.device = torch.device(device)
        self.special_ids = {config.pad_id, config.start_id, config.end_id, config.unk_id}
        self._sequences: list[list[int]] = []
        self._done = torch.zeros(0, dtype=torch.bool)
        self._step = 0

    def valid_action_mask(self, step: int | None = None) -> torch.Tensor:
        """Boolean mask over the vocabulary of legal actions at ``step``."""
        step = self._step if step is None else step
        mask = torch.ones(self.config.vocab_size, dtype=torch.bool)
        mask[[self.config.pad_id, self.config.start_id, self.config.unk_id]] = False
        if step < self.min_length:
            mask[self.config.end_id] = False
        return mask

    def reset(self, batch_size: int) -> torch.Tensor:
        self._sequences = [[] for _ in range(batch_size)]
        self._done = torch.zeros(batch_size, dtype=torch.bool)
        self._step = 0
        return torch.full((batch_size,), self.config.start_id, device=self.device)

    def step(self, actions: torch.Tensor):
        """Apply one action per episode. Returns (previous_ids, rewards, done, info)."""
        legal = self.valid_action_mask().to(actions.device)
        newly_done: list[int] = []
        invalid = 0
        for i, action in enumerate(actions.tolist()):
            if self._done[i]:
                continue
            if not legal[action]:
                self._done[i] = True
                newly_done.append(-i - 1)  # negative marker = invalid action
                invalid += 1
            elif action == self.config.end_id:
                self._done[i] = True
                newly_done.append(i)
            else:
                self._sequences[i].append(action)
        self._step += 1
        if self._step >= self.max_length:
            for i in range(len(self._sequences)):
                if not self._done[i]:
                    self._done[i] = True
                    newly_done.append(i)

        rewards = torch.zeros(len(self._sequences))
        valid_indices = [i for i in newly_done if i >= 0]
        if valid_indices:
            scores = self.reward_fn([self._sequences[i] for i in valid_indices])
            rewards[valid_indices] = torch.as_tensor(scores, dtype=torch.float32)
        for marker in newly_done:
            if marker < 0:
                rewards[-marker - 1] = INVALID_ACTION_REWARD
        return actions, rewards.to(self.device), self._done.clone().to(self.device), {"invalid_actions": invalid}

    def extract_progressions(self, rollout: dict[str, torch.Tensor]) -> list[list[int]]:
        """Chord-ID lists from a policy rollout (valid steps only, specials removed)."""
        progressions = []
        for actions, mask in zip(rollout["actions"].tolist(), rollout["mask"].tolist()):
            progressions.append([a for a, m in zip(actions, mask)
                                 if m and a not in self.special_ids])
        return progressions

    def score_rollout(self, rollout: dict[str, torch.Tensor]) -> tuple[torch.Tensor, list[list[int]]]:
        """Sequence-level rewards (batch,) and the extracted progressions."""
        progressions = self.extract_progressions(rollout)
        rewards = torch.as_tensor(self.reward_fn(progressions), dtype=torch.float32)
        return rewards.to(rollout["actions"].device), progressions
