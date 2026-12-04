"""Tests for the reward model."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.reward_model import RewardModel


@pytest.fixture
def vocabulary_size() -> int:
    return 10


@pytest.fixture
def pad_index() -> int:
    return 0


def test_reward_model_output_shape(vocabulary_size, pad_index) -> None:
    model = RewardModel(
        vocab_size=vocabulary_size,
        embedding_dim=16,
        hidden_dim=32,
        num_layers=1,
        dropout=0.0,
        pad_index=pad_index,
    )

    inputs = torch.tensor([[1, 2, 3]], dtype=torch.long)
    output = model(inputs)

    assert output.shape == (1, 1)


def test_reward_model_accepts_batch(vocabulary_size, pad_index) -> None:
    model = RewardModel(
        vocab_size=vocabulary_size,
        embedding_dim=16,
        hidden_dim=32,
        num_layers=1,
        dropout=0.0,
        pad_index=pad_index,
    )

    inputs = torch.tensor(
        [
            [1, 2, 3],
            [4, 5, 0],
        ],
        dtype=torch.long,
    )

    output = model(inputs)

    assert output.shape == (2, 1)


def test_reward_model_forward_pass_is_differentiable(
    vocabulary_size,
    pad_index,
) -> None:
    model = RewardModel(
        vocab_size=vocabulary_size,
        embedding_dim=16,
        hidden_dim=32,
        num_layers=1,
        dropout=0.0,
        pad_index=pad_index,
    )

    inputs = torch.tensor([[1, 2, 3]], dtype=torch.long)
    output = model(inputs)
    loss = output.square().mean()

    loss.backward()

    assert model.parameters() is not None


def test_reward_model_handles_empty_sequence(vocabulary_size, pad_index) -> None:
    model = RewardModel(
        vocab_size=vocabulary_size,
        embedding_dim=16,
        hidden_dim=32,
        num_layers=1,
        dropout=0.0,
        pad_index=pad_index,
    )

    inputs = torch.empty((1, 0), dtype=torch.long)

    with pytest.raises((RuntimeError, ValueError, IndexError)):
        model(inputs)
