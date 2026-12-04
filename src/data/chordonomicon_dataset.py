"""PyTorch dataset for chord-progression sequence modelling."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from .cleaning import load_vocabulary


class ChordonomiconDataset(Dataset):
    """Dataset for supervised next-chord prediction.

    Each item returns:

        input_ids: chord IDs before the target chord
        target_id: ID of the next chord
    """

    def __init__(
        self,
        csv_path: str | Path,
        vocabulary_path: str | Path,
        sequence_column: str = "chord_sequence_without_bass",
        max_length: int = 16,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.vocabulary_path = Path(vocabulary_path)
        self.sequence_column = sequence_column
        self.max_length = max_length

        self.df = pd.read_csv(self.csv_path)
        self.vocabulary = load_vocabulary(self.vocabulary_path)

        self.chord_to_id = self.vocabulary["chord_to_id"]
        self.pad_id = self.chord_to_id["<PAD>"]
        self.start_id = self.chord_to_id["<START>"]
        self.end_id = self.chord_to_id["<END>"]
        self.unk_id = self.chord_to_id["<UNK>"]

    def __len__(self) -> int:
        return len(self.df)

    def _encode_progression(self, progression: list[str]) -> list[int]:
        chord_ids = [
            self.chord_to_id.get(chord, self.unk_id)
            for chord in progression
        ]

        return [self.start_id] + chord_ids + [self.end_id]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        progression = self.df.iloc[index][self.sequence_column]

        if isinstance(progression, str):
            progression = json.loads(progression)

        if not isinstance(progression, list):
            progression = []

        encoded = self._encode_progression(progression)

        if len(encoded) < 2:
            input_ids = [self.start_id]
            target_id = self.end_id
        else:
            input_ids = encoded[:-1]
            target_id = encoded[-1]

        input_ids = input_ids[-self.max_length:]

        input_tensor = torch.tensor(input_ids, dtype=torch.long)
        target_tensor = torch.tensor(target_id, dtype=torch.long)

        return input_tensor, target_tensor


def collate_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch of variable-length chord sequences."""
    input_sequences, targets = zip(*batch)

    max_length = max(sequence.size(0) for sequence in input_sequences)

    padded_inputs = torch.full(
        (len(input_sequences), max_length),
        pad_id,
        dtype=torch.long,
    )

    for row_index, sequence in enumerate(input_sequences):
        padded_inputs[row_index, : sequence.size(0)] = sequence

    targets = torch.stack(targets)

    return padded_inputs, targets
