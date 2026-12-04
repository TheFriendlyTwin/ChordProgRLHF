"""General utility functions for the chord-progression RLHF project."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device: str = "auto") -> torch.device:
    """Return an available PyTorch device.

    Parameters
    ----------
    device:
        One of ``auto``, ``cpu``, ``cuda``, or ``mps``.
    """
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    return torch.device(device)


def ensure_directory(path: str | Path) -> Path:
    """Create a directory and its parents if they do not already exist."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    return path


def save_json(
    data: Any,
    path: str | Path,
    indent: int = 2,
) -> Path:
    """Save a Python object as a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=indent,
            ensure_ascii=False,
        )

    return path


def load_json(path: str | Path) -> Any:
    """Load a JSON file."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def chunks(
    sequence: Sequence[Any],
    chunk_size: int,
) -> Iterable[Sequence[Any]]:
    """Yield successive fixed-size chunks from a sequence."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    for start in range(0, len(sequence), chunk_size):
        yield sequence[start : start + chunk_size]


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format a proportion as a percentage string."""
    return f"{value * 100:.{decimals}f}%"


def count_unique_items(items: Iterable[Any]) -> int:
    """Count the number of unique items in an iterable."""
    return len(set(items))


def repetition_rate(items: Sequence[Any], n: int = 2) -> float:
    """Calculate the proportion of repeated n-grams in a sequence.

    A repetition rate of 0 means every n-gram is unique.
    A repetition rate closer to 1 means many repeated n-grams.
    """
    if len(items) < n:
        return 0.0

    n_grams = [
        tuple(items[index : index + n])
        for index in range(len(items) - n + 1)
    ]

    if not n_grams:
        return 0.0

    unique_n_grams = len(set(n_grams))

    return 1.0 - (unique_n_grams / len(n_grams))


def safe_divide(
    numerator: float,
    denominator: float,
    default: float = 0.0,
) -> float:
    """Divide two numbers safely, returning a default value if needed."""
    if denominator == 0:
        return default

    return numerator / denominator


def clip_value(
    value: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    """Clip a value between a minimum and maximum."""
    return max(minimum, min(maximum, value))
