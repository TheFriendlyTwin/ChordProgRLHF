"""CSV-backed storage for generated progressions and 0-5 star ratings."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

RATING_COLUMNS = [
    "rating_id",
    "timestamp",
    "progression_id",
    "model_name",
    "progression",
    "rating",
    "user_comment",
]
PROGRESSION_COLUMNS = [
    "progression_id",
    "timestamp",
    "model_name",
    "progression",
    "chord_ids",
    "midi_path",
]
REQUIRED_FEEDBACK_COLUMNS = {"progression", "rating"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_csv(path: str | Path, columns: Sequence[str]) -> pd.DataFrame:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=list(columns))


def append_generated_progression(
    progression: Sequence[str],
    output_path: str | Path = "data/feedback/generated_progressions.csv",
    model_name: str = "rlhf",
    chord_ids: Sequence[int] | None = None,
    midi_path: str | Path | None = None,
) -> str:
    """Store a generated progression and return its progression_id."""
    output_path = Path(output_path)
    progression_id = str(uuid.uuid4())
    row = {
        "progression_id": progression_id,
        "timestamp": _now(),
        "model_name": model_name,
        "progression": " ".join(progression),
        "chord_ids": " ".join(str(int(i)) for i in (chord_ids or [])),
        "midi_path": str(midi_path) if midi_path else "",
    }
    df = _ensure_csv(output_path, PROGRESSION_COLUMNS)
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(output_path, index=False)
    return progression_id


def append_rating(
    progression: Sequence[str],
    rating: float,
    progression_id: str | None = None,
    output_path: str | Path = "data/feedback/user_ratings.csv",
    model_name: str = "rlhf",
    user_comment: str = "",
) -> str:
    """Store a 0-5 star rating for a progression and return its rating_id."""
    output_path = Path(output_path)
    value = float(rating)
    if not 0.0 <= value <= 5.0:
        raise ValueError("Rating must be between 0 and 5.")
    rating_id = str(uuid.uuid4())
    row = {
        "rating_id": rating_id,
        "timestamp": _now(),
        "progression_id": progression_id or "",
        "model_name": model_name,
        "progression": " ".join(progression),
        "rating": value,
        "user_comment": user_comment,
    }
    df = _ensure_csv(output_path, RATING_COLUMNS)
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(output_path, index=False)
    return rating_id


def load_ratings(
    path: str | Path = "data/feedback/user_ratings.csv",
) -> pd.DataFrame:
    """Load ratings and validate required columns."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=RATING_COLUMNS)
    df = pd.read_csv(path)
    missing = REQUIRED_FEEDBACK_COLUMNS - set(df.columns)
    if missing:
        raise KeyError(f"Ratings CSV is missing columns: {sorted(missing)}")
    return df.dropna(subset=["progression", "rating"]).reset_index(drop=True)


def load_generated_progressions(
    path: str | Path = "data/feedback/generated_progressions.csv",
) -> pd.DataFrame:
    """Load generated progressions."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=PROGRESSION_COLUMNS)
    return pd.read_csv(path)


def rating_summary(
    ratings: pd.DataFrame,
    model_column: str = "model_name",
) -> dict[str, Any]:
    """Per-model rating count, mean, and standard deviation."""
    if ratings.empty:
        return {}
    grouped = ratings.groupby(model_column)["rating"]
    return {
        str(name): {
            "count": int(series.count()),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=0)),
        }
        for name, series in grouped
    }


class FeedbackStore:
    """Convenience wrapper around the CSV feedback files."""

    def __init__(
        self,
        ratings_path: str | Path = "data/feedback/user_ratings.csv",
        progressions_path: str | Path = "data/feedback/generated_progressions.csv",
    ) -> None:
        self.ratings_path = Path(ratings_path)
        self.progressions_path = Path(progressions_path)

    def save_progression(
        self, progression: Sequence[str], model_name: str = "rlhf",
        chord_ids: Sequence[int] | None = None,
        midi_path: str | Path | None = None,
    ) -> str:
        return append_generated_progression(
            progression, self.progressions_path, model_name, chord_ids, midi_path)

    def save_rating(
        self, progression: Sequence[str], rating: float,
        progression_id: str | None = None, model_name: str = "rlhf",
        user_comment: str = "",
    ) -> str:
        return append_rating(
            progression, rating, progression_id, self.ratings_path,
            model_name, user_comment)

    def ratings(self) -> pd.DataFrame:
        return load_ratings(self.ratings_path)

    def progressions(self) -> pd.DataFrame:
        return load_generated_progressions(self.progressions_path)

    def summary(self) -> dict[str, Any]:
        return rating_summary(self.ratings())
