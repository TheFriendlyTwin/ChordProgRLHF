"""Smoke tests for the Streamlit application helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"


def _load_streamlit_app():
    spec = importlib.util.spec_from_file_location(
        "streamlit_app",
        APP_PATH,
    )

    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {APP_PATH}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_streamlit_app_file_exists() -> None:
    assert APP_PATH.exists()


def test_streamlit_app_imports_successfully() -> None:
    module = _load_streamlit_app()

    assert module is not None
    assert callable(module.main)


def test_progression_to_string() -> None:
    module = _load_streamlit_app()

    progression = ["C", "G", "Am", "F"]
    formatted = module.progression_to_string(progression)

    assert formatted == "C | G | Am | F"


def test_validate_progression_returns_list() -> None:
    module = _load_streamlit_app()

    errors = module.validate_progression(["C", "G", "Am"])

    assert isinstance(errors, list)


def test_default_config_contains_required_paths() -> None:
    module = _load_streamlit_app()

    config = module.DEFAULT_CONFIG

    assert "paths" in config
    assert "generation" in config
    assert "midi" in config

    assert "vocabulary" in config["paths"]
    assert "baseline_checkpoint" in config["paths"]
    assert "policy_checkpoint" in config["paths"]
    assert "feedback_progressions" in config["paths"]
    assert "feedback_ratings" in config["paths"]
