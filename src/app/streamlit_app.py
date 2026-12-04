"""Streamlit application for generating, playing, rating, and storing chord progressions.

Run from the project root:

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feedback.feedback_store import (
    append_generated_progression,
    append_rating,
)
from src.midi.chord_parser import parse_chord
from src.midi.midi_generator import save_progression_midi
from src.midi.midi_player import render_midi_player
from src.models.baseline_generator import BaselineGenerator
from src.models.policy_network import PolicyNetwork
from src.utils import load_json

st.set_page_config(
    page_title="Chord Progression RLHF",
    page_icon=":musical_keyboard:",
    layout="wide",
)

DEFAULT_CONFIG = {
    "paths": {
        "vocabulary": "data/vocab/chord_vocabulary.json",
        "baseline_checkpoint": "models/baseline/baseline_model.pt",
        "policy_checkpoint": "models/rlhf/policy_model.pt",
        "feedback_progressions": "data/feedback/generated_progressions.csv",
        "feedback_ratings": "data/feedback/user_ratings.csv",
        "midi_output": "data/midi",
    },
    "generation": {
        "default_length": 8,
        "max_length": 16,
        "temperature": 1.0,
        "top_k": 0,
    },
    "midi": {
        "tempo": 100,
        "beats_per_chord": 2,
    },
}

SPECIAL_TOKENS = {"<PAD>", "<UNK>", "<START>", "<END>"}


@st.cache_resource(show_spinner="Loading vocabulary...")
def load_vocabulary(path: str) -> dict[str, Any]:
    """Load and cache the chord vocabulary."""
    return load_json(path)


@st.cache_resource(show_spinner="Loading model...")
def load_model(model_type: str, checkpoint_path: str, vocab_size: int):
    """Load either the baseline generator or the RLHF policy."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model_type == "baseline":
        model = BaselineGenerator(vocab_size=vocab_size)
    elif model_type == "rlhf":
        model = PolicyNetwork(vocab_size=vocab_size)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict)
        st.toast(f"Loaded {model_type} checkpoint.", icon="✅")
    else:
        st.warning(
            f"No checkpoint found at `{checkpoint_path}`. "
            "A randomly initialised model will be used."
        )

    model.to(device)
    model.eval()
    return model, device


def load_config() -> dict[str, Any]:
    """Load config.yaml if available, otherwise use default settings."""
    config_path = PROJECT_ROOT / "config.yaml"

    if config_path.exists():
        try:
            import yaml

            with config_path.open("r", encoding="utf-8") as file:
                loaded = yaml.safe_load(file) or {}

            for section, values in DEFAULT_CONFIG.items():
                loaded.setdefault(section, {})
                for key, value in values.items():
                    loaded[section].setdefault(key, value)

            return loaded

        except Exception as error:
            st.warning(f"Could not load config.yaml: {error}")

    return DEFAULT_CONFIG.copy()


def generate_progression(
    model: torch.nn.Module,
    vocabulary: dict[str, Any],
    seed_chord: str,
    length: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> list[str]:
    """Generate a chord progression using the selected model."""
    itos = vocabulary["itos"]
    stoi = vocabulary["stoi"]

    if seed_chord not in stoi:
        raise ValueError(
            f"Seed chord `{seed_chord}` is not in the vocabulary. "
            "Choose a chord from the sidebar."
        )

    generated = [stoi[seed_chord]]

    with torch.no_grad():
        for _ in range(length - 1):
            input_tensor = torch.tensor(
                [generated], dtype=torch.long, device=device
            )

            logits = model(input_tensor)
            next_logits = logits[:, -1, :] / max(temperature, 1e-6)

            if top_k > 0:
                k = min(top_k, next_logits.size(-1))
                top_values, _ = torch.topk(next_logits, k=k)
                threshold = top_values[:, -1].unsqueeze(-1)
                next_logits = next_logits.masked_fill(
                    next_logits < threshold,
                    float("-inf"),
                )

            probabilities = torch.softmax(next_logits, dim=-1)
            next_index = int(
                torch.multinomial(probabilities, num_samples=1).item()
            )
            next_token = itos[next_index]

            if next_token == "<END>":
                break

            if next_token in SPECIAL_TOKENS:
                continue

            generated.append(next_index)

    return [itos[index] for index in generated]


def progression_to_string(progression: list[str]) -> str:
    """Format a chord progression for display."""
    return " | ".join(progression)


def validate_progression(progression: list[str]) -> list[str]:
    """Return parsing errors for chords that cannot be converted to MIDI."""
    errors = []

    for chord in progression:
        try:
            parse_chord(chord)
        except Exception as error:
            errors.append(f"{chord}: {error}")

    return errors


def main() -> None:
    config = load_config()
    paths = config["paths"]
    generation_config = config["generation"]
    midi_config = config["midi"]

    st.title("Chord Progression Generation with RLHF")
    st.markdown(
        "Generate chord progressions, listen to the MIDI rendering, and rate them "
        "from 0 to 5 stars. Your ratings are stored for reward-model training."
    )

    vocabulary_path = PROJECT_ROOT / paths["vocabulary"]

    if not vocabulary_path.exists():
        st.error(
            f"Chord vocabulary not found: `{vocabulary_path}`.\n\n"
            "Run `python scripts/prepare_data.py` first."
        )
        return

    vocabulary = load_vocabulary(str(vocabulary_path))
    itos = vocabulary["itos"]
    chord_options = [
        token for token in itos if token not in SPECIAL_TOKENS
    ]

    if not chord_options:
        st.error("The vocabulary contains no playable chord labels.")
        return

    with st.sidebar:
        st.header("Generation settings")

        model_type = st.radio(
            "Model",
            options=["baseline", "rlhf"],
            format_func=lambda value: {
                "baseline": "Baseline GRU",
                "rlhf": "RLHF policy",
            }[value],
            help="Choose the supervised baseline or the PPO/RLHF-trained policy.",
        )

        if model_type == "baseline":
            checkpoint_path = str(
                PROJECT_ROOT / paths["baseline_checkpoint"]
            )
        else:
            checkpoint_path = str(PROJECT_ROOT / paths["policy_checkpoint"])

        seed_chord = st.selectbox(
            "Starting chord",
            options=chord_options,
            index=chord_options.index("C") if "C" in chord_options else 0,
        )

        length = st.slider(
            "Progression length",
            min_value=2,
            max_value=int(generation_config["max_length"]),
            value=int(generation_config["default_length"]),
        )

        temperature = st.slider(
            "Temperature",
            min_value=0.1,
            max_value=2.0,
            value=float(generation_config["temperature"]),
            step=0.05,
            help="Higher values create more varied, less predictable progressions.",
        )

        top_k = st.slider(
            "Top-k sampling",
            min_value=0,
            max_value=min(50, len(chord_options)),
            value=int(generation_config["top_k"]),
            help="Set to 0 to disable top-k filtering.",
        )

        tempo = st.slider(
            "MIDI tempo (BPM)",
            min_value=50,
            max_value=200,
            value=int(midi_config["tempo"]),
        )

        beats_per_chord = st.slider(
            "Beats per chord",
            min_value=1,
            max_value=4,
            value=int(midi_config["beats_per_chord"]),
        )

        generate_button = st.button(
            "Generate progression",
            use_container_width=True,
        )

    model, device = load_model(
        model_type=model_type,
        checkpoint_path=checkpoint_path,
        vocab_size=len(itos),
    )

    if generate_button or "current_progression" not in st.session_state:
        try:
            progression = generate_progression(
                model=model,
                vocabulary=vocabulary,
                seed_chord=seed_chord,
                length=length,
                temperature=temperature,
                top_k=top_k,
                device=device,
            )

            st.session_state["current_progression"] = progression
            st.session_state["current_model_type"] = model_type
            st.session_state["generation_saved"] = False
            st.session_state["rating_saved"] = False

        except Exception as error:
            st.error(f"Generation failed: {error}")
            return

    progression = st.session_state.get("current_progression", [])

    if not progression:
        st.info("Press **Generate progression** to create a chord sequence.")
        return

    st.subheader("Generated progression")
    st.markdown(f"### {progression_to_string(progression)}")
    st.caption(
        f"Model: `{st.session_state.get('current_model_type', model_type)}`"
    )

    parsing_errors = validate_progression(progression)

    if parsing_errors:
        st.warning(
            "Some chords could not be parsed for MIDI rendering:\n\n"
            + "\n".join(f"- {error}" for error in parsing_errors)
        )

    midi_dir = PROJECT_ROOT / paths["midi_output"]
    midi_dir.mkdir(parents=True, exist_ok=True)
    midi_path = midi_dir / "latest_progression.mid"

    try:
        saved_midi_path = save_progression_midi(
            progression=progression,
            output_path=midi_path,
            tempo=tempo,
            beats_per_chord=beats_per_chord,
        )

        render_midi_player(
            midi_path=saved_midi_path,
            label="Generated chord progression",
            key="generated_progression_player",
        )

    except Exception as error:
        st.error(f"MIDI generation or playback failed: {error}")
        saved_midi_path = None

    st.subheader("Rate this progression")
    rating = st.slider(
        "Overall musical quality",
        min_value=0,
        max_value=5,
        value=3,
        help="0 = very poor, 5 = excellent.",
    )

    user_comment = st.text_input(
        "Optional comment",
        placeholder="e.g. nice ending, but too repetitive",
    )

    col_save_generation, col_save_rating = st.columns(2)

    with col_save_generation:
        if st.button(
            "Save progression",
            disabled=st.session_state.get("generation_saved", False),
        ):
            try:
                progression_id = append_generated_progression(
                    progression=progression,
                    output_path=str(
                        PROJECT_ROOT / paths["feedback_progressions"]
                    ),
                    model_name=st.session_state.get(
                        "current_model_type", model_type
                    ),
                    chord_ids=None,
                    midi_path=(
                        str(saved_midi_path)
                        if saved_midi_path is not None
                        else None
                    ),
                )

                st.session_state["current_progression_id"] = progression_id
                st.session_state["generation_saved"] = True
                st.success(
                    f"Progression saved with ID `{progression_id}`."
                )

            except Exception as error:
                st.error(f"Could not save progression: {error}")

    with col_save_rating:
        rating_disabled = not st.session_state.get(
            "generation_saved", False
        )

        if st.button(
            "Save rating",
            disabled=rating_disabled
            or st.session_state.get("rating_saved", False),
        ):
            try:
                rating_id = append_rating(
                    progression=progression,
                    rating=rating,
                    progression_id=st.session_state.get(
                        "current_progression_id"
                    ),
                    output_path=str(
                        PROJECT_ROOT / paths["feedback_ratings"]
                    ),
                    model_name=st.session_state.get(
                        "current_model_type", model_type
                    ),
                    user_comment=user_comment,
                )

                st.session_state["rating_saved"] = True
                st.success(f"Rating saved with ID `{rating_id}`.")

            except Exception as error:
                st.error(f"Could not save rating: {error}")

    if not st.session_state.get("generation_saved", False):
        st.info("Save the progression before submitting a rating.")

    with st.expander("Show JSON output"):
        st.json(
            {
                "model_type": st.session_state.get(
                    "current_model_type", model_type
                ),
                "seed_chord": seed_chord,
                "temperature": temperature,
                "top_k": top_k,
                "tempo": tempo,
                "beats_per_chord": beats_per_chord,
                "progression": progression,
                "rating": rating,
                "user_comment": user_comment,
            }
        )


if __name__ == "__main__":
    main()
