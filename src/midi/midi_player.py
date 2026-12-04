"""Streamlit helpers for playing generated MIDI progressions."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st


def midi_to_base64_audio(midi_path: str | Path) -> str:
    """Encode a MIDI file as a base64 data URI for browser playback."""
    midi_path = Path(midi_path)

    if not midi_path.exists():
        raise FileNotFoundError(f"MIDI file not found: {midi_path}")

    encoded = base64.b64encode(midi_path.read_bytes()).decode("utf-8")

    return f"data:audio/midi;base64,{encoded}"


def render_midi_player(
    midi_path: str | Path,
    label: str = "Generated chord progression",
    key: str | None = None,
) -> None:
    """Render an audio player for a generated MIDI file in Streamlit.

    The browser must support MIDI playback. Chrome and Edge generally support
    MIDI files through the HTML audio element; Safari support can vary.
    """
    audio_uri = midi_to_base64_audio(midi_path)

    st.markdown(f"**{label}**")
    st.audio(
        audio_uri,
        format="audio/midi",
        start_time=0,
        key=key,
    )

    with open(midi_path, "rb") as file:
        st.download_button(
            label="Download MIDI",
            data=file,
            file_name=Path(midi_path).name,
            mime="audio/midi",
            key=f"{key or 'midi'}-download",
        )


def save_uploaded_midi(
    uploaded_file,
    output_dir: str | Path = "outputs/midi/generated_progressions",
) -> Path:
    """Save a MIDI file uploaded through Streamlit."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / uploaded_file.name

    with output_path.open("wb") as file:
        file.write(uploaded_file.getbuffer())

    return output_path
