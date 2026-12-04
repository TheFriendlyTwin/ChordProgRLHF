"""Generate chord progressions from a trained baseline or RLHF policy.

Run from the project root:

    python scripts/generate_progression.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.midi.midi_generator import save_progression_midi
from src.models.baseline_generator import BaselineGenerator
from src.models.policy_network import PolicyNetwork
from src.utils import load_json

SPECIAL_TOKENS = {"<PAD>", "<UNK>", "<START>", "<END>"}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and optionally render a chord progression."
    )
    parser.add_argument(
        "--model-type",
        choices=["baseline", "rlhf"],
        default="baseline",
    )
    parser.add_argument(
        "--vocabulary-path",
        default="data/vocab/chord_vocabulary.json",
    )
    parser.add_argument(
        "--baseline-checkpoint",
        default="models/baseline/baseline_model.pt",
    )
    parser.add_argument(
        "--policy-checkpoint",
        default="models/rlhf/policy_model.pt",
    )
    parser.add_argument("--seed-chord", default="C")
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--tempo", type=int, default=100)
    parser.add_argument("--beats-per-chord", type=int, default=2)
    parser.add_argument(
        "--midi-output",
        default="outputs/midi/generated_progression.mid",
    )
    parser.add_argument(
        "--json-output",
        default="outputs/generated_progression.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_model(
    model_type: str,
    checkpoint_path: str,
    vocab_size: int,
    device: torch.device,
):
    if model_type == "baseline":
        model = BaselineGenerator(vocab_size=vocab_size)
    elif model_type == "rlhf":
        model = PolicyNetwork(vocab_size=vocab_size)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    if Path(checkpoint_path).exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict, strict=False)
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print(
            f"Warning: no checkpoint found at {checkpoint_path}. "
            "Using random initialisation."
        )

    model.to(device)
    model.eval()
    return model


def generate(
    model: torch.nn.Module,
    vocabulary: dict,
    seed_chord: str,
    length: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> list[str]:
    itos = vocabulary["itos"]
    stoi = vocabulary["stoi"]

    if seed_chord not in stoi:
        raise ValueError(
            f"Seed chord `{seed_chord}` is not in the vocabulary."
        )

    generated = [stoi[seed_chord]]

    with torch.no_grad():
        for _ in range(length - 1):
            inputs = torch.tensor(
                [generated], dtype=torch.long, device=device
            )
            logits = model(inputs)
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


def main() -> None:
    args = parse_arguments()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary = load_json(args.vocabulary_path)

    if args.model_type == "baseline":
        checkpoint_path = args.baseline_checkpoint
    else:
        checkpoint_path = args.policy_checkpoint

    model = load_model(
        model_type=args.model_type,
        checkpoint_path=checkpoint_path,
        vocab_size=len(vocabulary["itos"]),
        device=device,
    )

    progression = generate(
        model=model,
        vocabulary=vocabulary,
        seed_chord=args.seed_chord,
        length=args.length,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )

    print("Generated progression:")
    print(" | ".join(progression))

    output = {
        "model_type": args.model_type,
        "seed_chord": args.seed_chord,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "progression": progression,
    }

    json_path = Path(args.json_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print(f"Saved generation metadata to {json_path}")

    try:
        midi_path = save_progression_midi(
            progression=progression,
            output_path=args.midi_output,
            tempo=args.tempo,
            beats_per_chord=args.beats_per_chord,
        )
        print(f"Saved MIDI file to {midi_path}")
        output["midi_path"] = str(midi_path)

        with json_path.open("w", encoding="utf-8") as file:
            json.dump(output, file, indent=2)

    except Exception as error:
        print(f"Could not generate MIDI: {error}")


if __name__ == "__main__":
    main()
