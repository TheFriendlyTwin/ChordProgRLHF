"""Evaluate the baseline and RLHF models and create a comparison report.

Run from the project root:

    python scripts/run_evaluation.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.musical_metrics import evaluate_progression
from src.feedback.feedback_store import load_ratings, rating_summary
from src.models.baseline_generator import BaselineGenerator
from src.models.policy_network import PolicyNetwork
from src.utils import load_json

SPECIAL_TOKENS = {"<PAD>", "<UNK>", "<START>", "<END>"}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate baseline and RLHF chord-generation models."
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
    parser.add_argument(
        "--ratings-path",
        default="data/feedback/user_ratings.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/evaluation",
    )
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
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
    else:
        print(
            f"Warning: no checkpoint found at {checkpoint_path}. "
            "Using random initialisation."
        )

    model.to(device)
    model.eval()
    return model


def generate_progressions(
    model: torch.nn.Module,
    vocabulary: dict,
    seed_chords: list[str],
    num_samples: int,
    length: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> list[list[str]]:
    itos = vocabulary["itos"]
    stoi = vocabulary["stoi"]
    progressions = []

    with torch.no_grad():
        for sample_index in range(num_samples):
            seed_chord = seed_chords[sample_index % len(seed_chords)]

            if seed_chord not in stoi:
                continue

            generated = [stoi[seed_chord]]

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
                    torch.multinomial(
                        probabilities,
                        num_samples=1,
                    ).item()
                )
                next_token = itos[next_index]

                if next_token == "<END>":
                    break

                if next_token in SPECIAL_TOKENS:
                    continue

                generated.append(next_index)

            progressions.append(
                [itos[index] for index in generated]
            )

    return progressions


def evaluate_model(
    model_type: str,
    model: torch.nn.Module,
    vocabulary: dict,
    seed_chords: list[str],
    args: argparse.Namespace,
    device: torch.device,
) -> pd.DataFrame:
    progressions = generate_progressions(
        model=model,
        vocabulary=vocabulary,
        seed_chords=seed_chords,
        num_samples=args.num_samples,
        length=args.length,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )

    records = []

    for progression in progressions:
        metrics = evaluate_progression(progression)
        metrics["model_type"] = model_type
        metrics["progression"] = " ".join(progression)
        records.append(metrics)

    return pd.DataFrame(records)


def main() -> None:
    args = parse_arguments()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary = load_json(args.vocabulary_path)
    itos = vocabulary["itos"]
    chord_options = [
        token for token in itos if token not in SPECIAL_TOKENS
    ]

    if not chord_options:
        raise ValueError("The vocabulary contains no playable chord labels.")

    seed_chords = chord_options[: min(20, len(chord_options))]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_model = load_model(
        model_type="baseline",
        checkpoint_path=args.baseline_checkpoint,
        vocab_size=len(itos),
        device=device,
    )

    policy_model = load_model(
        model_type="rlhf",
        checkpoint_path=args.policy_checkpoint,
        vocab_size=len(itos),
        device=device,
    )

    baseline_metrics = evaluate_model(
        model_type="baseline",
        model=baseline_model,
        vocabulary=vocabulary,
        seed_chords=seed_chords,
        args=args,
        device=device,
    )
    rlhf_metrics = evaluate_model(
        model_type="rlhf",
        model=policy_model,
        vocabulary=vocabulary,
        seed_chords=seed_chords,
        args=args,
        device=device,
    )

    baseline_path = output_dir / "baseline_metrics.csv"
    rlhf_path = output_dir / "rlhf_metrics.csv"

    baseline_metrics.to_csv(baseline_path, index=False)
    rlhf_metrics.to_csv(rlhf_path, index=False)

    metric_columns = [
        column
        for column in baseline_metrics.columns
        if column not in {"model_type", "progression"}
    ]

    comparison_records = []

    for column in metric_columns:
        try:
            baseline_mean = float(baseline_metrics[column].mean())
            rlhf_mean = float(rlhf_metrics[column].mean())
        except (TypeError, ValueError):
            continue

        comparison_records.append(
            {
                "metric": column,
                "baseline_mean": baseline_mean,
                "rlhf_mean": rlhf_mean,
                "difference": rlhf_mean - baseline_mean,
            }
        )

    comparison = pd.DataFrame(comparison_records)
    comparison_path = output_dir / "comparison_metrics.csv"
    comparison.to_csv(comparison_path, index=False)

    try:
        ratings = load_ratings(args.ratings_path)
        summary = rating_summary(ratings)
    except Exception as error:
        summary = {}
        print(f"Could not summarise ratings: {error}")

    report_path = output_dir / "comparison_report.md"

    with report_path.open("w", encoding="utf-8") as file:
        file.write("# Chord Progression Model Comparison\n\n")
        file.write(
            f"Generated {args.num_samples} progressions per model.\n\n"
        )
        file.write("## Objective metrics\n\n")
        file.write(comparison.to_markdown(index=False))
        file.write("\n\n## Human-rating summary\n\n")

        if summary:
            file.write("```json\n")
            file.write(json.dumps(summary, indent=2))
            file.write("\n```\n")
        else:
            file.write("No human ratings were available.\n")

    print(f"Saved baseline metrics to {baseline_path}")
    print(f"Saved RLHF metrics to {rlhf_path}")
    print(f"Saved comparison metrics to {comparison_path}")
    print(f"Saved comparison report to {report_path}")


if __name__ == "__main__":
    main()
