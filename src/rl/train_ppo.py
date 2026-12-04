"""Run PPO fine-tuning of the baseline policy and save checkpoints and logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.models.baseline_generator import ChordModelConfig, load_baseline
from src.models.policy_network import ChordPolicyNetwork, save_policy
from src.models.reward_model import load_reward_model
from .chord_environment import ChordEnvironment
from .ppo_trainer import PPOHyperparameters, PPOTrainer
from .rewards import CompositeReward, RewardWeights


def load_vocab_mappings(path: str | Path) -> dict[str, int]:
    """Read chord_to_id from the vocabulary JSON (nested or flat layout)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    mapping = data.get("chord_to_id", data)
    return {str(k): int(v) for k, v in mapping.items()}


def load_transition_matrix(path: str | Path) -> np.ndarray:
    archive = np.load(path, allow_pickle=True)
    return archive["transition_matrix"]


def run_ppo_training(
    baseline_path: str | Path,
    vocabulary_path: str | Path,
    output_path: str | Path = "models/ppo/ppo_policy.pt",
    transition_matrix_path: str | Path | None = None,
    reward_model_path: str | Path | None = None,
    iterations: int = 200,
    hyperparameters: PPOHyperparameters | None = None,
    weights: RewardWeights | None = None,
    device: str = "cpu",
    log_every: int = 10,
) -> list[dict]:
    """Fine-tune the baseline with PPO; the reward model is optional.

    Without a reward model (no ratings collected yet) only heuristic reward
    components are used, so results are not human-aligned.
    """
    hp = hyperparameters or PPOHyperparameters()
    chord_to_id = load_vocab_mappings(vocabulary_path)
    id_to_chord = {i: c for c, i in chord_to_id.items()}

    baseline = load_baseline(baseline_path, device)
    config: ChordModelConfig = baseline.config
    policy = ChordPolicyNetwork.from_baseline(baseline)

    reward_model = load_reward_model(reward_model_path, device) if reward_model_path else None
    matrix = load_transition_matrix(transition_matrix_path) if transition_matrix_path else None

    reward_fn = CompositeReward(
        id_to_chord=id_to_chord,
        special_ids=[config.pad_id, config.start_id, config.end_id, config.unk_id],
        weights=weights, transition_matrix=matrix, reward_model=reward_model,
        device=device, min_length=hp.min_length, max_length=hp.max_length,
        pad_id=config.pad_id,
    )
    environment = ChordEnvironment(config, reward_fn, hp.min_length, hp.max_length, device)
    trainer = PPOTrainer(policy, environment, hp, reference=baseline, device=device)

    output_path = Path(output_path)
    for iteration in range(1, iterations + 1):
        stats = trainer.train_iteration()
        if iteration % log_every == 0 or iteration == 1:
            print(f"iter {iteration:4d} | reward {stats['mean_reward']:.3f} | "
                  f"KL {stats['mean_kl_to_reference']:.4f} | entropy {stats['entropy']:.3f}")

    save_policy(policy, output_path)
    log_path = output_path.parent / "training_logs" / "ppo_history.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(trainer.history, indent=2), encoding="utf-8")
    config_path = output_path.parent / "ppo_config.json"
    config_path.write_text(json.dumps(hp.__dict__, indent=2), encoding="utf-8")
    return trainer.history


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO fine-tuning of the chord policy.")
    parser.add_argument("--baseline", default="models/baseline/baseline_model.pt")
    parser.add_argument("--vocabulary", default="data/vocab/chord_vocabulary.json")
    parser.add_argument("--transition-matrix", default="data/vocab/transition_matrix.npz")
    parser.add_argument("--reward-model", default=None,
                        help="Optional reward-model checkpoint (needs collected ratings).")
    parser.add_argument("--output", default="models/ppo/ppo_policy.pt")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--rollout-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--kl-coefficient", type=float, default=0.1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    hp = PPOHyperparameters(learning_rate=args.learning_rate,
                            rollout_batch_size=args.rollout_batch_size,
                            kl_coefficient=args.kl_coefficient)
    run_ppo_training(
        baseline_path=args.baseline, vocabulary_path=args.vocabulary,
        output_path=args.output, transition_matrix_path=args.transition_matrix,
        reward_model_path=args.reward_model, iterations=args.iterations,
        hyperparameters=hp, device=args.device,
    )


if __name__ == "__main__":
    main()
