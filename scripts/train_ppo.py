"""Fine-tune the chord-generation policy with PPO and the reward model.

Run from the project root:

    python scripts/train_ppo.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.policy_network import PolicyNetwork
from src.models.reward_model import RewardModel
from src.rl.chord_environment import ChordEnvironment
from src.rl.ppo_trainer import PPOTrainer
from src.utils import load_json


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the RLHF chord-generation policy with PPO."
    )
    parser.add_argument(
        "--vocabulary-path",
        default="data/vocab/chord_vocabulary.json",
    )
    parser.add_argument(
        "--initial-policy-path",
        default="models/baseline/baseline_model.pt",
    )
    parser.add_argument(
        "--reward-model-path",
        default="models/reward/reward_model.pt",
    )
    parser.add_argument(
        "--output-policy-path",
        default="models/rlhf/policy_model.pt",
    )
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--value-coefficient", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary = load_json(args.vocabulary_path)
    itos = vocabulary["itos"]
    stoi = vocabulary["stoi"]
    vocab_size = len(itos)

    policy = PolicyNetwork(
        vocab_size=vocab_size,
    ).to(device)

    if Path(args.initial_policy_path).exists():
        checkpoint = torch.load(
            args.initial_policy_path,
            map_location=device,
        )
        state_dict = checkpoint.get("model_state_dict", checkpoint)

        try:
            policy.load_state_dict(state_dict, strict=False)
            print(f"Initialised policy from {args.initial_policy_path}.")
        except RuntimeError as error:
            print(
                "Could not load the baseline checkpoint into the policy. "
                f"Using random initialisation. Details: {error}"
            )
    else:
        print(
            f"No initial policy found at {args.initial_policy_path}. "
            "Using random initialisation."
        )

    reward_model = RewardModel(
        vocab_size=vocab_size,
    ).to(device)

    if not Path(args.reward_model_path).exists():
        raise FileNotFoundError(
            f"Reward-model checkpoint not found: {args.reward_model_path}. "
            "Run scripts/train_reward_model.py first."
        )

    reward_checkpoint = torch.load(
        args.reward_model_path,
        map_location=device,
    )
    reward_state_dict = reward_checkpoint.get(
        "model_state_dict",
        reward_checkpoint,
    )
    reward_model.load_state_dict(reward_state_dict)
    reward_model.eval()

    environment = ChordEnvironment(
        vocabulary=vocabulary,
        max_steps=args.max_steps,
    )

    trainer = PPOTrainer(
        policy=policy,
        reward_model=reward_model,
        environment=environment,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        clip_epsilon=args.clip_epsilon,
        entropy_coefficient=args.entropy_coefficient,
        value_coefficient=args.value_coefficient,
        device=device,
    )

    output_path = Path(args.output_policy_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    trainer.train(
        episodes=args.episodes,
        batch_size=args.batch_size,
        checkpoint_path=output_path,
    )

    print(f"PPO training complete. Policy saved to {output_path}.")


if __name__ == "__main__":
    main()
