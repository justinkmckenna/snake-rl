from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.agents.dqn_agent import DQNAgent
from src.envs.snake_env import SnakeEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained Snake DQN agent.")
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=Path("checkpoints/snake_dqn.pt"),
        help="Path to the trained checkpoint.",
    )
    parser.add_argument("--episodes", type=int, default=3, help="Number of evaluation episodes.")
    parser.add_argument("--render", action="store_true", help="Render the game with pygame.")
    parser.add_argument("--fps", type=int, default=8, help="Render speed when using --render.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = SnakeEnv()
    agent = DQNAgent(state_size=env.observation_size, action_size=env.action_size, device=device)
    agent.load(str(args.checkpoint_path))

    print(f"Evaluating on device: {device}")

    for episode in range(1, args.episodes + 1):
        state = env.reset()
        done = False

        while not done:
            action = agent.select_action(state, epsilon=0.0)
            state, _, done, info = env.step(action)
            if args.render:
                env.render(fps=args.fps)

        print(f"episode={episode:02d} score={info['score']:02d} steps={info['steps']:03d}")

    env.close()


if __name__ == "__main__":
    main()
