from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import torch

from src.agents.dqn_agent import DQNAgent
from src.envs.snake_env import SnakeEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DQN agent to play Snake.")
    parser.add_argument("--episodes", type=int, default=750, help="Number of training episodes.")
    parser.add_argument("--target-sync", type=int, default=25, help="Episodes between target network syncs.")
    parser.add_argument("--checkpoint-every", type=int, default=50, help="Episodes between checkpoints.")
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=Path("checkpoints/snake_dqn.pt"),
        help="Path to save the latest checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = SnakeEnv()
    agent = DQNAgent(state_size=env.observation_size, action_size=env.action_size, device=device)

    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.995
    recent_scores: deque[int] = deque(maxlen=50)

    print(f"Training on device: {device}")

    for episode in range(1, args.episodes + 1):
        state = env.reset()
        done = False
        losses: list[float] = []

        while not done:
            action = agent.select_action(state, epsilon)
            next_state, reward, done, info = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
            state = next_state

        recent_scores.append(info["score"])
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if episode % args.target_sync == 0:
            agent.sync_target_network()

        if episode % args.checkpoint_every == 0:
            agent.save(str(args.checkpoint_path))

        average_score = sum(recent_scores) / len(recent_scores)
        average_loss = sum(losses) / len(losses) if losses else 0.0
        print(
            f"episode={episode:04d} score={info['score']:02d} avg_score_50={average_score:.2f} "
            f"steps={info['steps']:03d} epsilon={epsilon:.3f} avg_loss={average_loss:.4f}"
        )

    agent.save(str(args.checkpoint_path))
    env.close()
    print(f"Saved final checkpoint to {args.checkpoint_path}")


if __name__ == "__main__":
    main()
