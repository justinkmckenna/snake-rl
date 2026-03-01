# Snake RL

Minimal end-to-end reinforcement learning project for learning the workflow:
build an environment, train a DQN agent, save checkpoints, and evaluate with optional rendering.

## Project layout

- `src/envs/snake_env.py`: headless Snake environment with optional `pygame` rendering
- `src/agents/dqn_agent.py`: replay buffer and DQN agent logic
- `src/models/dqn.py`: neural network model
- `src/train.py`: training entrypoint
- `src/eval.py`: evaluation entrypoint

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train

```bash
python -m src.train --episodes 750
```

## Evaluate

```bash
python -m src.eval --render
```
