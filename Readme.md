# Flappy Bird AI using Deep Q-Network (DQN)

This project implements a Deep Reinforcement Learning agent to play Flappy Bird using DQN (Deep Q-Learning) with PyTorch.

---

## Features

- Custom Flappy Bird Gymnasium environment
- Deep Q-Network (DQN) implementation
- Experience Replay Buffer
- Epsilon-Greedy Exploration Strategy
- Target Network Synchronization
- Model Saving based on best performance

---

## Tech Stack

- Python
- PyTorch
- Gymnasium
- Pygame

---

## Installation

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Run Training

` .\.venv\Scripts\python.exe agent.py flappybirdv0 --train`

### Run Testing (with visuals)

`.\.venv\Scripts\python.exe agent.py flappybirdv0`
