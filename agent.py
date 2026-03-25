import random
import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import itertools
import yaml
import flappy_bird_gymnasium
from dqn import DQN
from experience_replay import ReplayMemory

# Device setup
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)


class Agent:
    def __init__(self, params_set):
        with open("parameters.yaml", "r") as f:
            params = yaml.safe_load(f)[params_set]

        self.env_id         = params["env_id"]
        self.epsilon_init   = params["epsilon_init"]
        self.epsilon_min    = params["epsilon_min"]
        self.epsilon_decay  = params["epsilon_decay"]

        self.alpha              = params["alpha"]
        self.gamma              = params["gamma"]

        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size    = params["mini_batch_size"]
        self.network_sync_rate  = params["network_sync_rate"]

        self.loss_fn = nn.SmoothL1Loss()
        self.MODEL_PATH = os.path.join(RUNS_DIR, "best_model.pt")

    def run_agent(self, is_training=True, render=False):
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None)

        num_states  = env.observation_space.shape[0]
        num_actions = env.action_space.n

        # Compute per-feature normalization scale from observation space bounds.
        # Falls back to 1.0 for any infinite bound so division is always safe.
        obs_high = env.observation_space.high
        obs_low  = env.observation_space.low
        obs_range = obs_high - obs_low
        obs_range[obs_range == float("inf")] = 1.0   # guard against inf
        obs_range[obs_range == 0.0]          = 1.0   # guard against zero
        obs_scale = torch.tensor(obs_range, dtype=torch.float32).to(device)
        obs_min   = torch.tensor(obs_low,   dtype=torch.float32).to(device)

        def normalize(state_np):
            t = torch.tensor(state_np, dtype=torch.float32).to(device)
            return (t - obs_min) / obs_scale

        policy_dqn = DQN(num_states, num_actions).to(device)

        if not is_training:
            policy_dqn.load_state_dict(torch.load(self.MODEL_PATH, map_location=device))
            policy_dqn.eval()
            epsilon = 0.0

        if is_training:
            replay_memory = ReplayMemory(self.replay_memory_size)
            epsilon       = self.epsilon_init

            target_dqn = DQN(num_states, num_actions).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())

            optimizer    = optim.Adam(policy_dqn.parameters(), lr=self.alpha)
            steps        = 0
            best_reward  = float("-inf")

        for episode in itertools.count():
            state, _       = env.reset()
            state          = normalize(state)
            episode_reward = 0.0
            terminated     = False

            while not terminated:
                # --- action selection ---
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()          # int
                else:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(0)).argmax().item()  # int

                next_state, reward, terminated, _, _ = env.step(action)

                # --- shaped reward ---
                if terminated:
                    reward = -5.0
                else:
                    reward += 0.1

                next_state = normalize(next_state)
                reward_t   = torch.tensor(reward, dtype=torch.float32).to(device)

                if is_training:
                    # Store action as plain int — avoids torch.tensor()-on-tensor bug
                    replay_memory.append((state, action, next_state, reward_t, terminated))
                    steps += 1

                state          = next_state
                episode_reward += reward

            print(f"Episode {episode+1:>6} | Reward: {episode_reward:>8.2f} | Epsilon: {epsilon:.4f}")

            if is_training:
                # --- epsilon decay (episode-based) ---
                epsilon = max(self.epsilon_min, epsilon * self.epsilon_decay)

                # --- save best model ---
                if episode_reward > best_reward:
                    best_reward = episode_reward
                    torch.save(policy_dqn.state_dict(), self.MODEL_PATH)
                    print(f"  ✔ Saved best model  (reward {best_reward:.2f})")

                # --- train when buffer is ready ---
                if len(replay_memory) >= self.mini_batch_size:
                    batch = replay_memory.sample(self.mini_batch_size)
                    self.optimize(batch, policy_dqn, target_dqn, optimizer)

                # --- sync target network ---
                if steps >= self.network_sync_rate:
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    steps = 0

    def optimize(self, mini_batch, policy_dqn, target_dqn, optimizer):
        states, actions, next_states, rewards, dones = zip(*mini_batch)

        # FIX: states/next_states are tensors → stack, not torch.tensor()
        states      = torch.stack(states)                                           # (B, S)
        next_states = torch.stack(next_states)                                      # (B, S)

        # FIX: actions are plain ints → torch.tensor() is correct here
        actions     = torch.tensor(actions, dtype=torch.long).unsqueeze(1).to(device)  # (B, 1)

        # FIX: rewards are scalar tensors → stack, not torch.tensor()
        rewards     = torch.stack(rewards).to(device)                               # (B,)

        dones       = torch.tensor(dones, dtype=torch.float32).to(device)           # (B,)

        # --- Double-DQN target ---
        with torch.no_grad():
            next_actions = policy_dqn(next_states).argmax(1, keepdim=True)          # (B, 1)
            next_q       = target_dqn(next_states).gather(1, next_actions).squeeze(1)  # (B,)
            target_q     = rewards + (1.0 - dones) * self.gamma * next_q            # (B,)

        # FIX: squeeze(1) instead of squeeze() — safe for any batch size
        current_q = policy_dqn(states).gather(1, actions).squeeze(1)               # (B,)

        loss = self.loss_fn(current_q, target_q)

        optimizer.zero_grad()
        loss.backward()
        # FIX: gradient clipping — prevents Q-value explosion early in training
        torch.nn.utils.clip_grad_norm_(policy_dqn.parameters(), max_norm=10)
        optimizer.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("hyperparameters")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()

    agent = Agent(args.hyperparameters)

    if args.train:
        agent.run_agent(is_training=True)
    else:
        agent.run_agent(is_training=False, render=True)