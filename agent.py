from operator import index
import random
import argparse
import time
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

# Load configuration
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)
# Agent class to run the DQN
class Agent:
    def __init__(self, params_set):
        self.params_set = params_set
        with open("parameters.yaml", "r") as f:
            all_params_set = yaml.safe_load(f)
            params = all_params_set[params_set]
            
        self.env_id = params["env_id"]
        
        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]
        
        self.alpha = params["alpha"]
        self.gamma = params["gamma"]
        
        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]
        self.network_sync_rate = params["network_sync_rate"]
        self.reward_threshold = params["reward_threshold"]
        
        self.loss_fn = nn.MSELoss()
        self.optimizer = None # will be initialized after creating the DQN
        
        self.LOG_DIR = os.path.join(RUNS_DIR, f"{params_set}_{int(time.time())}.log")
        self.MODEL_DIR = os.path.join(RUNS_DIR, f"{params_set}_{int(time.time())}.pt")
    
    def run_agent(self, is_training=True, render=False):
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None)
        
        num_states = env.observation_space.shape[0] # input dimension of the DQN
        num_actions = env.action_space.n # output dimension of the DQN
        
        policy_dqn = DQN(state_dim=num_states, action_dim=num_actions).to(device)
        
        if is_training:          
            replay_memory = ReplayMemory(maxLen=self.replay_memory_size)
            epsilon = self.epsilon_init

            target_dqn = DQN(state_dim=num_states, action_dim=num_actions).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict()) # initialize target DQN with
            
            steps = 0
            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha) 
            best_reward = float("-inf")
        for episode in itertools.count():
            
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float32).to(device)
            
            episode_reward = 0
            terminated = False
            
            while (not terminated and episode_reward < self.reward_threshold):
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample() # explore
                else:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax() # exploit
                    
                next_state, reward, terminated, _, _ = env.step(action.item())
                episode_reward += reward
                
                # convert to tensors
                reward = torch.tensor(reward, dtype=torch.float32).to(device)
                next_state = torch.tensor(next_state, dtype=torch.float32).to(device)
                
                
                if is_training:
                    replay_memory.append((state, action, next_state, reward, terminated))
                    steps += 1

                state = next_state
                
            print(f"Episode {episode+1} finished with reward {episode_reward} and epsilon {epsilon:.4f}")
            
            if is_training:
                # epsilon decay
                epsilon = max(self.epsilon_min, epsilon * self.epsilon_decay)
                if episode_reward > best_reward:
                    log_msg = f"New best reward {episode_reward:.2f} for episode {episode+1} with epsilon {epsilon:.4f}"
                    
                    with open(self.LOG_DIR, "a") as log_file:
                        log_file.write(log_msg + "\n")
                        
                    torch.save(policy_dqn.state_dict(), self.MODEL_DIR)
                    best_reward = episode_reward
                    
                    print(f"New best reward {best_reward:.2f} achieved, model saved to {self.MODEL_DIR}")
                    
            else:
                # save the model if it achieves the reward threshold
                if episode_reward >= self.reward_threshold:
                    policy_dqn.load_state_dict(torch.load(self.MODEL_DIR)) # load the best model for testing
                    policy_dqn.eval() # set to evaluation mode
                
            if is_training and len(replay_memory) >= self.mini_batch_size:
                mini_batch = replay_memory.sample(self.mini_batch_size)
                self.optimize(mini_batch, policy_dqn, target_dqn)
                
                # sync target DQN with policy DQN
                if steps > self.network_sync_rate:
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    steps = 0
            # env.close()
    
    def optimize(self, mini_batch, policy_dqn, target_dqn):
        states, actions, next_states, rewards, terminations = zip(*mini_batch)
        states = torch.stack(states)
        actions = torch.tensor(actions, dtype=torch.int64).unsqueeze(dim=1).to(device)
        next_states = torch.stack(next_states)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        terminations = torch.tensor(terminations, dtype=torch.float32).to(device)
        
        # Compute Q-values for the current states
        with torch.no_grad():
            next_q_values = target_dqn(next_states).max(dim=1)[0]
            target_q_values = rewards + (1-terminations) * self.gamma * next_q_values
            
        # Compute Q-values for the actions taken
        current_q = policy_dqn(states).gather(1, index=actions).squeeze()
        
        # Compute loss and optimize
        loss = self.loss_fn(current_q, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


if __name__ == "__main__":
    # parse command line arguments for training or testing
    parser = argparse.ArgumentParser(description="DQN Agent for Flappy Bird")
    parser.add_argument("hyperparameters", help="Path to hyperparameters file")
    parser.add_argument("--train", action="store_true", help="Train the agent")
    args = parser.parse_args()
    
    dql = Agent(params_set=args.hyperparameters)
    
    if args.train:
        print("Training the agent...")
        dql.run_agent(is_training=True, render=False)
        
    else:
        print("Testing the agent...")
        dql.run_agent(is_training=False, render=True)

