#!/usr/bin/env python3
"""Evaluate trained policy for 5 episodes."""
import os
import torch
import numpy as np
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper

# Same Agent class as training
import torch.nn as nn
from torch.distributions import Categorical


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
            nn.Linear(256, 1)
        )
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
            nn.Linear(256, act_dim)
        )

    def get_action(self, obs):
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        return dist.sample().item()


base = os.path.dirname(os.path.abspath(__file__))
ckpt_path = os.path.join(base, "train_dir", "headless_vec_ppo", "checkpoint.pt")

env = SM64RewardWrapper(SM64HeadlessEnv())
obs_dim = env.observation_space["state"].shape[0]
act_dim = env.action_space.n

agent = Agent(obs_dim, act_dim)
ckpt = torch.load(ckpt_path, map_location="cpu")
agent.load_state_dict(ckpt["model"])
agent.eval()

# Run 5 episodes
for ep in range(5):
    obs, info = env.reset()
    total_r = 0
    for step in range(1500):
        state_t = torch.tensor(obs["state"], dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            action = agent.get_action(state_t)
        obs, r, term, trunc, info = env.step(action)
        total_r += r
        if step % 200 == 0:
            p = info["pos"]
            print(f"  Ep {ep+1} Step {step}: pos=({p[0]:.0f},{p[1]:.0f},{p[2]:.0f}) coins={info['coins']}")
        if term or trunc:
            break
    p = info["pos"]
    print(f"Ep {ep+1} DONE: reward={total_r:.1f} coins={info['coins']} final_pos=({p[0]:.0f},{p[1]:.0f},{p[2]:.0f})")
    print()
env.close()
