#!/usr/bin/env python3
"""Run one episode and log trajectory. Check checkpoint structure."""
import torch
import numpy as np
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64RewardWrapper(SM64HeadlessEnv())
obs, info = env.reset()

# Load trained policy
import os
ckpt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_dir", "headless_ppo", "checkpoint.pt")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
print("Checkpoint keys:", list(ckpt.keys()))
print("global_step:", ckpt.get("global_step"))
print("model keys (first 20):", list(ckpt["model"].keys())[:20])

# Run one episode with random actions to see exploration pattern
for step in range(1500):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    if step % 100 == 0:
        p = info["pos"]
        print(f"Step {step}: pos=({p[0]:.0f},{p[1]:.0f},{p[2]:.0f}) r={r:.2f} coins={info['coins']}")
    if term or trunc:
        break
env.close()
