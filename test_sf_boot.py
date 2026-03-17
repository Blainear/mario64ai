"""Simulate Sample Factory's boot sequence exactly."""
import os
import time
import multiprocessing

try:
    multiprocessing.set_start_method("spawn")
except RuntimeError:
    pass

import torch
import numpy as np
torch.serialization.add_safe_globals([
    np.core.multiarray.scalar, np.dtype, np.ndarray, np.dtypes.Float64DType,
])

from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper

INSTANCES = [
    {"port": 7654, "display": ":100"},
    {"port": 7655, "display": ":101"},
    {"port": 7656, "display": ":102"},
    {"port": 7657, "display": ":103"},
]

print("Booting 4 envs sequentially (simulating Sample Factory _reset)...")
envs = []
for i, inst in enumerate(INSTANCES):
    env = SM64RLEnv(port=inst["port"], max_steps=1500, display=inst["display"])
    env = SM64RewardWrapper(env)
    t0 = time.monotonic()
    obs, info = env.reset(seed=i)
    elapsed = time.monotonic() - t0
    print(f"  Env {i} (port {inst['port']}): boot {elapsed:.2f}s, image max={obs['image'].max()}")
    envs.append(env)

print("\nAll 4 booted! Stepping 200 rounds...")
start = time.monotonic()
for step in range(200):
    for env in envs:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            obs, info = env.reset()
elapsed = time.monotonic() - start
total_frames = 200 * len(envs)
print(f"{total_frames} steps in {elapsed:.2f}s = {total_frames/elapsed:.1f} FPS")

for env in envs:
    env.close()
print("Done")
