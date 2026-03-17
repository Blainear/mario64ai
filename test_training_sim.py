"""Test env speed with simulated training load (torch CPU ops between steps)."""
import time
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn

from sm64_rl_env import SM64RLEnv

# Simple model similar to training
model = nn.Sequential(
    nn.Conv2d(4, 32, 8, 4), nn.ReLU(),
    nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
    nn.Conv2d(64, 64, 3, 1), nn.ReLU(),
    nn.Flatten(),
    nn.Linear(3136, 512), nn.ReLU(),
    nn.Linear(512, 45),
)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

env = SM64RLEnv(port=7654, max_steps=1500, display=":100")
obs, info = env.reset()
print(f"Reset done. SM64 pid={env.process.pid}")

total_steps = 5000
batch_size = 256
step_times = []
train_count = 0
batch_obs = []

for i in range(total_steps):
    t0 = time.perf_counter()
    action = env.action_space.sample()
    obs, reward, done, trunc, info = env.step(action)
    t1 = time.perf_counter()
    dt = (t1 - t0) * 1000
    step_times.append(dt)

    batch_obs.append(obs["image"])

    if done or trunc:
        obs, info = env.reset()

    # Simulate training update every batch_size steps
    if len(batch_obs) >= batch_size:
        t_train_start = time.perf_counter()
        images = torch.tensor(np.array(batch_obs[:batch_size]), dtype=torch.float32) / 255.0
        logits = model(images)
        loss = logits.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_time = (time.perf_counter() - t_train_start) * 1000
        train_count += 1
        batch_obs = []

        # Report
        chunk = step_times[-batch_size:]
        avg = sum(chunk) / len(chunk)
        print(f"Step {i}: train #{train_count} ({train_time:.0f}ms), "
              f"last {batch_size} steps avg={avg:.1f}ms, FPS={1000/avg:.0f}")

    elif i % 500 == 0 and i > 0:
        chunk = step_times[-500:]
        avg = sum(chunk) / len(chunk)
        print(f"Step {i}: no training yet, avg={avg:.1f}ms, FPS={1000/avg:.0f}")

# Final summary
for chunk_start in range(0, total_steps, 1000):
    chunk = step_times[chunk_start:chunk_start+1000]
    if chunk:
        print(f"Steps {chunk_start}-{chunk_start+len(chunk)-1}: "
              f"avg={sum(chunk)/len(chunk):.1f}ms, FPS={1000/(sum(chunk)/len(chunk)):.0f}")

env.close()
