#!/usr/bin/env python3
"""Test VecSingleProcess with 4 envs and measure FPS."""
import time
from vec_single_process import VecSingleProcess

n_envs = 8
print(f"Creating {n_envs} environments...")
vec = VecSingleProcess(n_envs)

print("Resetting all...")
obs_list = vec.reset_all()
print(f"All {n_envs} reset OK")

print("Running 5000 steps...")
t0 = time.time()
episodes = 0
for step in range(5000):
    actions = [env.action_space.sample() for env in vec.envs]
    results = vec.step_all(actions)
    for obs, r, term, trunc, info in results:
        if term or trunc:
            episodes += 1
elapsed = time.time() - t0
total_steps = 5000 * n_envs
print(f"{total_steps} steps in {elapsed:.1f}s = {total_steps/elapsed:.0f} FPS")
print(f"{episodes} episodes completed")

vec.close()
print("All closed OK")
