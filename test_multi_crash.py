#!/usr/bin/env python3
"""Test multiple SM64 envs with random actions and crash recovery."""
import sys, os
sys.path.insert(0, os.path.expanduser("~/mario64ai"))
import sm64_rl_env
import time
import random

NUM_ENVS = 12
MAX_STEPS = 1500
NUM_ACTIONS = 45

envs = []
for i in range(NUM_ENVS):
    port = 7654 + i
    print(f"Creating env {i} on port {port}...")
    env = sm64_rl_env.SM64RLEnv(port=port, max_steps=MAX_STEPS)
    obs, info = env.reset()
    print(f"  Env {i} reset OK")
    envs.append(env)

print(f"\nAll {NUM_ENVS} envs created. Running steps with random actions...")
step_counts = [0] * NUM_ENVS
reset_counts = [0] * NUM_ENVS
crash_counts = [0] * NUM_ENVS
total_steps = 0

for round_num in range(10000):
    for i, env in enumerate(envs):
        try:
            action = random.randint(0, NUM_ACTIONS - 1)
            obs, rew, term, trunc, info = env.step(action)
            step_counts[i] += 1
            total_steps += 1
            if info.get("dead") and rew == -20.0 and env.sock is None:
                crash_counts[i] += 1
            if term or trunc:
                reset_counts[i] += 1
                obs, info = env.reset()
        except Exception as e:
            print(f"\nUNHANDLED CRASH at env {i}, step {step_counts[i]}")
            print(f"  Error: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    if round_num % 1000 == 0:
        print(f"Round {round_num}: total_steps={total_steps}, resets={sum(reset_counts)}, crashes={sum(crash_counts)}")

print(f"\nAll done! Total steps: {total_steps}, total resets: {sum(reset_counts)}, total crashes: {sum(crash_counts)}")
for i in range(NUM_ENVS):
    print(f"  Env {i}: {step_counts[i]} steps, {reset_counts[i]} resets, {crash_counts[i]} crashes")
