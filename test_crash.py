#!/usr/bin/env python3
"""Quick test to check if SM64 crashes during reset/step cycles."""
import sys, os
sys.path.insert(0, os.path.expanduser("~/mario64ai"))
import sm64_rl_env
import time

env = sm64_rl_env.SM64RLEnv(port=7654)
print("Connecting...")
obs, info = env.reset()
print("Reset OK, running steps...")
resets = 0
for i in range(3000):
    obs, rew, term, trunc, info = env.step(0)
    if term or trunc:
        resets += 1
        print(f"  Episode ended at step {i}, reset #{resets}...")
        obs, info = env.reset()
        print(f"  Reset #{resets} OK")
print(f"3000 steps, {resets} resets - all OK")
