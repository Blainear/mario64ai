"""Test if multiprocessing spawn mode affects SM64 boot."""
import multiprocessing
try:
    multiprocessing.set_start_method("spawn")
except RuntimeError:
    pass
print(f"Multiprocessing start method: {multiprocessing.get_start_method()}")

import os, time
import torch

from sm64_rl_env import SM64RLEnv

env = SM64RLEnv(port=7654, max_steps=1500, display=':100')
env._first_boot_done = True
t0 = time.monotonic()
try:
    obs, _ = env.reset()
    print(f"Boot: {time.monotonic()-t0:.2f}s, image max={obs['image'].max()}")
except Exception as e:
    print(f"Boot FAILED after {time.monotonic()-t0:.2f}s: {e}")
env.close()
