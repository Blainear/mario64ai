"""Test if importing torch affects SM64 boot."""
import os
import time

# Test 1: import torch, THEN boot SM64
print("=== Importing torch ===")
import torch
print(f"  Torch version: {torch.__version__}, CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    torch.cuda.init()
    print(f"  CUDA device: {torch.cuda.get_device_name(0)}")

print("\n=== Booting SM64 AFTER torch import ===")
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
