"""Test base env without reward wrapper."""
from sm64_headless_env import SM64HeadlessEnv
import time

env = SM64HeadlessEnv()
obs, info = env.reset()
t0 = time.time()
for i in range(1000):
    obs, r, term, trunc, info = env.step(0)
    if term or trunc:
        obs, info = env.reset()
elapsed = time.time() - t0
env.close()
print(f"1000 steps in {elapsed:.2f}s, {1000/elapsed:.0f} FPS")
