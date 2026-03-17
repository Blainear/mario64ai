"""Test if CPU affinity affects SM64 boot speed."""
import os
import time

print("--- Test 1: NO CPU affinity (should be fast) ---")
from sm64_rl_env import SM64RLEnv
env = SM64RLEnv(port=7654, max_steps=1500, display=':100')
env._first_boot_done = True
t0 = time.monotonic()
obs, _ = env.reset()
print(f"Boot: {time.monotonic()-t0:.2f}s, image max={obs['image'].max()}")
env.close()
time.sleep(1)

print("\n--- Test 2: WITH CPU affinity (pin to core 0) ---")
os.sched_setaffinity(0, {0})
print(f"CPU affinity set to: {os.sched_getaffinity(0)}")
env2 = SM64RLEnv(port=7655, max_steps=1500, display=':101')
env2._first_boot_done = True
t0 = time.monotonic()
try:
    obs2, _ = env2.reset()
    print(f"Boot: {time.monotonic()-t0:.2f}s, image max={obs2['image'].max()}")
except Exception as e:
    print(f"Boot FAILED after {time.monotonic()-t0:.2f}s: {e}")
env2.close()

print("\n--- Test 3: Reset affinity, try again ---")
os.sched_setaffinity(0, set(range(os.cpu_count())))
env3 = SM64RLEnv(port=7656, max_steps=1500, display=':102')
env3._first_boot_done = True
t0 = time.monotonic()
obs3, _ = env3.reset()
print(f"Boot: {time.monotonic()-t0:.2f}s, image max={obs3['image'].max()}")
env3.close()
