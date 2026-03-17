"""Long-running stability test - no inference, just env stepping."""
import time
import numpy as np
from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64RewardWrapper(SM64RLEnv(port=7654, max_steps=1500, display=":100"))
obs, info = env.reset()
print("Reset OK, starting 10000 steps")

total_steps = 10000
t0 = time.time()
ep_reward = 0
eps = 0
slow_steps = 0

for i in range(total_steps):
    t_step = time.perf_counter()
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    dt = time.perf_counter() - t_step

    if dt > 0.050:
        slow_steps += 1
        print(f"  SLOW step {i}: {dt*1000:.0f}ms", flush=True)

    ep_reward += reward
    if terminated or truncated:
        eps += 1
        ep_reward = 0
        obs, info = env.reset()

    if (i + 1) % 2000 == 0:
        elapsed = time.time() - t0
        fps = (i + 1) / elapsed
        print(f"Step {i+1}: FPS={fps:.0f}, eps={eps}, slow={slow_steps}", flush=True)

elapsed = time.time() - t0
print(f"Done: {total_steps} steps in {elapsed:.1f}s ({total_steps/elapsed:.0f} FPS), {slow_steps} slow steps")
env.close()
