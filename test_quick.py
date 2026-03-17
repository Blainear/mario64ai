"""Quick single-env stability test."""
import time
import numpy as np
from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64RewardWrapper(SM64RLEnv(port=7654, max_steps=1500, display=":100"))
obs, info = env.reset()
print("Reset OK")

total_steps = 2000
t0 = time.time()
ep_reward = 0
eps = 0
for i in range(total_steps):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    ep_reward += reward
    if terminated or truncated:
        eps += 1
        avg_r = ep_reward
        ep_reward = 0
        obs, info = env.reset()

    if (i + 1) % 500 == 0:
        elapsed = time.time() - t0
        fps = (i + 1) / elapsed
        img_max = obs["image"].max()
        print(f"Step {i+1}: FPS={fps:.0f}, eps={eps}, img_max={img_max}")

elapsed = time.time() - t0
print(f"Done: {total_steps} steps in {elapsed:.1f}s ({total_steps/elapsed:.0f} FPS)")
env.close()
