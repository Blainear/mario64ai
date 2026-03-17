"""Test reset after trunc (max_steps)."""
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64RewardWrapper(SM64HeadlessEnv(), max_steps=100)
obs, info = env.reset()
print("Initial reset OK")
for i in range(250):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    if term or trunc:
        print(f"Term/trunc at step {i}")
        obs, info = env.reset()
        print("Reset OK")
        break
print("Done")
