"""Test single reset with reward wrapper."""
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64RewardWrapper(SM64HeadlessEnv())
obs, info = env.reset()
print("Initial reset OK")
for i in range(500):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    if term or trunc:
        print(f"Term/trunc at step {i}, resetting...")
        obs, info = env.reset()
        print("Reset OK")
        break
env.close()
print("Done")
