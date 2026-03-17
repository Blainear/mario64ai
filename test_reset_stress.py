"""Stress test resets with reward wrapper."""
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64RewardWrapper(SM64HeadlessEnv())
obs, info = env.reset()
episodes = 0
for i in range(2000):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    if term or trunc:
        episodes += 1
        obs, info = env.reset()
        if episodes % 5 == 0:
            print(f"Ep {episodes} at step {i}")
env.close()
print(f"Done: {episodes} episodes")
