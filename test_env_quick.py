from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper
import time

env = SM64RLEnv(port=7654, max_steps=1500, display=':100')
env = SM64RewardWrapper(env)
obs, info = env.reset()
print(f'Reset OK. Obs keys: {obs.keys()}, image shape: {obs["image"].shape}, state shape: {obs["state"].shape}')

start = time.time()
for i in range(100):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    if term or trunc:
        obs, info = env.reset()
elapsed = time.time() - start
print(f'100 steps: {100/elapsed:.1f} FPS ({elapsed/100*1000:.1f} ms/step)')
env.close()
