from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper
env = SM64RLEnv(port=7654, max_steps=1500, display=':100')
env = SM64RewardWrapper(env)
obs, _ = env.reset()
crashes = 0
for i in range(5000):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    if term or trunc:
        obs, _ = env.reset()
        if info.get('boot_failed'):
            crashes += 1
    if i % 500 == 0:
        print(f'step {i}: ok, crashes so far: {crashes}')
env.close()
print(f'Done. Total crashes: {crashes} in 5000 steps')
