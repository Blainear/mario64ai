"""Test 5 resets with reward wrapper."""
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64RewardWrapper(SM64HeadlessEnv())
for i in range(5):
    obs, info = env.reset()
    print(f"Reset {i}: pos=({info['pos'][0]:.0f},{info['pos'][1]:.0f},{info['pos'][2]:.0f})")
    for j in range(50):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
env.close()
print("5 resets OK")
