"""Test 3 resets with Castle Grounds intermediate warp fix."""
from sm64_headless_env import SM64HeadlessEnv

env = SM64HeadlessEnv()
obs, info = env.reset()
print(f"Reset 1: pos=({info['pos'][0]:.0f},{info['pos'][1]:.0f},{info['pos'][2]:.0f})")
for i in range(50):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
obs, info = env.reset()
print(f"Reset 2: pos=({info['pos'][0]:.0f},{info['pos'][1]:.0f},{info['pos'][2]:.0f})")
for i in range(50):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
obs, info = env.reset()
print(f"Reset 3: pos=({info['pos'][0]:.0f},{info['pos'][1]:.0f},{info['pos'][2]:.0f})")
print("All 3 resets OK!")
env.close()
