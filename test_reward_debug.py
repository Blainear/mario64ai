"""Debug where reward wrapper crashes."""
import sys
print("1. Creating env...", flush=True)
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper

print("2. Wrapping...", flush=True)
env = SM64RewardWrapper(SM64HeadlessEnv())
print("3. Reset...", flush=True)
obs, info = env.reset()
print("4. Steps...", flush=True)
for i in range(100):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    if i % 20 == 0:
        print(f"  step {i}", flush=True)
    if term or trunc:
        print(f"  reset at {i}", flush=True)
        obs, info = env.reset()
print("5. Close", flush=True)
env.close()
print("OK", flush=True)
