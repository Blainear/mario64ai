"""Use actual env to trigger second reset crash."""
from sm64_headless_env import SM64HeadlessEnv

env = SM64HeadlessEnv()
obs, info = env.reset()
print("Reset 1 OK", flush=True)
for i in range(50):
    obs, r, term, trunc, info = env.step(0)
print("50 steps OK", flush=True)
obs, info = env.reset()
print("Reset 2 OK", flush=True)
