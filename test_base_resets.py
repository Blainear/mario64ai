"""Test base headless env with multiple resets."""
from sm64_headless_env import SM64HeadlessEnv

env = SM64HeadlessEnv()
for ep in range(20):
    obs, info = env.reset()
    for i in range(100):
        obs, r, term, trunc, info = env.step(0)
        if term or trunc:
            break
    if ep % 5 == 0:
        print(f"Ep {ep} OK")
env.close()
print("20 resets OK")
