"""Test BoB spawn: reset and 30 steps walking forward."""
from sm64_headless_env import SM64HeadlessEnv

env = SM64HeadlessEnv()
obs, info = env.reset()
print(f"Spawn: pos={info['pos']}, health={info['health']}")
for i in range(30):
    obs, r, term, trunc, info = env.step(1)  # walk forward
    if i % 5 == 0:
        p = info['pos']
        print(f"Step {i}: pos=({p[0]:.0f},{p[1]:.0f},{p[2]:.0f}) health={info['health']} dead={info['dead']}")
env.close()
