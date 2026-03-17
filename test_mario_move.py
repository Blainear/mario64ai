"""Test Mario movement after warp reset."""
from sm64_headless_env import SM64HeadlessEnv

env = SM64HeadlessEnv()
obs, info = env.reset()
print(f"Spawn: pos=({info['pos'][0]:.0f},{info['pos'][1]:.0f},{info['pos'][2]:.0f})")
for i in range(60):
    obs, r, term, trunc, info = env.step(1)  # forward
    if i % 10 == 0:
        p = info["pos"]
        print(f"Step {i}: pos=({p[0]:.0f},{p[1]:.0f},{p[2]:.0f}) health={info['health']} dead={info['dead']}")
    if term or trunc:
        print(f"Episode ended at step {i}")
        break
env.close()
