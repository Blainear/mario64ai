"""Quick spawn debug - reset and 10 no-op steps."""
from sm64_headless_env import SM64HeadlessEnv

env = SM64HeadlessEnv()
obs, info = env.reset()
print(f'After reset: pos={info["pos"]}, health={info["health"]}, dead={info["dead"]}')
for i in range(10):
    obs, r, term, trunc, info = env.step(0)
    print(f'Step {i}: pos=({info["pos"][0]:.0f},{info["pos"][1]:.0f},{info["pos"][2]:.0f}) health={info["health"]} dead={info["dead"]} term={term}')
    if term or trunc:
        print(f'  TERMINATED at step {i}')
        break
env.close()
