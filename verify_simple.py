"""Simple test: headless env only, no wrapper."""
from sm64_headless_env import SM64HeadlessEnv

env = SM64HeadlessEnv()
for ep in range(5):
    obs, info = env.reset()
    print(f"Ep {ep+1} reset: pos={info['pos'][:3]}")
    for i in range(200):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            print(f"  ended at step {i}")
            break
env.close()
print("Done")
