"""Minimal wrapper test - just check info keys and reward computation."""
from sm64_headless_env import SM64HeadlessEnv

env = SM64HeadlessEnv()
obs, info = env.reset()
print("Reset info keys:", sorted(info.keys()))
print("Reset info sample:", {k: info[k] for k in ["pos", "coins", "health", "speed", "wall_dist"]})

total_r = 0
for i in range(500):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    total_r += r
    if i % 100 == 0:
        print(f"Step {i}: pos={info['pos'][:3]} coins={info['coins']} speed={info['speed']:.1f} r={r:.3f} total={total_r:.2f}")
    if term or trunc:
        print(f"Episode ended at {i}")
        break
env.close()
print("Done")
