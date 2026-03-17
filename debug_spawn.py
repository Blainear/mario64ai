"""Debug spawn - when does the death-warp trigger?"""
from sm64_headless_env import SM64HeadlessEnv

env = SM64HeadlessEnv()

# Single episode, no reset - does warp happen?
print("=== 60 steps, no reset ===")
obs, info = env.reset()
for i in range(60):
    obs, r, term, trunc, info = env.step(0)
    pos = info["pos"]
    if pos[1] > 500 or pos[1] < 200 or pos[0] < -2000:
        print(f"  Step {i}: pos=({pos[0]:.0f},{pos[1]:.0f},{pos[2]:.0f}) health={info['health']}")
    if term or trunc:
        print(f"  TERMINATED at step {i}")
        break

# Now with 2 resets - when does warp happen in 3rd episode?
print("\n=== 3 cycles, 20 steps each ===")
for cycle in range(3):
    obs, info = env.reset()
    for i in range(20):
        obs, r, term, trunc, info = env.step(0)
        pos = info["pos"]
        if pos[1] > 500 or pos[0] < -2000:
            print(f"  Cycle {cycle} Step {i}: pos=({pos[0]:.0f},{pos[1]:.0f},{pos[2]:.0f}) WARP")
        if term or trunc:
            print(f"  Cycle {cycle} TERMINATED at step {i}")
            break

env.close()
