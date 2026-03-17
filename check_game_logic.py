"""Verify Mario moves and game logic runs in headless env."""
from sm64_headless_env import SM64HeadlessEnv

env = SM64HeadlessEnv()
obs, _ = env.reset()
print(f'Start pos: {obs["state"][:3]}')
# Walk forward for 100 steps
for i in range(100):
    obs, r, term, trunc, info = env.step(1)  # action 1 = forward (0,127) + no buttons
    if i % 25 == 0:
        s = obs['state']
        print(f'Step {i}: pos=({s[0]:.0f},{s[1]:.0f},{s[2]:.0f}) vel=({s[3]:.1f},{s[4]:.1f},{s[5]:.1f}) health={s[7]:.0f} coins={s[8]:.0f}')
    if term or trunc:
        print(f'Episode ended at step {i}')
        break
env.close()
