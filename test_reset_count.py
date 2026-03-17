"""Find which reset crashes."""
from sm64_headless_env import SM64HeadlessEnv

env = SM64HeadlessEnv()
for ep in range(30):
    obs, info = env.reset()
    print(f"Reset {ep} OK", flush=True)
    for i in range(50):
        obs, r, term, trunc, info = env.step(0)
env.close()
print("All resets OK")
