import time
from sm64_rl_env import SM64RLEnv

print("=== Testing TWO SM64 instances concurrently ===")

env0 = SM64RLEnv(port=7654, max_steps=1500, display=':100')
env0._first_boot_done = True
print("Booting env 0 (port 7654, display :100)...")
t0 = time.monotonic()
obs0, _ = env0.reset()
print(f"  Env 0 boot: {time.monotonic()-t0:.1f}s, image max={obs0['image'].max()}")

env1 = SM64RLEnv(port=7655, max_steps=1500, display=':101')
env1._first_boot_done = True
print("Booting env 1 (port 7655, display :101)...")
t1 = time.monotonic()
obs1, _ = env1.reset()
print(f"  Env 1 boot: {time.monotonic()-t1:.1f}s, image max={obs1['image'].max()}")

print("\nStepping both envs 200 times (serial)...")
start = time.monotonic()
for i in range(200):
    obs0, r0, term0, trunc0, info0 = env0.step(env0.action_space.sample())
    if term0 or trunc0:
        obs0, _ = env0.reset()
    obs1, r1, term1, trunc1, info1 = env1.step(env1.action_space.sample())
    if term1 or trunc1:
        obs1, _ = env1.reset()
elapsed = time.monotonic() - start
print(f"400 total steps in {elapsed:.2f}s = {400/elapsed:.1f} FPS")

env0.close()
env1.close()
print("Done")
