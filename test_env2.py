# Save as test_env2.py
import time
from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64RLEnv(port=7654, max_steps=1500, display=':100')
env = SM64RewardWrapper(env)

try:
    obs, info = env.reset()
    print(f'Reset OK. image: {obs["image"].shape}, state: {obs["state"].shape}')

    img_max = obs["image"].max()
    if img_max == 0:
        raise SystemExit("FAIL: obs['image'] is all zeros (black frames) — rendering may be disabled")
    print(f"Frames not black: obs['image'].max() = {img_max}")

    start = time.monotonic()
    n_steps = 5000
    for i in range(n_steps):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            obs, info = env.reset()
    elapsed = time.monotonic() - start
    fps = n_steps / elapsed
    print(f'{n_steps} steps in {elapsed:.2f}s: {fps:.1f} FPS ({elapsed/n_steps*1000:.2f} ms/step)')
    if fps < 100:
        print(f"WARNING: FPS {fps:.1f} < 100")
    else:
        print("FPS > 100 OK")
except Exception as e:
    print(f'Error: {e}')
finally:
    env.close()
