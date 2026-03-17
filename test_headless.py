"""
Test headless SM64 env: run 10000 random steps, print FPS and crash count.
"""

import time
import numpy as np
from sm64_headless_env import SM64HeadlessEnv


def main():
    print("Loading SM64 headless env...")
    env = SM64HeadlessEnv(max_steps=100000)
    obs, info = env.reset()
    print(f"Reset OK. Obs shape: {obs['state'].shape}")

    n_steps = 10000
    n_actions = env.action_space.n
    crash_count = 0  # resets due to death
    death_count = 0

    t0 = time.perf_counter()
    for i in range(n_steps):
        try:
            action = np.random.randint(0, n_actions)
            obs, reward, terminated, truncated, info = env.step(action)
            if info.get("dead"):
                death_count += 1
            if terminated:
                crash_count += 1
                obs, info = env.reset()
            elif truncated:
                obs, info = env.reset()
        except Exception as e:
            crash_count += 1
            print(f"Crash at step {i}: {e}")
            obs, info = env.reset()
    t1 = time.perf_counter()

    elapsed = t1 - t0
    fps = n_steps / elapsed if elapsed > 0 else 0
    print(f"Steps: {n_steps}")
    print(f"Time: {elapsed:.2f}s")
    print(f"FPS: {fps:.1f}")
    print(f"Crash count: {crash_count}")
    print(f"Death count: {death_count}")

    env.close()
    print("Done.")


if __name__ == "__main__":
    main()
