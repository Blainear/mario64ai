"""Test if adding delays between steps (simulating Sample Factory overhead)
causes the same progressive slowdown seen in training."""
import time
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

from sm64_rl_env import SM64RLEnv

env = SM64RLEnv(port=7654, max_steps=1500, display=":100")
obs, info = env.reset()
print(f"Reset done. SM64 pid={env.process.pid}")

# Test with different delays between steps
for delay_ms, n_steps in [(0, 500), (5, 500), (20, 500), (50, 300)]:
    times = []
    for i in range(n_steps):
        t0 = time.perf_counter()
        action = env.action_space.sample()
        obs, reward, done, trunc, info = env.step(action)
        t1 = time.perf_counter()
        dt = (t1 - t0) * 1000
        times.append(dt)
        if done or trunc:
            obs, info = env.reset()
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)

    avg = sum(times) / len(times)
    first_100 = sum(times[:100]) / 100
    last_100 = sum(times[-100:]) / 100
    print(f"Delay={delay_ms}ms ({n_steps} steps): "
          f"avg={avg:.1f}ms first100={first_100:.1f}ms last100={last_100:.1f}ms "
          f"FPS={1000/avg:.0f}")

env.close()
