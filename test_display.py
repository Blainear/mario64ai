import time
import sys
from sm64_rl_env import SM64RLEnv

display = sys.argv[1] if len(sys.argv) > 1 else ":101"
port = int(sys.argv[2]) if len(sys.argv) > 2 else 7700

print(f"Testing SM64 on display {display} port {port}")
env = SM64RLEnv(port=port, max_steps=1500, display=display)
try:
    obs, info = env.reset()
    print(f"Boot OK: image max={obs['image'].max()}")
    start = time.monotonic()
    for i in range(200):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            obs, info = env.reset()
    elapsed = time.monotonic() - start
    print(f"200 steps in {elapsed:.2f}s = {200/elapsed:.1f} FPS")
except Exception as e:
    print(f"FAILED: {e}")
finally:
    env.close()
