import os
import subprocess
import time
from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper

DISPLAY = ":100"


def ensure_xvfb(display: str):
    """Start Xvfb for this display if not already running."""
    display_num = display.replace(":", "")
    lock_file = f"/tmp/.X{display_num}-lock"
    if os.path.exists(lock_file):
        return
    try:
        subprocess.Popen(
            ["Xvfb", display, "-screen", "0", "320x240x24", "-ac", "+extension", "GLX"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(2)
    except FileNotFoundError:
        print(f"WARNING: Xvfb not found, display {display} may not work")


ensure_xvfb(DISPLAY)

env = SM64RLEnv(
    port=7654,
    max_steps=1500,
    display=DISPLAY,
    sm64_path='/mnt/f/mario64ai/build/us_pc/sm64.us'
)
env = SM64RewardWrapper(env)

try:
    obs, info = env.reset()
    print(f'Reset OK. image: {obs["image"].shape}, state: {obs["state"].shape}')

    start = time.time()
    for i in range(100):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            obs, info = env.reset()
    elapsed = time.time() - start
    print(f'100 steps: {100/elapsed:.1f} FPS ({elapsed/100*1000:.1f} ms/step)')
except Exception as e:
    print(f'Error: {e}')
finally:
    env.close()
