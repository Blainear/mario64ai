from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper
import subprocess

env = SM64RLEnv(port=7654, max_steps=1500, display=':100')
env = SM64RewardWrapper(env)
try:
    obs, info = env.reset()
    print(f'OK: image max={obs["image"].max()}, state={obs["state"].shape}')
except Exception as e:
    print(f'FAILED: {e}')
    r = subprocess.run(['pgrep', '-af', 'sm64'], capture_output=True, text=True)
    print(f'SM64 procs: {r.stdout or "(none)"}')
    r2 = subprocess.run(['pgrep', '-af', 'Xvfb'], capture_output=True, text=True)
    print(f'Xvfb procs: {r2.stdout or "(none)"}')
env.close()
