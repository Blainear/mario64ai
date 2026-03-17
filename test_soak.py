"""Soak test: 2000 random steps with resets, tracking crash frequency."""
import time, random
from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64RLEnv(port=7654, max_steps=300, display=':100')
env = SM64RewardWrapper(env)

crashes = 0
resets = 0
total_steps = 0
TOTAL = 2000

try:
    obs, info = env.reset()
    resets += 1
    t0 = time.monotonic()

    for step in range(TOTAL):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        total_steps += 1

        if info.get("dead") and r == -20.0 and env.unwrapped.sock is None:
            crashes += 1
            print(f"  CRASH at step {step} (crash #{crashes})", flush=True)

        if term or trunc:
            obs, info = env.reset()
            resets += 1

        if step % 500 == 499:
            elapsed = time.monotonic() - t0
            fps = total_steps / elapsed
            print(f"Step {step+1}: {total_steps} steps, {resets} resets, {crashes} crashes, {fps:.1f} FPS", flush=True)

    elapsed = time.monotonic() - t0
    fps = total_steps / elapsed
    print(f"\nDone: {total_steps} steps in {elapsed:.1f}s = {fps:.1f} FPS")
    print(f"Resets: {resets}, Crashes: {crashes}")
    if crashes:
        print(f"Crash rate: 1 per {total_steps/crashes:.0f} steps")
    else:
        print("No crashes!")
except Exception as e:
    print(f"FATAL: {e}")
    import traceback; traceback.print_exc()
finally:
    env.close()
