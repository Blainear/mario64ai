"""Test the updated _boot_to_bob and _soft_reset_to_bob end to end."""
import time
from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64RLEnv(port=7654, max_steps=500, display=':100')
env = SM64RewardWrapper(env)

try:
    print("=== Boot reset ===")
    t0 = time.monotonic()
    obs, info = env.reset()
    t1 = time.monotonic()
    raw = env.unwrapped
    s = raw._recv_state()
    raw._send_action(0, 0, 0)
    print(f"Boot took {(t1-t0)*1000:.0f}ms")
    print(f"Level={s['level']} pos=({s['pos'][0]:.0f},{s['pos'][1]:.0f},{s['pos'][2]:.0f}) health={s['health']}")
    print(f"Observation: image={obs['image'].shape}, state={obs['state'].shape}")

    print("\n=== 50 random steps ===")
    for i in range(50):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        if i == 49:
            s2 = env.unwrapped._recv_state()
            env.unwrapped._send_action(0, 0, 0)
            print(f"After 50 steps: level={s2['level']} pos=({s2['pos'][0]:.0f},{s2['pos'][1]:.0f},{s2['pos'][2]:.0f})")

    print("\n=== Soft reset ===")
    t2 = time.monotonic()
    obs, info = env.reset()
    t3 = time.monotonic()
    s3 = env.unwrapped._recv_state()
    env.unwrapped._send_action(0, 0, 0)
    print(f"Soft reset took {(t3-t2)*1000:.0f}ms")
    print(f"Level={s3['level']} pos=({s3['pos'][0]:.0f},{s3['pos'][1]:.0f},{s3['pos'][2]:.0f}) health={s3['health']}")

    print("\n=== 200 steps + FPS measurement ===")
    start = time.monotonic()
    for i in range(200):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            obs, info = env.reset()
    elapsed = time.monotonic() - start
    print(f"200 steps in {elapsed:.2f}s: {200/elapsed:.1f} FPS ({elapsed/200*1000:.2f} ms/step)")

    print("\nDone.")
except Exception as e:
    print(f"Error: {e}")
    import traceback; traceback.print_exc()
finally:
    env.close()
