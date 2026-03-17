"""Test multiple resets with wrapper."""
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64HeadlessEnv()
env = SM64RewardWrapper(env)
for ep in range(5):
    obs, info = env.reset()
    print(f"Ep {ep+1} reset OK")
    total_r = 0
    for i in range(300):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        total_r += r
        if term or trunc:
            stats = info.get("terminal_episode_stats", {})
            print(f"  ended at {i}: reward={total_r:.2f} coins={stats.get('coins_collected',0)}")
            break
env.close()
print("Done")
