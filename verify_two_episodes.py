"""Test exactly 2 episodes to isolate reset crash."""
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64HeadlessEnv()
env = SM64RewardWrapper(env)
for ep in range(2):
    print(f"Ep {ep+1}: resetting...")
    obs, info = env.reset()
    print(f"Ep {ep+1}: reset OK, stepping...")
    total_r = 0
    for i in range(500):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        total_r += r
        if term or trunc:
            stats = info.get("terminal_episode_stats", {})
            print(f"Ep {ep+1}: ended at {i} reward={total_r:.2f} coins={stats.get('coins_collected',0)} cells={stats.get('cells_explored',0)}")
            break
env.close()
print("Done")
