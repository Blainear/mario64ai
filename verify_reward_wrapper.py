"""Verify reward wrapper works with headless env."""
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64HeadlessEnv()
env = SM64RewardWrapper(env)
obs, info = env.reset()
total_r = 0
episodes = 0
for i in range(3000):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    total_r += r
    if term or trunc:
        episodes += 1
        stats = info.get("terminal_episode_stats", {})
        print(
            f"Ep {episodes}: len={stats.get('episode_length',0)} reward={total_r:.2f} coins={stats.get('coins_collected',0)} cells={stats.get('cells_explored',0)}"
        )
        total_r = 0
        obs, info = env.reset()
env.close()
print(f"Done: {episodes} episodes in 5000 steps")
