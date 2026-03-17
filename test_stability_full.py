"""Full stability and performance test: 10k steps, reward wrapper, random actions."""
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper
import time

env = SM64RewardWrapper(SM64HeadlessEnv())
obs, info = env.reset()
total_r = 0
episodes = 0
t0 = time.time()

for i in range(10000):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    total_r += r
    if term or trunc:
        episodes += 1
        stats = info.get("terminal_episode_stats", {})
        if episodes <= 5 or episodes % 20 == 0:
            print(
                f"Ep {episodes}: len={stats.get('episode_length',0)} r={total_r:.2f} "
                f"coins={stats.get('coins_collected',0)} cells={stats.get('cells_explored',0)}"
            )
        total_r = 0
        obs, info = env.reset()

elapsed = time.time() - t0
fps = 10000 / elapsed
env.close()
print(f"Done: {episodes} episodes, 10000 steps in {elapsed:.1f}s ({fps:.0f} FPS), 0 crashes")
