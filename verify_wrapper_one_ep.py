"""Run one full episode with wrapper - no reset after term."""
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64HeadlessEnv()
env = SM64RewardWrapper(env)
obs, info = env.reset()
print("Reset OK")
total_r = 0
for i in range(2000):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    total_r += r
    if i % 200 == 0:
        print(f"Step {i}: r={total_r:.2f}")
    if term or trunc:
        stats = info.get("terminal_episode_stats", {})
        print(f"Ep ended at {i}: len={stats.get('episode_length',0)} reward={total_r:.2f} coins={stats.get('coins_collected',0)}")
        break
print("Calling close...")
env.close()
print("Done")
