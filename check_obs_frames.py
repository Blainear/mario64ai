"""Check if obs['image'] is non-black when using current binary."""
from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper

env = SM64RLEnv(port=7666, max_steps=1500, display=":112")
env = SM64RewardWrapper(env)
obs, _ = env.reset()
print(f"image max: {obs['image'].max()}, mean: {obs['image'].mean():.2f}")
for i in range(10):
    obs, r, t, tr, info = env.step(env.action_space.sample())
    print(f"step {i}: image max={obs['image'].max()}, mean={obs['image'].mean():.2f}")
env.close()
