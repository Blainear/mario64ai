from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper
env = SM64RewardWrapper(SM64HeadlessEnv())
obs, info = env.reset()
print("obs state:", obs["state"][:5], "...")
print("pos:", info["pos"])
env.close()
