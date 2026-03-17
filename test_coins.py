from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper
env = SM64RewardWrapper(SM64HeadlessEnv())
obs, info = env.reset()
print(f'After reset: pos={info["pos"]}, coins={info["coins"]}')
# Walk around for 500 steps collecting anything
total_coins = 0
for i in range(500):
    obs, r, term, trunc, info = env.step(1)  # forward
    if info['coins'] > total_coins:
        total_coins = info['coins']
        print(f'  Step {i}: collected coin! total={total_coins} pos={info["pos"]}')
print(f'Final: coins={total_coins}')
env.close()
