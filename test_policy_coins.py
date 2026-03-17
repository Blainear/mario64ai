import torch, numpy as np
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper
import torch.nn as nn
from torch.distributions import Categorical

class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.critic = nn.Sequential(nn.Linear(20,256), nn.Tanh(), nn.Linear(256,256), nn.Tanh(), nn.Linear(256,1))
        self.actor  = nn.Sequential(nn.Linear(20,256), nn.Tanh(), nn.Linear(256,256), nn.Tanh(), nn.Linear(256,45))
    def get_action(self, obs):
        with torch.no_grad():
            return Categorical(logits=self.actor(obs)).sample().item()

env = SM64RewardWrapper(SM64HeadlessEnv())
agent = Agent()
import os
base = os.path.dirname(os.path.abspath(__file__))
ckpt = torch.load(os.path.join(base, 'train_dir', 'headless_vec_ppo', 'checkpoint.pt'), map_location='cpu')
agent.load_state_dict(ckpt['model'])
agent.eval()

obs, info = env.reset()
total_coins = 0
for step in range(1500):
    state_t = torch.tensor(obs['state'], dtype=torch.float32).unsqueeze(0)
    action = agent.get_action(state_t)
    obs, r, term, trunc, info = env.step(action)
    if info['coins'] > total_coins:
        total_coins = info['coins']
        print(f'Step {step}: coin! total={total_coins} pos=({info["pos"][0]:.0f},{info["pos"][1]:.0f},{info["pos"][2]:.0f})')
    if term or trunc: break

print(f'Final: coins={total_coins} cells={info.get("cells","?")}')
env.close()
