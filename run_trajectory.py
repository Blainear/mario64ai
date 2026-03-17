import json, torch, numpy as np
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper
import torch.nn as nn
from torch.distributions import Categorical

class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.critic = nn.Sequential(nn.Linear(obs_dim,256), nn.Tanh(), nn.Linear(256,256), nn.Tanh(), nn.Linear(256,1))
        self.actor  = nn.Sequential(nn.Linear(obs_dim,256), nn.Tanh(), nn.Linear(256,256), nn.Tanh(), nn.Linear(256,45))
    def get_action(self, obs):
        with torch.no_grad():
            return Categorical(logits=self.actor(obs)).sample().item()

env = SM64RewardWrapper(SM64HeadlessEnv())
obs_dim = env.observation_space['state'].shape[0]
agent = Agent(obs_dim, 45)
import os
_script_dir = os.path.dirname(os.path.abspath(__file__))
ckpt = torch.load(os.path.join(_script_dir, 'train_dir', 'headless_vec_ppo', 'checkpoint.pt'), map_location='cpu')
agent.load_state_dict(ckpt['model'])
agent.eval()

obs, info = env.reset()
frames = []
for step in range(1500):
    state_t = torch.tensor(obs['state'], dtype=torch.float32).unsqueeze(0)
    action = agent.get_action(state_t)
    obs, r, term, trunc, info = env.step(action)
    frames.append({'step': step, 'x': float(info['pos'][0]), 'y': float(info['pos'][1]), 'z': float(info['pos'][2]), 'coins': int(info['coins']), 'reward': float(r)})
    if term or trunc: break

with open('trajectory_data.json', 'w') as f:
    json.dump(frames, f)
print(f'Saved {len(frames)} frames')
env.close()
