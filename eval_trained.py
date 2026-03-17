import os
import torch
import numpy as np
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper

# Load model
class Agent(torch.nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.critic = torch.nn.Sequential(torch.nn.Linear(obs_dim, 256), torch.nn.Tanh(), torch.nn.Linear(256, 256), torch.nn.Tanh(), torch.nn.Linear(256, 1))
        self.actor = torch.nn.Sequential(torch.nn.Linear(obs_dim, 256), torch.nn.Tanh(), torch.nn.Linear(256, 256), torch.nn.Tanh(), torch.nn.Linear(256, act_dim))
    def get_action(self, obs):
        with torch.no_grad():
            logits = self.actor(obs)
            return torch.distributions.Categorical(logits=logits).sample().item()

base = os.path.dirname(os.path.abspath(__file__))
env = SM64RewardWrapper(SM64HeadlessEnv())
obs_dim = env.observation_space['state'].shape[0]
agent = Agent(obs_dim, env.action_space.n)
ckpt = torch.load(os.path.join(base, 'train_dir', 'headless_vec_ppo', 'checkpoint.pt'), map_location='cpu')
agent.load_state_dict(ckpt['model'])
agent.eval()

for ep in range(5):
    obs, info = env.reset()
    total_r, total_coins, max_dist = 0, 0, 0
    for step in range(1500):
        state_t = torch.tensor(obs['state'], dtype=torch.float32).unsqueeze(0)
        action = agent.get_action(state_t)
        obs, r, term, trunc, info = env.step(action)
        total_r += r
        total_coins = info['coins']
        dist = np.sqrt((info['pos'][0] + 6558)**2 + (info['pos'][2] - 6464)**2)
        max_dist = max(max_dist, dist)
        if step % 300 == 0:
            p = info['pos']
            print(f'  Step {step}: pos=({p[0]:.0f},{p[1]:.0f},{p[2]:.0f}) coins={info["coins"]}')
        if term or trunc: break
    stats = info.get("terminal_episode_stats", info.get("episode_stats", {}))
    print(f'Ep {ep+1}: reward={total_r:.0f} coins={total_coins} max_dist={max_dist:.0f} cells={stats.get("cells_explored", "?")}')
    print()
env.close()
