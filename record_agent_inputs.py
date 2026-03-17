import torch, json, os
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper

class Agent(torch.nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.critic = torch.nn.Sequential(torch.nn.Linear(obs_dim, 256), torch.nn.Tanh(), torch.nn.Linear(256, 256), torch.nn.Tanh(), torch.nn.Linear(256, 1))
        self.actor = torch.nn.Sequential(torch.nn.Linear(obs_dim, 256), torch.nn.Tanh(), torch.nn.Linear(256, 256), torch.nn.Tanh(), torch.nn.Linear(256, 45))
    def get_action(self, obs):
        with torch.no_grad():
            return torch.distributions.Categorical(logits=self.actor(obs)).sample().item()

env = SM64RewardWrapper(SM64HeadlessEnv(max_steps=3000), max_steps=3000)
obs_dim = env.observation_space['state'].shape[0]
agent = Agent(obs_dim, 45)
ckpt = torch.load('/mnt/f/mario64ai/train_dir/headless_vec_ppo/checkpoint.pt', map_location='cpu')
agent.load_state_dict(ckpt['model'])
agent.eval()

stick_dirs = [(0,0),(0,127),(0,-127),(127,0),(-127,0),(90,90),(-90,90),(90,-90),(-90,-90)]
button_combos = [0, 0x8000, 0x4000, 0x2000, 0x8000|0x0020]  # none, A, B, Z, A+Z

inputs = []
obs, info = env.reset()
for step in range(3000):
        state_t = torch.tensor(obs['state'], dtype=torch.float32).unsqueeze(0)
        action = agent.get_action(state_t)
        stick_idx = action % 9
        btn_idx = action // 9
        sx, sy = stick_dirs[stick_idx]
        btn = button_combos[btn_idx]
        inputs.append({'frame': len(inputs), 'stick_x': sx, 'stick_y': sy, 'buttons': btn})
        obs, r, term, trunc, info = env.step(action)
        if term or trunc:
            break

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'agent_inputs.json')
with open(out_path, 'w') as f:
    json.dump(inputs, f)
print(f'Saved {len(inputs)} frames to {out_path}')
env.close()
