"""
Direct PPO training for SM64 - bypasses Sample Factory to avoid
inter-step latency that causes SM64's Xvfb rendering to stall.

Supports N serial environments stepped in a tight loop.
Each env steps in ~4ms, so 4 envs = ~16ms gap between consecutive
calls to the same env (well within the safe threshold).

Usage:
    python3 train_ppo.py                    # 4 envs, fresh start
    python3 train_ppo.py --resume           # resume from checkpoint
    python3 train_ppo.py --n-envs 1         # single env
    python3 train_ppo.py --total-steps 10000000
"""

import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

torch.set_num_threads(1)

from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper


class ActorCritic(nn.Module):
    def __init__(self, n_actions=45):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
        )
        self.img_fc = nn.Sequential(nn.Linear(3136, 512), nn.ReLU())
        self.state_fc = nn.Sequential(
            nn.Linear(14, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
        )
        self.policy = nn.Linear(576, n_actions)
        self.value = nn.Linear(576, 1)

    def forward(self, img, state):
        x_img = self.conv(img)
        x_img = x_img.reshape(x_img.size(0), -1)
        x_img = self.img_fc(x_img)
        x_state = self.state_fc(state)
        x = torch.cat([x_img, x_state], dim=1)
        return self.policy(x), self.value(x)

    def get_action_and_value(self, img, state, action=None):
        logits, val = self.forward(img, state)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), val.squeeze(-1)


class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta**2 * self.count * batch_count / tot_count
        self.var = m2 / tot_count
        self.mean = new_mean
        self.count = tot_count

    def normalize(self, x):
        return (x - self.mean) / np.sqrt(self.var + 1e-8)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--total-steps", type=int, default=10_000_000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--rollout-len", type=int, default=256)
    p.add_argument("--n-epochs", type=int, default=4)
    p.add_argument("--n-minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.05)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--base-port", type=int, default=7654)
    p.add_argument("--base-display", type=int, default=100)
    p.add_argument("--max-episode-steps", type=int, default=1500)
    p.add_argument("--save-dir", type=str, default="./train_dir/ppo_sm64")
    p.add_argument("--save-interval", type=int, default=50_000)
    p.add_argument("--log-interval", type=int, default=5)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def save_checkpoint(args, model, optimizer, state_rms, global_step, ep_count, ep_rewards):
    os.makedirs(args.save_dir, exist_ok=True)
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "state_rms_mean": state_rms.mean,
        "state_rms_var": state_rms.var,
        "state_rms_count": state_rms.count,
        "global_step": global_step,
        "ep_count": ep_count,
        "recent_rewards": ep_rewards[-100:],
    }
    path = os.path.join(args.save_dir, "checkpoint.pt")
    torch.save(ckpt, path)


def load_checkpoint(args, model, optimizer, state_rms):
    path = os.path.join(args.save_dir, "checkpoint.pt")
    if not os.path.exists(path):
        return 0, 0, []
    ckpt = torch.load(path, map_location=args.device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    state_rms.mean = ckpt["state_rms_mean"]
    state_rms.var = ckpt["state_rms_var"]
    state_rms.count = ckpt["state_rms_count"]
    print(f"Resumed from step {ckpt['global_step']}")
    return ckpt["global_step"], ckpt["ep_count"], list(ckpt.get("recent_rewards", []))


def main():
    args = parse_args()
    device = torch.device(args.device)
    N = args.n_envs
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"Creating {N} SM64 environments...", flush=True)
    envs = []
    for i in range(N):
        port = args.base_port + i
        display = f":{args.base_display + i}"
        env = SM64RewardWrapper(
            SM64RLEnv(port=port, max_steps=args.max_episode_steps, display=display)
        )
        envs.append(env)
        print(f"  Env {i}: port={port} display={display}", flush=True)

    n_actions = envs[0].action_space.n
    model = ActorCritic(n_actions).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    state_rms = RunningMeanStd(shape=(14,))

    global_step = 0
    ep_count = 0
    ep_rewards = []

    if args.resume:
        global_step, ep_count, ep_rewards = load_checkpoint(args, model, optimizer, state_rms)

    R = args.rollout_len
    total_batch = N * R
    mb_size = total_batch // args.n_minibatches

    buf_img = torch.zeros((R, N, 4, 84, 84), dtype=torch.uint8)
    buf_state = torch.zeros((R, N, 14), dtype=torch.float32)
    buf_actions = torch.zeros((R, N), dtype=torch.long)
    buf_logprobs = torch.zeros((R, N), dtype=torch.float32)
    buf_rewards = torch.zeros((R, N), dtype=torch.float32)
    buf_dones = torch.zeros((R, N), dtype=torch.float32)
    buf_values = torch.zeros((R, N), dtype=torch.float32)

    current_obs = [None] * N
    ep_reward = [0.0] * N
    for i in range(N):
        obs, info = envs[i].reset()
        current_obs[i] = obs

    last_save_step = global_step
    t_start = time.time()
    last_log_time = t_start
    last_log_step = global_step

    n_updates = (args.total_steps - global_step) // (N * R)
    print(f"Training: {global_step}/{args.total_steps} steps, {n_updates} updates remaining")
    print(f"Device: {device}, Envs: {N}, Rollout: {R}, Batch: {total_batch}, Epochs: {args.n_epochs}")

    for update in range(1, n_updates + 1):
        t_rollout_start = time.time()

        for step in range(R):
            imgs = []
            states = []
            for i in range(N):
                buf_img[step, i] = torch.from_numpy(current_obs[i]["image"])
                raw = current_obs[i]["state"]
                state_rms.update(raw.reshape(1, -1))
                norm = state_rms.normalize(raw).astype(np.float32)
                buf_state[step, i] = torch.from_numpy(norm)
                imgs.append(buf_img[step, i])
                states.append(buf_state[step, i])

            with torch.no_grad():
                img_batch = torch.stack(imgs).float().to(device) / 255.0
                state_batch = torch.stack(states).to(device)
                actions, logprobs, _, values = model.get_action_and_value(img_batch, state_batch)

            buf_actions[step] = actions.cpu()
            buf_logprobs[step] = logprobs.cpu()
            buf_values[step] = values.cpu()

            for i in range(N):
                obs, reward, terminated, truncated, info = envs[i].step(actions[i].item())
                buf_rewards[step, i] = reward
                buf_dones[step, i] = float(terminated or truncated)
                ep_reward[i] += reward
                global_step += 1

                if terminated or truncated:
                    ep_count += 1
                    ep_rewards.append(ep_reward[i])
                    ep_reward[i] = 0.0
                    obs, info = envs[i].reset()
                current_obs[i] = obs

        t_rollout_end = time.time()

        with torch.no_grad():
            imgs = []
            states = []
            for i in range(N):
                imgs.append(torch.from_numpy(current_obs[i]["image"]))
                raw = current_obs[i]["state"]
                norm = state_rms.normalize(raw).astype(np.float32)
                states.append(torch.from_numpy(norm))
            img_batch = torch.stack(imgs).float().to(device) / 255.0
            state_batch = torch.stack(states).to(device)
            _, _, _, next_values = model.get_action_and_value(img_batch, state_batch)
            next_values = next_values.cpu()

        advantages = torch.zeros((R, N))
        lastgaelam = torch.zeros(N)
        for t in reversed(range(R)):
            if t == R - 1:
                next_nonterminal = 1.0 - buf_dones[t]
                next_val = next_values
            else:
                next_nonterminal = 1.0 - buf_dones[t]
                next_val = buf_values[t + 1]
            delta = buf_rewards[t] + args.gamma * next_val * next_nonterminal - buf_values[t]
            lastgaelam = delta + args.gamma * args.gae_lambda * next_nonterminal * lastgaelam
            advantages[t] = lastgaelam
        returns = advantages + buf_values

        b_img = buf_img.reshape(total_batch, 4, 84, 84).float() / 255.0
        b_state = buf_state.reshape(total_batch, 14)
        b_actions = buf_actions.reshape(total_batch)
        b_logprobs = buf_logprobs.reshape(total_batch)
        b_advantages = advantages.reshape(total_batch)
        b_returns = returns.reshape(total_batch)

        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        t_train_start = time.time()
        pg_losses, v_losses, ent_losses = [], [], []

        for epoch in range(args.n_epochs):
            indices = torch.randperm(total_batch)
            for start in range(0, total_batch, mb_size):
                end = start + mb_size
                mb_idx = indices[start:end]

                mb_img = b_img[mb_idx].to(device)
                mb_state = b_state[mb_idx].to(device)
                mb_actions = b_actions[mb_idx].to(device)
                mb_logprobs = b_logprobs[mb_idx].to(device)
                mb_advantages = b_advantages[mb_idx].to(device)
                mb_returns = b_returns[mb_idx].to(device)

                _, new_logprob, entropy, new_value = model.get_action_and_value(
                    mb_img, mb_state, mb_actions
                )
                ratio = (new_logprob - mb_logprobs).exp()
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                v_loss = F.mse_loss(new_value, mb_returns)
                ent_loss = entropy.mean()

                loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * ent_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                ent_losses.append(ent_loss.item())

        t_train_end = time.time()

        if update % args.log_interval == 0:
            now = time.time()
            steps_since_log = global_step - last_log_step
            elapsed_since_log = now - last_log_time
            fps = steps_since_log / elapsed_since_log if elapsed_since_log > 0 else 0

            avg_reward = np.mean(ep_rewards[-100:]) if ep_rewards else 0.0
            rollout_ms = (t_rollout_end - t_rollout_start) * 1000
            train_ms = (t_train_end - t_train_start) * 1000

            print(
                f"Step {global_step:>8d}/{args.total_steps} | "
                f"FPS {fps:6.0f} | "
                f"Reward {avg_reward:7.2f} | "
                f"Episodes {ep_count:5d} | "
                f"PG {np.mean(pg_losses):7.4f} | "
                f"VF {np.mean(v_losses):7.4f} | "
                f"Ent {np.mean(ent_losses):6.4f} | "
                f"Roll {rollout_ms:5.0f}ms Train {train_ms:4.0f}ms",
                flush=True,
            )
            last_log_time = now
            last_log_step = global_step

        if global_step - last_save_step >= args.save_interval:
            save_checkpoint(args, model, optimizer, state_rms, global_step, ep_count, ep_rewards)
            last_save_step = global_step
            print(f"  [Checkpoint saved at step {global_step}]", flush=True)

    save_checkpoint(args, model, optimizer, state_rms, global_step, ep_count, ep_rewards)
    total_time = time.time() - t_start
    print(f"Training complete: {global_step} steps, {ep_count} episodes, {total_time/3600:.1f}h")
    for env in envs:
        env.close()


if __name__ == "__main__":
    main()
