#!/usr/bin/env python3
"""Evaluate trained policy. Supports --checkpoint and --record (seconds)."""
import argparse
import os
import time
import json
import torch
import numpy as np
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper


class Agent(torch.nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.critic = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, 256), torch.nn.Tanh(),
            torch.nn.Linear(256, 256), torch.nn.Tanh(),
            torch.nn.Linear(256, 1),
        )
        self.actor = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, 256), torch.nn.Tanh(),
            torch.nn.Linear(256, 256), torch.nn.Tanh(),
            torch.nn.Linear(256, act_dim),
        )

    def get_action(self, obs):
        with torch.no_grad():
            logits = self.actor(obs)
            return torch.distributions.Categorical(logits=logits).sample().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="train_dir/headless_vec_ppo/checkpoint.pt")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to run")
    parser.add_argument("--record", type=float, default=0, help="Record for N seconds (0 = use --episodes)")
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = args.checkpoint
    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(base, ckpt_path)
    # Support .zip -> .pt fallback (SB3 uses .zip, we use .pt)
    if not os.path.exists(ckpt_path) and ckpt_path.endswith(".zip"):
        ckpt_path = ckpt_path.replace(".zip", ".pt")
    if not os.path.exists(ckpt_path):
        # Try train_dir default
        ckpt_path = os.path.join(base, "train_dir", "headless_vec_ppo", "checkpoint.pt")
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {args.checkpoint}")
        return 1

    env = SM64RewardWrapper(SM64HeadlessEnv())
    obs_dim = env.observation_space["state"].shape[0]
    act_dim = env.action_space.n
    agent = Agent(obs_dim, act_dim)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    agent.load_state_dict(ckpt["model"])
    agent.eval()

    record_sec = args.record
    record_traj = record_sec > 0
    trajectory = [] if record_traj else None

    num_episodes = args.episodes
    if record_sec > 0:
        print(f"Recording for {record_sec}s...")
        end_time = time.time() + record_sec
    else:
        print(f"Running {num_episodes} episodes...")

    ep = 0
    total_coins_all = []
    total_reward_all = []

    while True:
        if record_sec > 0 and time.time() >= end_time:
            break
        if record_sec == 0 and ep >= num_episodes:
            break

        ep += 1
        obs, info = env.reset()
        total_r, total_coins = 0, 0
        ep_traj = [] if record_traj else None

        for step in range(1500):
            if record_sec > 0 and time.time() >= end_time:
                break
            state_t = torch.tensor(obs["state"], dtype=torch.float32).unsqueeze(0)
            action = agent.get_action(state_t)
            obs, r, term, trunc, info = env.step(action)
            total_r += r
            total_coins = info["coins"]
            if record_traj:
                ep_traj.append({
                    "pos": info["pos"],
                    "action": int(action),
                    "reward": float(r),
                    "coins": info["coins"],
                })
            if step % 300 == 0:
                p = info["pos"]
                print(f"  Ep {ep} Step {step}: pos=({p[0]:.0f},{p[1]:.0f},{p[2]:.0f}) coins={info['coins']}")
            if term or trunc:
                break

        stats = info.get("terminal_episode_stats", info.get("episode_stats", {}))
        cells = stats.get("cells_explored", "?")
        print(f"Ep {ep}: reward={total_r:.0f} coins={total_coins} cells={cells}")
        total_coins_all.append(total_coins)
        total_reward_all.append(total_r)
        if record_traj:
            trajectory.append({"steps": len(ep_traj), "reward": total_r, "coins": total_coins, "trajectory": ep_traj})

    env.close()

    if total_coins_all:
        print(f"\nSummary: {ep} episodes, mean_coins={np.mean(total_coins_all):.1f} max_coins={max(total_coins_all)} mean_reward={np.mean(total_reward_all):.0f}")

    if record_traj and trajectory:
        out_path = os.path.join(base, "recorded_trajectory.json")
        with open(out_path, "w") as f:
            json.dump(trajectory, f, indent=2)
        print(f"Saved trajectory to {out_path}")

    return 0


if __name__ == "__main__":
    exit(main())
