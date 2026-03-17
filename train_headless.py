"""PPO training for headless SM64 environment using CleanRL-style single-file PPO."""
import argparse
import time
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper


def make_env(env_id=0):
    env = SM64HeadlessEnv()
    env = SM64RewardWrapper(env)
    return env


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, act_dim), std=0.01),
        )

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=10_000_000)
    parser.add_argument("--rollout-len", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--n-minibatches", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.05)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save-interval", type=int, default=50_000)
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--save-dir", type=str, default="train_dir/headless_ppo")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    # Resolve to absolute path before env changes cwd (env chdirs to sm64-port)
    args.save_dir = os.path.abspath(args.save_dir)

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    env = make_env()
    obs_dim = env.observation_space["state"].shape[0]
    act_dim = env.action_space.n

    agent = Agent(obs_dim, act_dim).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    global_step = 0
    if args.resume:
        ckpt_path = os.path.join(args.save_dir, "checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            agent.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            global_step = ckpt["global_step"]
            print(f"Resumed from step {global_step}")

    # Storage
    R = args.rollout_len
    obs_buf = torch.zeros(R, obs_dim, device=device)
    act_buf = torch.zeros(R, dtype=torch.long, device=device)
    logp_buf = torch.zeros(R, device=device)
    rew_buf = torch.zeros(R, device=device)
    done_buf = torch.zeros(R, device=device)
    val_buf = torch.zeros(R, device=device)

    obs_dict, _ = env.reset()
    obs_t = torch.tensor(obs_dict["state"], dtype=torch.float32, device=device)
    done = False

    num_updates = (args.total_steps - global_step) // R
    episode_reward = 0.0
    episode_len = 0
    episodes = 0
    best_reward = -float("inf")
    start_time = time.time()

    for update in range(1, num_updates + 1):
        # Rollout
        for step in range(R):
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(obs_t.unsqueeze(0))

            obs_buf[step] = obs_t
            act_buf[step] = action.item()
            logp_buf[step] = logprob.item()
            val_buf[step] = value.item()

            obs_dict, reward, terminated, truncated, info = env.step(action.item())
            done = terminated or truncated
            rew_buf[step] = reward
            done_buf[step] = float(done)
            episode_reward += reward
            episode_len += 1

            if done:
                episodes += 1
                stats = info.get("terminal_episode_stats", {})
                if update % args.log_interval == 0 or episodes <= 5:
                    print(
                        f"  Ep {episodes}: len={episode_len} r={episode_reward:.2f} "
                        f"coins={stats.get('coins_collected', 0)} "
                        f"cells={stats.get('cells_explored', 0)} "
                        f"deaths={stats.get('death_terminations', 0)} "
                        f"stuck={stats.get('stuck_terminations', 0)}"
                    )
                if episode_reward > best_reward:
                    best_reward = episode_reward
                episode_reward = 0.0
                episode_len = 0
                obs_dict, _ = env.reset()

            obs_t = torch.tensor(obs_dict["state"], dtype=torch.float32, device=device)

        global_step += R

        # GAE
        with torch.no_grad():
            next_value = agent.get_value(obs_t.unsqueeze(0)).item()
        advantages = torch.zeros(R, device=device)
        lastgaelam = 0
        for t in reversed(range(R)):
            if t == R - 1:
                nextnonterminal = 1.0 - float(done)
                nextvalues = next_value
            else:
                nextnonterminal = 1.0 - done_buf[t + 1]
                nextvalues = val_buf[t + 1]
            delta = rew_buf[t] + args.gamma * nextvalues * nextnonterminal - val_buf[t]
            advantages[t] = lastgaelam = (
                delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            )
        returns = advantages + val_buf

        # PPO update
        batch_size = R
        minibatch_size = batch_size // args.n_minibatches
        indices = np.arange(batch_size)

        pg_losses, vf_losses, ent_losses = [], [], []
        for epoch in range(args.n_epochs):
            np.random.shuffle(indices)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_idx = indices[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    obs_buf[mb_idx], act_buf[mb_idx]
                )
                logratio = newlogprob - logp_buf[mb_idx]
                ratio = logratio.exp()

                mb_adv = advantages[mb_idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(
                    ratio, 1 - args.clip_coef, 1 + args.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                vf_loss = 0.5 * ((newvalue - returns[mb_idx]) ** 2).mean()

                entropy_loss = entropy.mean()

                loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * vf_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

                pg_losses.append(pg_loss.item())
                vf_losses.append(vf_loss.item())
                ent_losses.append(entropy_loss.item())

        # Logging
        if update % args.log_interval == 0:
            elapsed = time.time() - start_time
            fps = global_step / elapsed
            print(
                f"Step {global_step:>10}/{args.total_steps} | "
                f"FPS {fps:>6.0f} | "
                f"Reward {episode_reward:>7.2f} | "
                f"Episodes {episodes:>6} | "
                f"PG {np.mean(pg_losses):>8.4f} | "
                f"VF {np.mean(vf_losses):>8.4f} | "
                f"Ent {np.mean(ent_losses):>6.4f}"
            )

        # Save
        if global_step % args.save_interval < R:
            ckpt_path = os.path.join(args.save_dir, "checkpoint.pt")
            torch.save(
                {
                    "model": agent.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "global_step": global_step,
                },
                ckpt_path,
            )
            print(f"  Saved checkpoint at step {global_step}")

    # Final save
    ckpt_path = os.path.join(args.save_dir, "checkpoint.pt")
    torch.save(
        {
            "model": agent.state_dict(),
            "optimizer": optimizer.state_dict(),
            "global_step": global_step,
        },
        ckpt_path,
    )
    env.close()
    elapsed = time.time() - start_time
    print(f"\nDone! {global_step} steps in {elapsed:.0f}s ({global_step/elapsed:.0f} FPS)")
    print(f"Best episode reward: {best_reward:.2f}")


if __name__ == "__main__":
    main()
