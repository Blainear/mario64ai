"""PPO training with vectorized headless SM64 environments (single-process, multi-.so)."""
import argparse
import time
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from vec_single_process import VecSingleProcess


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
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
    parser.add_argument("--n-envs", type=int, default=8)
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
    parser.add_argument("--save-interval", type=int, default=100_000)
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--save-dir", type=str, default="train_dir/headless_vec_ppo")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    # Resolve to absolute path before env changes cwd (env chdirs to sm64-port)
    args.save_dir = os.path.abspath(args.save_dir)

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    N = args.n_envs
    R = args.rollout_len
    batch_size = N * R

    print(f"Starting {N} vectorized headless SM64 environments...")
    vec_env = VecSingleProcess(N)
    obs_dim = vec_env.envs[0].observation_space["state"].shape[0]
    act_dim = vec_env.envs[0].action_space.n
    print(f"  obs_dim={obs_dim} act_dim={act_dim} (expect 24, 45)")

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
    obs_buf = torch.zeros(R, N, obs_dim, device=device)
    act_buf = torch.zeros(R, N, dtype=torch.long, device=device)
    logp_buf = torch.zeros(R, N, device=device)
    rew_buf = torch.zeros(R, N, device=device)
    done_buf = torch.zeros(R, N, device=device)
    val_buf = torch.zeros(R, N, device=device)

    # Initial reset
    obs_list = vec_env.reset_all()
    for i, o in enumerate(obs_list):
        if not isinstance(o, dict) or "state" not in o:
            print(f"Bad obs from worker {i}: {type(o)} {str(o)[:100]}")
            raise RuntimeError(f"Worker {i} returned invalid observation")
    obs_t = torch.tensor(
        np.array([o["state"] for o in obs_list]), dtype=torch.float32, device=device
    )

    num_updates = (args.total_steps - global_step) // batch_size
    episode_rewards = [0.0] * N
    episode_lengths = [0] * N
    episodes = 0
    best_reward = -float("inf")
    recent_rewards = []
    recent_coins = []
    recent_lengths = []
    start_time = time.time()

    for update in range(1, num_updates + 1):
        # Rollout
        for step in range(R):
            with torch.no_grad():
                actions, logprobs, _, values = agent.get_action_and_value(obs_t)

            obs_buf[step] = obs_t
            act_buf[step] = actions
            logp_buf[step] = logprobs
            val_buf[step] = values.squeeze(-1)

            action_list = actions.cpu().numpy().tolist()
            results = vec_env.step_all(action_list)

            for i, (obs, reward, terminated, truncated, info) in enumerate(results):

                rew_buf[step, i] = reward
                done_buf[step, i] = float(terminated or truncated)
                episode_rewards[i] += reward
                episode_lengths[i] += 1

                if terminated or truncated:
                    episodes += 1
                    stats = info.get("terminal_episode_stats", {})
                    coins = stats.get("coins_collected", 0)
                    recent_rewards.append(episode_rewards[i])
                    recent_coins.append(coins)
                    recent_lengths.append(episode_lengths[i])
                    if len(recent_rewards) > 100:
                        recent_rewards = recent_rewards[-100:]
                        recent_coins = recent_coins[-100:]
                        recent_lengths = recent_lengths[-100:]
                    if episode_rewards[i] > best_reward:
                        best_reward = episode_rewards[i]
                    if episodes <= 10 or episodes % 50 == 0:
                        print(
                            f"  Ep {episodes}: len={episode_lengths[i]} "
                            f"r={episode_rewards[i]:.2f} "
                            f"coins={stats.get('coins_collected', 0)} "
                            f"cells={stats.get('cells_explored', 0)}"
                        )
                    episode_rewards[i] = 0.0
                    episode_lengths[i] = 0

                obs_t[i] = torch.tensor(
                    obs["state"], dtype=torch.float32, device=device
                )

        global_step += batch_size

        # GAE
        with torch.no_grad():
            next_values = agent.get_value(obs_t).squeeze(-1)
        advantages = torch.zeros(R, N, device=device)
        lastgaelam = torch.zeros(N, device=device)
        for t in reversed(range(R)):
            if t == R - 1:
                nextnonterminal = 1.0 - done_buf[t]
                nextvalues = next_values
            else:
                nextnonterminal = 1.0 - done_buf[t + 1]
                nextvalues = val_buf[t + 1]
            delta = (
                rew_buf[t]
                + args.gamma * nextvalues * nextnonterminal
                - val_buf[t]
            )
            lastgaelam = (
                delta
                + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            )
            advantages[t] = lastgaelam
        returns = advantages + val_buf

        # Flatten
        b_obs = obs_buf.reshape(-1, obs_dim)
        b_act = act_buf.reshape(-1)
        b_logp = logp_buf.reshape(-1)
        b_adv = advantages.reshape(-1)
        b_ret = returns.reshape(-1)
        b_val = val_buf.reshape(-1)

        # PPO update
        indices = np.arange(batch_size)
        minibatch_size = batch_size // args.n_minibatches
        pg_losses, vf_losses, ent_losses = [], [], []

        for epoch in range(args.n_epochs):
            np.random.shuffle(indices)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb = indices[start:end]

                _, newlogp, entropy, newval = agent.get_action_and_value(
                    b_obs[mb], b_act[mb]
                )
                ratio = (newlogp - b_logp[mb]).exp()

                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(
                    ratio, 1 - args.clip_coef, 1 + args.clip_coef
                )
                pg_loss = torch.max(pg1, pg2).mean()
                vf_loss = 0.5 * ((newval.squeeze() - b_ret[mb]) ** 2).mean()
                ent_loss = entropy.mean()

                loss = pg_loss - args.ent_coef * ent_loss + args.vf_coef * vf_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

                pg_losses.append(pg_loss.item())
                vf_losses.append(vf_loss.item())
                ent_losses.append(ent_loss.item())

        # Logging
        if update % args.log_interval == 0:
            elapsed = time.time() - start_time
            fps = global_step / elapsed
            avg_r = np.mean(recent_rewards) if recent_rewards else 0
            mean_coins = np.mean(recent_coins) if recent_coins else 0
            max_coins = max(recent_coins) if recent_coins else 0
            mean_len = np.mean(recent_lengths) if recent_lengths else 0
            print(
                f"Step {global_step:>10}/{args.total_steps} | "
                f"FPS {fps:>6.0f} | "
                f"AvgR {avg_r:>7.2f} | "
                f"BestR {best_reward:>7.2f} | "
                f"coins {mean_coins:>5.1f} max {max_coins:>2} | "
                f"len {mean_len:>5.0f} | "
                f"Eps {episodes:>6} | "
                f"PG {np.mean(pg_losses):>8.4f} | "
                f"VF {np.mean(vf_losses):>8.4f} | "
                f"Ent {np.mean(ent_losses):>6.4f}"
            )

        # Save
        if global_step % args.save_interval < batch_size:
            ckpt_path = os.path.join(args.save_dir, "checkpoint.pt")
            torch.save(
                {
                    "model": agent.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "global_step": global_step,
                },
                ckpt_path,
            )
            mean_coins = np.mean(recent_coins) if recent_coins else 0
            max_coins = max(recent_coins) if recent_coins else 0
            print(f"  Saved checkpoint at step {global_step} | mean_coins={mean_coins:.1f} max_coins={max_coins}")
            print(f"  Run: python3 eval_headless.py  # or eval_trained.py for 30-60s visual eval")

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
    vec_env.close()
    elapsed = time.time() - start_time
    print(f"\nDone! {global_step} steps in {elapsed:.0f}s ({global_step/elapsed:.0f} FPS)")
    print(f"Best episode reward: {best_reward:.2f}")


if __name__ == "__main__":
    main()
