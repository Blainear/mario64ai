#!/usr/bin/env python3
"""BC fine-tune: improve policy to follow TAS expert demonstrations.
Usage:
  python3 prepare_tas_dataset.py --replay agent_inputs.json -o tas_expert_dataset.npz
  python3 bc_finetune.py --checkpoint train_dir/headless_vec_ppo/checkpoint.pt --dataset tas_expert_dataset.npz
  python3 live_policy_client.py --checkpoint train_dir/headless_vec_ppo/checkpoint_bc_tas.pt --duration 120
"""
import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class Agent(nn.Module):
    """Same architecture as train_headless_vec / live_policy_client."""
    def __init__(self, obs_dim=24, act_dim=45):
        super().__init__()
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
            nn.Linear(256, 1),
        )
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
            nn.Linear(256, act_dim),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="train_dir/headless_vec_ppo/checkpoint.pt")
    p.add_argument("--dataset", default="tas_expert_dataset.npz")
    p.add_argument("--output", "--save-as", dest="output", default=None,
                   help="Output path (default: checkpoint_bc_tas.pt next to checkpoint)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-weight", type=float, default=0.01)
    p.add_argument("--bc-weight", type=float, default=0.15,
                   help="How strongly to follow TAS (0.08=gentle, 0.15=moderate, 1.0=full BC)")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = args.checkpoint if os.path.isabs(args.checkpoint) else os.path.join(base, args.checkpoint)
    data_path = args.dataset if os.path.isabs(args.dataset) else os.path.join(base, args.dataset)

    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        return 1
    if not os.path.exists(data_path):
        print(f"Dataset not found: {data_path}")
        print("Run: python3 prepare_tas_dataset.py --replay agent_inputs.json -o tas_expert_dataset.npz")
        return 1

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data = np.load(data_path)
    expert_obs = torch.tensor(data["obs"], dtype=torch.float32)
    expert_acts = torch.tensor(data["acts"], dtype=torch.long)
    n = len(expert_obs)
    print(f"Loaded {n} expert transitions from {data_path}")

    agent = Agent(obs_dim=24, act_dim=45).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    agent.load_state_dict(ckpt["model"])
    agent.train()

    optimizer = torch.optim.Adam(agent.actor.parameters(), lr=args.lr)
    dataset = TensorDataset(expert_obs, expert_acts)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    print(f"Starting BC fine-tune ({args.epochs} epochs, lr={args.lr}, bc_weight={args.bc_weight}, ent_weight={args.ent_weight})...")
    for epoch in range(args.epochs):
        total_loss = 0.0
        total_ce = 0.0
        total_ent = 0.0
        n_batches = 0
        for obs_b, act_b in loader:
            obs_b = obs_b.to(device)
            act_b = act_b.to(device)
            logits = agent.actor(obs_b)
            ce_loss = nn.functional.cross_entropy(logits, act_b)
            probs = torch.softmax(logits, dim=1)
            ent = -(probs * (probs + 1e-8).log()).sum(dim=1).mean()
            loss = args.bc_weight * ce_loss - args.ent_weight * ent
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_ce += ce_loss.item()
            total_ent += ent.item()
            n_batches += 1
        avg = total_loss / max(n_batches, 1)
        avg_ce = total_ce / max(n_batches, 1)
        avg_ent = total_ent / max(n_batches, 1)
        print(f"  Epoch {epoch+1}/{args.epochs}: loss={avg:.4f} ce={avg_ce:.4f} ent={avg_ent:.4f}")

    out_path = args.output
    if out_path is None:
        ckpt_dir = os.path.dirname(ckpt_path)
        out_path = os.path.join(ckpt_dir, "checkpoint_bc_tas.pt")
    if not os.path.isabs(out_path):
        out_path = os.path.join(base, out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({"model": agent.state_dict()}, out_path)
    print(f"Saved BC-finetuned policy to {out_path}")
    return 0


if __name__ == "__main__":
    exit(main())
