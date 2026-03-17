#!/usr/bin/env python3
"""Turn TAS inputs into an expert dataset (obs, actions) for BC fine-tuning.
Usage:
  # Option A: Replay TAS from JSON (stick_x, stick_y, buttons per frame)
  python3 prepare_tas_dataset.py --replay agent_inputs.json -o tas_expert_dataset.npz

  # Option B: Load pre-computed obs+actions
  python3 prepare_tas_dataset.py --obs tas_obs.npy --actions tas_actions.npy -o tas_expert_dataset.npz
"""
import argparse
import json
import os
import numpy as np
from sm64_headless_env import SM64HeadlessEnv, STICK_DIRS, BUTTON_COMBOS

# Map (stick_x, stick_y, buttons) -> action index 0-44
STICK_DIRS_TUP = [(0,0),(0,127),(0,-127),(127,0),(-127,0),(90,90),(-90,90),(90,-90),(-90,-90)]
BUTTON_COMBOS_LIST = [0, 0x8000, 0x4000, 0x2000, 0x8000|0x0020]

def inputs_to_action(sx: int, sy: int, buttons: int) -> int:
    """Convert raw inputs to action index 0-44."""
    try:
        stick_idx = STICK_DIRS_TUP.index((sx, sy))
    except ValueError:
        stick_idx = 0  # fallback neutral
    try:
        btn_idx = BUTTON_COMBOS_LIST.index(buttons)
    except ValueError:
        btn_idx = 0  # fallback none
    return stick_idx + btn_idx * 9


def replay_tas_to_dataset(json_path: str, max_steps: int = 3000):
    """Replay TAS inputs through env and collect (obs, action) pairs."""
    env = SM64HeadlessEnv(max_steps=max_steps)
    with open(json_path) as f:
        inputs = json.load(f)

    obs_list = []
    act_list = []
    obs, info = env.reset()
    for i, inp in enumerate(inputs):
        if i >= max_steps:
            break
        sx = inp.get("stick_x", 0)
        sy = inp.get("stick_y", 0)
        btn = inp.get("buttons", 0)
        action = inputs_to_action(sx, sy, btn)
        obs_list.append(obs["state"].copy())
        act_list.append(action)
        obs, _, term, trunc, info = env.step(action)
        if term or trunc:
            break
    env.close()
    return np.array(obs_list, dtype=np.float32), np.array(act_list, dtype=np.int64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--replay", help="TAS JSON file (stick_x, stick_y, buttons per frame)")
    p.add_argument("--obs", help="Pre-computed obs .npy (N, 24)")
    p.add_argument("--actions", help="Pre-computed actions .npy (N,) int 0-44")
    p.add_argument("-o", "--output", default="tas_expert_dataset.npz")
    p.add_argument("--max-steps", type=int, default=3000)
    args = p.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    out_path = args.output if os.path.isabs(args.output) else os.path.join(base, args.output)

    if args.replay:
        print(f"Replaying TAS from {args.replay}...")
        expert_obs, expert_acts = replay_tas_to_dataset(args.replay, args.max_steps)
    elif args.obs and args.actions:
        expert_obs = np.load(args.obs)
        expert_acts = np.load(args.actions)
        if len(expert_obs) != len(expert_acts):
            raise ValueError(f"Length mismatch: obs {len(expert_obs)} vs actions {len(expert_acts)}")
    else:
        print("Use --replay <json> or --obs <npy> --actions <npy>")
        return 1

    np.savez(out_path, obs=expert_obs, acts=expert_acts)
    print(f"Saved {len(expert_obs)} expert transitions to {out_path}")
    return 0


if __name__ == "__main__":
    exit(main())
