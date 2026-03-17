"""
Sample Factory training script for SM64 Bob-omb Battlefield.
Replaces train_sm64.py (SB3) with async PPO for ~5-10x throughput.

Usage:
    python train_sm64_sf.py --env=sm64_bob --experiment=sm64_sf_run1

Resume:
    python train_sm64_sf.py --env=sm64_bob --experiment=sm64_sf_run1
    (auto-resumes from last checkpoint)

Overwrite:
    python train_sm64_sf.py --env=sm64_bob --experiment=sm64_sf_run1 --restart_behavior=overwrite
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import subprocess
import sys
import time
from typing import Optional

import torch
import numpy as np

# Prevent PyTorch's OpenMP thread pool from spin-waiting and
# starving SM64 subprocesses of CPU time
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

torch.serialization.add_safe_globals([
    np.core.multiarray.scalar,
    np.dtype,
    np.ndarray,
    np.dtypes.Float64DType,
])

try:
    multiprocessing.set_start_method("forkserver")
except RuntimeError:
    pass

# ROCm torch_shm_manager needs librocm-openblas.so.0 on the library path
_rocm_lib = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "venv", "lib", "python3.12", "site-packages",
    "_rocm_sdk_core", "lib", "host-math", "lib",
)
if os.path.isdir(_rocm_lib):
    os.environ["LD_LIBRARY_PATH"] = _rocm_lib + ":" + os.environ.get("LD_LIBRARY_PATH", "")

from sample_factory.algo.utils.context import global_model_factory
from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env
from sample_factory.train import run_rl
from sample_factory.utils.typing import Config

from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper
from sm64_sf_encoder import make_sm64_encoder


INSTANCES = [
    {"port": 7654, "display": ":100"},
    {"port": 7655, "display": ":101"},
    {"port": 7656, "display": ":102"},
    {"port": 7657, "display": ":103"},
    {"port": 7658, "display": ":104"},
    {"port": 7659, "display": ":105"},
    {"port": 7660, "display": ":106"},
    {"port": 7661, "display": ":107"},
    {"port": 7662, "display": ":108"},
    {"port": 7663, "display": ":109"},
    {"port": 7664, "display": ":110"},
    {"port": 7665, "display": ":111"},
]


def ensure_xvfb(display: str):
    """Start Xvfb for this display if not already running."""
    display_num = display.replace(":", "")
    lock_file = f"/tmp/.X{display_num}-lock"
    if os.path.exists(lock_file):
        return
    try:
        subprocess.Popen(
            ["Xvfb", display, "-screen", "0", "320x240x24", "-ac", "+extension", "GLX"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.3)
    except FileNotFoundError:
        print(f"WARNING: Xvfb not found, display {display} may not work")


def make_sm64_env(
    full_env_name: str,
    cfg: Optional[Config] = None,
    env_config=None,
    render_mode: Optional[str] = None,
):
    """
    Factory function for Sample Factory.
    env_config.env_id gives us a unique index 0..N-1 for each environment instance.
    """
    env_id = 0
    if env_config is not None:
        env_id = env_config.get("env_id", 0)

    instance = INSTANCES[env_id % len(INSTANCES)]
    port = instance["port"]
    display = instance["display"]

    ensure_xvfb(display)

    env = SM64RLEnv(
        port=port,
        max_steps=1500,
        display=display,
    )
    env = SM64RewardWrapper(env)
    return env


def add_sm64_args(env_name, p: argparse.ArgumentParser, evaluation=False):
    """Custom CLI arguments for SM64 training."""
    p.add_argument("--sm64_max_steps", default=1500, type=int, help="Max steps per episode")


def sm64_override_defaults(env_name, parser):
    """
    Override Sample Factory defaults to match our PPO hyperparameters.
    These can still be changed from command line.
    """
    parser.set_defaults(
        algo="APPO",
        with_vtrace=False,

        num_workers=12,
        num_envs_per_worker=1,
        worker_num_splits=1,
        batched_sampling=False,

        rollout=256,
        batch_size=1024,
        num_batches_per_epoch=1,
        num_epochs=4,

        gamma=0.99,
        gae_lambda=0.95,

        ppo_clip_ratio=0.2,
        ppo_clip_value=1.0,

        learning_rate=2.5e-4,
        lr_schedule="constant",
        adam_eps=1e-5,

        exploration_loss_coeff=0.01,
        exploration_loss="entropy",
        value_loss_coeff=0.5,
        max_grad_norm=0.5,

        obs_scale=1.0,
        normalize_input=True,
        normalize_input_keys=["state"],

        normalize_returns=False,
        reward_clip=100.0,

        encoder_conv_architecture="convnet_atari",

        decorrelate_experience_max_seconds=30,
        decorrelate_envs_on_one_worker=True,

        train_for_env_steps=10_000_000,

        save_every_sec=120,
        keep_checkpoints=5,
        save_milestones_sec=600,
        save_best_every_sec=60,
        save_best_metric="reward",
        save_best_after=100_000,

        experiment_summaries_interval=30,
        stats_avg=100,

        device="gpu",
        seed=42,
        use_rnn=False,
        actor_critic_share_weights=True,

        train_dir="./train_dir",
    )


def register_sm64_components():
    """Register environment and custom encoder with Sample Factory."""
    register_env("sm64_bob", make_sm64_env)
    global_model_factory().register_encoder_factory(make_sm64_encoder)


def parse_args(argv=None, evaluation=False):
    parser, partial_cfg = parse_sf_args(argv=argv, evaluation=evaluation)
    add_sm64_args(partial_cfg.env, parser, evaluation=evaluation)
    sm64_override_defaults(partial_cfg.env, parser)
    cfg = parse_full_cfg(parser, argv)
    return cfg


def main():
    """Script entry point."""
    register_sm64_components()
    cfg = parse_args()

    print("=" * 60)
    print("SM64 Sample Factory Training")
    print("=" * 60)
    print(f"  Algorithm:     {cfg.algo}")
    print(f"  Workers:       {cfg.num_workers}")
    print(f"  Envs/worker:   {cfg.num_envs_per_worker}")
    print(f"  Rollout:       {cfg.rollout}")
    print(f"  Batch size:    {cfg.batch_size}")
    print(f"  Epochs:        {cfg.num_epochs}")
    print(f"  LR:            {cfg.learning_rate}")
    print(f"  Entropy coeff: {cfg.exploration_loss_coeff}")
    print(f"  V-trace:       {cfg.with_vtrace}")
    print(f"  Train steps:   {cfg.train_for_env_steps}")
    print(f"  Device:        {cfg.device}")
    print(f"  Train dir:     {cfg.train_dir}")
    print("=" * 60)

    status = run_rl(cfg)
    return status


if __name__ == "__main__":
    sys.exit(main())
