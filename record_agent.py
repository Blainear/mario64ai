"""
Record trained SM64 agent to MP4 video with actual rendered frames.

Sets SM64_RL_RENDER=1 so the game renders OpenGL frames that get captured
via glReadPixels and sent as RGB in the state packet.

Usage:
    pkill -f sm64.us; pkill -f Xvfb; sleep 1
    python3 record_agent.py
"""

import os

os.environ["SM64_RL_RENDER"] = "1"

import torch
import numpy as np

torch.serialization.add_safe_globals([
    np.core.multiarray.scalar,
    np.dtype,
    np.ndarray,
    np.dtypes.Float64DType,
])

import time
import sys

import cv2
from sample_factory.algo.utils.rl_utils import prepare_and_normalize_obs
from sample_factory.cfg.arguments import load_from_checkpoint
from sample_factory.algo.learning.learner import Learner
from sample_factory.model.actor_critic import create_actor_critic
from sample_factory.model.model_utils import get_rnn_size

from train_sm64_sf import register_sm64_components, parse_args
from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper

NUM_EPISODES = 3
MAX_TOTAL_STEPS = 4500
OUTPUT_PATH = "agent_recording.mp4"
SCALE = 4
FPS = 30


def main():
    register_sm64_components()

    cfg = parse_args(
        argv=["--env=sm64_bob", "--experiment=sm64_4090_serial", "--device=cpu"],
        evaluation=True,
    )
    cfg = load_from_checkpoint(cfg)

    env = SM64RLEnv(port=7654, max_steps=1500, display=":100")
    env = SM64RewardWrapper(env, max_steps=1500)

    actor_critic = create_actor_critic(cfg, env.observation_space, env.action_space)
    actor_critic.eval()
    device = torch.device("cpu")
    actor_critic.model_to_device(device)

    policy_id = cfg.policy_index
    checkpoints = Learner.get_checkpoints(
        Learner.checkpoint_dir(cfg, policy_id), "checkpoint_*"
    )
    checkpoint_dict = Learner.load_checkpoint(checkpoints, device)
    actor_critic.load_state_dict(checkpoint_dict["model"])
    print(f"Checkpoint loaded, env_steps={checkpoint_dict.get('env_steps', '?')}", flush=True)

    rnn_size = get_rnn_size(cfg)
    rnn_states = torch.zeros([1, rnn_size], dtype=torch.float32, device=device)

    all_frames = []
    total_steps = 0

    raw_env = env.unwrapped

    for ep in range(NUM_EPISODES):
        obs_np, info = env.reset()
        episode_reward = 0.0
        episode_steps = 0
        rnn_states.zero_()
        done = False
        t_ep_start = time.perf_counter()

        while not done and total_steps < MAX_TOTAL_STEPS:
            rgb = getattr(raw_env, "last_rgb", None)
            if rgb is not None:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                all_frames.append(bgr)

            obs_t = {
                k: torch.from_numpy(v).unsqueeze(0)
                for k, v in obs_np.items()
            }
            normalized_obs = prepare_and_normalize_obs(actor_critic, obs_t)

            with torch.no_grad():
                policy_outputs = actor_critic(normalized_obs, rnn_states)

            action = policy_outputs["actions"].squeeze().item()
            rnn_states = policy_outputs["new_rnn_states"]

            obs_np, reward, terminated, truncated, info = env.step(int(action))
            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            done = terminated or truncated

            if episode_steps % 200 == 0:
                elapsed = time.perf_counter() - t_ep_start
                print(
                    f"  ep{ep+1} step {episode_steps}: "
                    f"reward={episode_reward:.1f}  {episode_steps / elapsed:.0f} steps/s",
                    flush=True,
                )

        elapsed = time.perf_counter() - t_ep_start
        print(
            f"Episode {ep + 1}/{NUM_EPISODES}: "
            f"reward={episode_reward:.1f}  steps={episode_steps}  "
            f"time={elapsed:.1f}s  ({episode_steps / max(elapsed, 0.01):.0f} steps/s)",
            flush=True,
        )

    env.close()

    print(f"\nWriting {len(all_frames)} frames to {OUTPUT_PATH}...", flush=True)
    frame_size = (84 * SCALE, 84 * SCALE)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, FPS, frame_size, isColor=True)
    for frame in all_frames:
        frame_up = cv2.resize(frame, frame_size, interpolation=cv2.INTER_NEAREST)
        writer.write(frame_up)
    writer.release()

    duration = len(all_frames) / FPS
    print(f"Saved {len(all_frames)} frames ({duration:.1f}s @ {FPS}fps) to {OUTPUT_PATH}", flush=True)
    print(f"Total steps across {NUM_EPISODES} episodes: {total_steps}", flush=True)


if __name__ == "__main__":
    main()
