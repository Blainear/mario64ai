#!/usr/bin/env python3
"""Live policy client: connects to rendered SM64 via socket, runs 20M headless policy.
Usage:
  SM64_RL_PORT=1337 ./sm64.us   # in one terminal
  python3 live_policy_client.py --checkpoint train_dir/headless_vec_ppo/checkpoint.pt --duration 120
"""
import argparse
import math
import os
import socket
import struct
import time
import torch
import torch.nn as nn
import numpy as np
from torch.distributions import Categorical

STICK_DIRS = [(0,0),(0,127),(0,-127),(127,0),(-127,0),(90,90),(-90,90),(90,-90),(-90,-90)]
BUTTON_COMBOS = [0x0000, 0x8000, 0x4000, 0x2000, 0x8020]

class Agent(nn.Module):
    def __init__(self, obs_dim=24, act_dim=45):
        super().__init__()
        self.critic = nn.Sequential(nn.Linear(obs_dim,256), nn.Tanh(), nn.Linear(256,256), nn.Tanh(), nn.Linear(256,1))
        self.actor  = nn.Sequential(nn.Linear(obs_dim,256), nn.Tanh(), nn.Linear(256,256), nn.Tanh(), nn.Linear(256,act_dim))
    def get_action(self, obs):
        with torch.no_grad():
            return Categorical(logits=self.actor(obs)).sample().item()

def socket_state_to_obs_24(st):
    """Map 80-byte socket state to 24-dim headless obs. MUST match sm64_headless_env._state_to_obs exactly.
    Socket has no nearest_coin_dist/angle — use headless 'no coin' encoding: dist=1.0, angle=128 -> sin≈0, cos≈-1.
    Socket sends face_angle as raw 0-65535; headless uses degrees 0-360."""
    pos_x, pos_y, pos_z = st[0], st[1], st[2]
    vel_x, vel_y, vel_z = st[3], st[4], st[5]
    face_yaw_raw = st[6]  # RL server sends raw faceAngle[1] (0-65535)
    face_yaw = float(face_yaw_raw * 360.0 / 65536.0)  # match headless sm64h_get_state
    action_val = st[7]
    health, coins, stars = st[8], st[9], st[10]
    level = st[12]
    dead_byte = st[22]
    # No nearest_coin from socket: use same encoding as headless when nearest_coin_dist >= 9999
    dist_norm = 1.0
    angle_rad = (128 / 255.0) * 2.0 * math.pi  # headless uses 128 for "unknown"
    coin_sin = math.sin(angle_rad)
    coin_cos = math.cos(angle_rad)
    coins_norm = min(1.0, coins / 20.0)
    return np.array([
        pos_x, pos_y, pos_z,
        vel_x, vel_y, vel_z,
        face_yaw, float(health), float(coins), float(stars),
        float(action_val), float(level), float(dead_byte),
        dist_norm, coin_sin, coin_cos, coins_norm,
        pos_x, pos_z, vel_x, vel_z,
        face_yaw, float(health), float(coins),
    ], dtype=np.float32)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="train_dir/headless_vec_ppo/checkpoint.pt")
    p.add_argument("--socket-port", type=int, default=5555)
    p.add_argument("--action-repeat", type=int, default=4)
    p.add_argument("--duration", type=int, default=120, help="Seconds to run")
    args = p.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = args.checkpoint
    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(base, ckpt_path)
    if ckpt_path.endswith(".zip"):
        ckpt_path = ckpt_path.replace(".zip", ".pt")
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        return 1

    agent = Agent(obs_dim=24, act_dim=45)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    agent.load_state_dict(ckpt["model"])
    agent.eval()
    print("Policy loaded (24-dim headless)")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    print(f"Waiting for SM64 on port {args.socket_port}...")
    for _ in range(60):
        try:
            sock.connect(("127.0.0.1", args.socket_port))
            break
        except ConnectionRefusedError:
            time.sleep(1)
    else:
        print("ERROR: could not connect. Run: SM64_RL_PORT=%d ./sm64.us" % args.socket_port)
        return 1
    print("Connected to SM64")

    STATE_SIZE = 80
    PIXEL_SIZE = 84 * 84 * 3
    TOTAL = STATE_SIZE + PIXEL_SIZE

    def recv_exact(s, n):
        buf = b""
        while len(buf) < n:
            chunk = s.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Server closed")
            buf += chunk
        return buf

    # Send reset to warp to BoB
    data = recv_exact(sock, TOTAL)
    sock.sendall(struct.pack("B", 0x04))
    print("Reset sent, waiting for BoB...")

    for _ in range(600):
        data = recv_exact(sock, TOTAL)
        sock.sendall(struct.pack("<BbbH", 0x01, 0, 0, 0))
    print("Proceeding...")

    act = None
    start = time.time()
    frame = 0
    while (time.time() - start) < args.duration:
        data = recv_exact(sock, TOTAL)
        st = struct.unpack("<3f3ffiihhhhhh5fIIBB2x", data[:80])
        obs = socket_state_to_obs_24(st)
        if frame % args.action_repeat == 0:
            # Deterministic playback: argmax instead of sampling (fixes random buttons)
            with torch.no_grad():
                obs_t = torch.from_numpy(obs).float().unsqueeze(0)
                logits = agent.actor(obs_t)
                act = torch.argmax(logits, dim=-1).item()
        stick_x, stick_y = STICK_DIRS[act % 9]
        buttons = BUTTON_COMBOS[act // 9]
        sock.sendall(struct.pack("<BbbH", 0x01, stick_x, stick_y, buttons))
        frame += 1
        if frame % 30 == 0:
            print(f"Step {frame} | Action: {act} | Coins: {st[9]} | pos=({st[0]:.0f},{st[1]:.0f},{st[2]:.0f})")

    for _ in range(60):
        try:
            data = recv_exact(sock, TOTAL)
            sock.sendall(struct.pack("<BbbH", 0x01, 0, 0, 0))
        except Exception:
            break
    sock.close()
    print("Done!")
    return 0

if __name__ == "__main__":
    exit(main())
