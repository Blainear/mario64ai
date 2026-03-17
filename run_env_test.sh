#!/bin/bash
set -e
cd /mnt/f/mario64ai

# Fix X11 socket dir for WSL (Xvfb needs it)
sudo mkdir -p /tmp/.X11-unix && sudo chmod 1777 /tmp/.X11-unix

# Kill any existing Xvfb/SM64 on this display/port
pkill -f "Xvfb :100" 2>/dev/null || true
pkill -f "sm64.us --port 7654" 2>/dev/null || true
sleep 1

# Start Xvfb
Xvfb :100 -screen 0 320x240x24 -ac +extension GLX &
sleep 2

# Start one SM64 instance
DISPLAY=:100 ./build/us_pc/sm64.us --port 7654 &

# Wait for game to start
sleep 4

# Test the env connects
python3 -c "
from sm64_rl_env import SM64RLEnv
from sm64_reward_wrapper import SM64RewardWrapper
import time

env = SM64RLEnv(port=7654, max_steps=1500, display=':100')
env = SM64RewardWrapper(env)
obs, info = env.reset()
print(f'Reset OK. Obs keys: {obs.keys()}, image shape: {obs[\"image\"].shape}, state shape: {obs[\"state\"].shape}')

start = time.time()
for i in range(100):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    if term or trunc:
        obs, info = env.reset()
elapsed = time.time() - start
print(f'100 steps: {100/elapsed:.1f} FPS ({elapsed/100*1000:.1f} ms/step)')
env.close()
"
