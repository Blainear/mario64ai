#!/bin/bash
# One-command recording: run policy + ffmpeg capture.
# Prereq: Start the game first:
#   cd sm64-port/build/us_pc && SM64_RL_PORT=5555 ./sm64.us
# Then run this script.

# Use absolute path so video always saves to mario64ai (even when run from build dir)
MARIO64AI=/mnt/f/mario64ai
DURATION=120
PORT=5555
DISPLAY="${DISPLAY:-:0}"

cd "$MARIO64AI"
python3 live_policy_client.py \
  --checkpoint train_dir/headless_vec_ppo/checkpoint.pt \
  --socket-port $PORT \
  --action-repeat 4 \
  --duration $DURATION &
POLICY_PID=$!
sleep 2
ffmpeg -y -f x11grab -framerate 30 -i "$DISPLAY" \
  -c:v libx264 -preset veryfast -crf 18 \
  -vf "scale=1280:720" \
  -t $DURATION \
  "$MARIO64AI/mario_20M_policy.mp4"
kill $POLICY_PID 2>/dev/null || true
echo "Saved: $MARIO64AI/mario_20M_policy.mp4"
