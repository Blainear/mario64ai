#!/bin/bash
cd ~/mario64ai

pkill -f sm64.us 2>/dev/null; pkill -f Xvfb 2>/dev/null
sleep 1

for i in $(seq 0 11); do
  PORT=$((7654+i)); DISP=$((100+i))
  Xvfb :$DISP -screen 0 320x240x24 -ac +extension GLX &>/dev/null &
  sleep 0.3
done
sleep 1
for i in $(seq 0 11); do
  PORT=$((7654+i)); DISP=$((100+i))
  DISPLAY=:$DISP SM64_RL_PORT=$PORT ./build/us_pc/sm64.us >/tmp/sm64_$i.log 2>&1 &
  sleep 0.3
done
echo "Waiting for SM64 instances to start..."
sleep 5
echo "SM64 processes: $(pgrep -c sm64.us)"
echo "Xvfb processes: $(pgrep -c Xvfb)"

CUDA_VISIBLE_DEVICES=0 python3 train_sm64_sf.py --env=sm64_bob --experiment=sm64_4090_serial \
    --serial_mode=True --device=gpu --async_rl=False \
    --num_workers=1 --num_envs_per_worker=12 --worker_num_splits=1 \
    --batch_size=1024 --num_batches_per_epoch=3 --num_epochs=4 \
    --rollout=256 \
    --decorrelate_experience_max_seconds=0 \
    --decorrelate_envs_on_one_worker=False \
    --train_for_env_steps=10000000

RESULT=$?
echo "Training exit code: $RESULT"
echo "SM64 processes remaining: $(pgrep -c sm64.us 2>/dev/null || echo 0)"
echo "--- SM64 logs ---"
for i in $(seq 0 11); do
  LINES=$(wc -l < /tmp/sm64_$i.log 2>/dev/null || echo 0)
  echo "sm64_$i.log: $LINES lines"
  if [ "$LINES" -gt "0" ]; then
    tail -3 /tmp/sm64_$i.log
  fi
done
