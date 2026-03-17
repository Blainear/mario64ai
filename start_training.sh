#!/bin/bash
killall -q -9 python3 2>/dev/null
killall -q -9 sm64.us 2>/dev/null
killall -q Xvfb 2>/dev/null
sleep 3
rm -f /tmp/.X*-lock 2>/dev/null

for d in 100; do
  Xvfb :$d -screen 0 320x240x24 -ac +extension GLX &>/dev/null &
done
sleep 2

echo "Resuming PPO training from checkpoint (ent-coef=0.05, kl_bonus=0.005)..."

CUDA_VISIBLE_DEVICES=0 \
python3 train_ppo.py \
    --resume \
    --n-envs=1 \
    --total-steps=10000000 \
    --rollout-len=256 \
    --n-epochs=4 \
    --n-minibatches=4 \
    --lr=2.5e-4 \
    --ent-coef=0.05 \
    --save-interval=50000 \
    --log-interval=5 \
    --device=cuda
