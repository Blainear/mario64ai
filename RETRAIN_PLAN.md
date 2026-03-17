# SM64 Coin-Hunting Retrain Plan

## 1. Train from scratch (recommended)
- **Do NOT use `--resume`** — obs dim changed (20→24) with normalized coin signals.
- Fresh policy learns faster with 50× coins + nearest-coin obs; old checkpoint was exploration-only.
- 10M steps ≈ 1.7 h on 4090 → 15–20M ≈ 2.5–3.5 h total.

## 2. Reward (`sm64_reward_wrapper.py`)
- **Coins**: 50 per coin
- **Exploration**: 2.0 per new grid cell
- **Curiosity**: 0.5 for rare cells
- **Health bonus**: 5.0 × (health_gain / 272) — only on health gains (no camping)
- **Stars/Death/Stuck**: unchanged

## 3. Observation (24 floats, normalized)
- Core: pos, vel, face_angle, health, coins, stars, action, level, dead
- **Nearest coin**: dist/1500 (~0–1), sin(angle), cos(angle)
- **Coins progress**: coins/20 (~0–1)

## 4. Setup
- **8 envs** (VecSingleProcess)
- **Eval every 1M steps** with live 3D recorder — watch Mario turn toward coins

## 5. Commands

```bash
# Quick verification (1 min) before full run
cd /mnt/f/mario64ai && python3 verify_coin_reward.py

# Full train from scratch
cd /mnt/f/mario64ai && python3 train_headless_vec.py \
  --total-steps 20000000 \
  --save-interval 1000000
```

## 6. After ~5M steps
Share training log + avg coins/episode for real-time tuning (coin multiplier, curiosity weight).
