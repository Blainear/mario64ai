# Mario64 AI

Reinforcement learning agent for Super Mario 64, trained in headless mode and run against the rendered game via socket.

## Setup

1. **SM64 base ROM**: Place `baserom.us.z64` in this directory (required for building).
2. **Build SM64 port** (WSL or Linux):
   ```bash
   cd sm64-port
   make -j8 RENDERING=1
   ```
3. **Python deps**: `pip install torch numpy gymnasium`

## Training

```bash
python train_headless_vec.py  # PPO training in BoB
```

## Live policy (rendered game)

```bash
# Terminal 1
cd sm64-port/build/us_pc && SM64_RL_PORT=5555 ./sm64.us

# Terminal 2
python live_policy_client.py --checkpoint train_dir/headless_vec_ppo/checkpoint.pt --duration 120
```

## Structure

- `sm64-port/` – Modified SM64 PC port with RL server, delayed auto-warp to BoB
- `sm64_headless_env.py` – Headless env for training
- `live_policy_client.py` – Connects to rendered game, runs trained policy
- `bc_finetune.py` – BC fine-tuning with TAS data
