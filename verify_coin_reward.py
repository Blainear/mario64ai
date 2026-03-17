"""
1-minute verification run: random actions with new reward (coins 50, exploration 2.0, health bonus).
Expect coins to climb past 5-10 per episode within a few thousand steps.
"""
import os
import sys
import time
import random

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper

def main():
    env = SM64RewardWrapper(SM64HeadlessEnv(max_steps=5000))
    obs, info = env.reset()
    total_steps = 0
    episode = 0
    episode_rewards = []
    episode_coins = []
    start = time.time()
    target_sec = 60

    print("Running ~1 min with random actions, new reward (coins=50, exploration=2.0, health bonus)")
    print("-" * 60)

    while time.time() - start < target_sec:
        action = random.randint(0, env.action_space.n - 1)
        obs, reward, terminated, truncated, info = env.step(action)
        total_steps += 1
        episode_rewards.append(reward)

        if terminated or truncated:
            stats = info.get("terminal_episode_stats", info.get("episode_stats", {}))
            coins = stats.get("coins_collected", 0)
            episode_coins.append(coins)
            ep_rew = sum(episode_rewards)
            print(f"Ep {episode}: steps={total_steps} coins={coins} reward={ep_rew:.1f} "
                  f"(coin_r={stats.get('total_coin_reward',0):.0f} expl={stats.get('total_exploration_reward',0):.1f})")
            episode += 1
            episode_rewards = []
            obs, info = env.reset()

    env.close()
    elapsed = time.time() - start
    print("-" * 60)
    print(f"Done: {elapsed:.1f}s, {total_steps} steps, {episode} episodes")
    if episode_coins:
        print(f"Coins per episode: {episode_coins}")
        print(f"Max coins in one ep: {max(episode_coins)}")
        if max(episode_coins) >= 5:
            print("PASS: Coins climbed past 5 per episode")
        else:
            print("INFO: Coins < 5 per ep - may need more steps or tune reward")

if __name__ == "__main__":
    main()
