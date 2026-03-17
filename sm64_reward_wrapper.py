"""
SM64 Reward Wrapper
Wraps SM64RLEnv with:
  - Grid-based exploration bonus (kills wall-sticking behavior)
  - Stuck detection + early termination
  - Wall-proximity penalty (only when stuck against wall)
  - Health/death/star rewards
  - Coin collection as primary dense reward
  - Step penalty to encourage speed

Expects info dict from SM64RLEnv with keys:
  pos, vel, speed, coins, stars, health, dead, wall_dist
"""

import os
import gymnasium as gym
import numpy as np


class SM64RewardWrapper(gym.Wrapper):
    def __init__(
        self,
        env,
        # --- Exploration ---
        grid_cell_size: float = 300.0,
        exploration_bonus: float = 2.0,
        revisit_cooldown: int = 100,
        # --- Coins ---
        coin_reward: float = 75.0,
        # --- Stars ---
        star_reward: float = 500.0,
        # --- Health/Death ---
        health_loss_scale: float = 0.5,
        death_penalty: float = 5.0,
        # --- Step penalty ---
        step_penalty: float = 0.0,
        # --- Stuck detection ---
        stuck_window: int = 60,
        stuck_threshold: float = 100.0,
        stuck_penalty: float = -0.5,
        stuck_terminate: bool = False,
        stuck_patience: int = 3,
        # --- Wall proximity ---
        wall_penalty: float = 0.0,
        wall_dist_threshold: float = 50.0,
        wall_speed_threshold: float = 5.0,
        # --- Distance / curiosity ---
        distance_reward_scale: float = 0.0,
        curiosity_bonus: float = 0.5,
        curiosity_threshold: int = 5,
        visit_decay: float = 0.99,
        # --- TAS prior ---
        kl_bonus_coeff: float = 0.005,
        # --- Episode limits ---
        max_steps: int = 1500,
    ):
        super().__init__(env)

        self.kl_bonus_coeff = kl_bonus_coeff
        prior_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tas_data', 'tas_logit_prior.npy')
        if os.path.isfile(prior_path):
            logits = np.load(prior_path)
            exp_logits = np.exp(logits - logits.max())
            self.tas_prior = exp_logits / exp_logits.sum()
        else:
            n_actions = env.action_space.n
            self.tas_prior = np.ones(n_actions) / n_actions

        self.grid_cell_size = grid_cell_size
        self.exploration_bonus = exploration_bonus
        self.revisit_cooldown = revisit_cooldown

        self.coin_reward = coin_reward
        self.star_reward = star_reward
        self.health_loss_scale = health_loss_scale
        self.death_penalty = death_penalty
        self.step_penalty = step_penalty

        self.stuck_window = stuck_window
        self.stuck_threshold = stuck_threshold
        self.stuck_penalty = stuck_penalty
        self.stuck_terminate = stuck_terminate
        self.stuck_patience = stuck_patience

        self.wall_penalty = wall_penalty
        self.wall_dist_threshold = wall_dist_threshold
        self.wall_speed_threshold = wall_speed_threshold

        self.distance_reward_scale = distance_reward_scale
        self.curiosity_bonus = curiosity_bonus
        self.curiosity_threshold = curiosity_threshold
        self.visit_decay = visit_decay

        self.max_steps = max_steps

        self.global_visit_counts = {}

        self._step_count = 0
        self._prev_coins = 0
        self._prev_stars = 0
        self._prev_health = 0
        self._prev_coin_dist = 9999
        self._position_history = []
        self._visited_cells = {}
        self._stuck_count = 0
        self._stats = {}

    def _make_fresh_stats(self):
        return {
            "coins_collected": 0,
            "cells_explored": 0,
            "stars_collected": 0,
            "total_coin_reward": 0.0,
            "total_exploration_reward": 0.0,
            "total_curiosity_reward": 0.0,
            "total_distance_reward": 0.0,
            "total_health_bonus": 0.0,
            "total_star_reward": 0.0,
            "total_health_penalty": 0.0,
            "total_death_penalty": 0.0,
            "total_step_penalty": 0.0,
            "total_stuck_penalty": 0.0,
            "total_wall_penalty": 0.0,
            "total_kl_bonus": 0.0,
            "stuck_terminations": 0,
            "death_terminations": 0,
            "episode_length": 0,
        }

    def _pos_to_cell(self, x, z):
        return (int(x // self.grid_cell_size), int(z // self.grid_cell_size))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        self._step_count = 0
        self._prev_coins = info.get("coins", 0)
        self._prev_stars = info.get("stars", 0)
        self._prev_health = info.get("health", 0x880)
        self._prev_coin_dist = info.get("nearest_coin_dist", 9999)
        pos = info.get("pos", [0.0, 0.0, 0.0])
        self._prev_pos = (float(pos[0]), float(pos[1]), float(pos[2]))
        self._position_history = []
        self._visited_cells = set()
        self._stuck_count = 0
        self._stats = self._make_fresh_stats()

        # Decay global visit counts each episode
        for key in list(self.global_visit_counts.keys()):
            self.global_visit_counts[key] *= self.visit_decay
            if self.global_visit_counts[key] < 0.01:
                del self.global_visit_counts[key]

        return obs, info

    def step(self, action):
        obs, _base_reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1

        pos = info.get("pos", [0.0, 0.0, 0.0])
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        coins = info.get("coins", 0)
        stars = info.get("stars", 0)
        health = info.get("health", 0x880)
        dead = info.get("dead", False)
        speed = info.get("speed", 0.0)
        wall_dist = info.get("wall_dist", 9999.0)

        # --- Coin-Curriculum phase: coins dominant, exploration/curiosity nerfed ---
        coin_delta = coins - self._prev_coins
        self._prev_coins = coins

        curr_dist = info.get("nearest_coin_dist", 9999)
        improvement = max(0.0, self._prev_coin_dist - curr_dist) if (self._prev_coin_dist < 9999 and curr_dist < 9999) else 0.0
        self._prev_coin_dist = curr_dist

        coins_norm = min(1.0, coins / 20.0)

        # Exploration: halved (1.0 per new cell instead of 2.0)
        new_grid_cells = 0
        cell = self._pos_to_cell(x, z)
        if cell not in self._visited_cells:
            self._visited_cells.add(cell)
            new_grid_cells = 1
            self._stats["cells_explored"] += 1

        # Curiosity: almost off (0.5 * cb * 0.2 = 10% of original)
        global_count = self.global_visit_counts.get(cell, 0)
        self.global_visit_counts[cell] = global_count + 1
        cb_raw = self.curiosity_bonus * (1.0 - global_count / self.curiosity_threshold) if global_count < self.curiosity_threshold else 0.0
        curiosity_scaled = 0.5 * cb_raw * 0.2

        # Health gain
        health_gain = max(0.0, health - self._prev_health)
        health_bonus = 5.0 * (health_gain / 272.0)

        reward = (
            2.0 * new_grid_cells * 0.5,      # exploration halved
            curiosity_scaled,                 # curiosity almost off
            health_bonus,
            coin_delta * 120.0,               # coin multiplier CRANKED
            0.04 * improvement,               # stronger approach bonus
            25.0 * coins_norm,                # keep-coins per-step bonus
        )
        reward = sum(reward)

        # Stats
        self._stats["total_health_bonus"] = self._stats.get("total_health_bonus", 0) + health_bonus
        self._stats["total_coin_reward"] += coin_delta * 120.0
        self._stats["total_exploration_reward"] += 2.0 * new_grid_cells * 0.5
        self._stats["total_curiosity_reward"] += curiosity_scaled
        self._stats["coins_collected"] += max(0, coin_delta)

        # Health loss penalty
        if health < self._prev_health:
            lost = (self._prev_health - health) / 256.0
            penalty = -lost * self.health_loss_scale
            reward += penalty
            self._stats["total_health_penalty"] += penalty
        self._prev_health = health

        # Stars (keep for consistency)
        new_stars = stars - self._prev_stars
        if new_stars > 0:
            r = new_stars * self.star_reward
            reward += r
            self._stats["stars_collected"] += new_stars
            self._stats["total_star_reward"] += r
        self._prev_stars = stars

        # Death
        if dead:
            reward -= self.death_penalty
            self._stats["total_death_penalty"] -= self.death_penalty
            self._stats["death_terminations"] = 1
            if not terminated:
                terminated = True

        # Step penalty
        reward += self.step_penalty
        self._stats["total_step_penalty"] += self.step_penalty

        # Wall
        if wall_dist < self.wall_dist_threshold and speed < self.wall_speed_threshold:
            reward += self.wall_penalty
            self._stats["total_wall_penalty"] += self.wall_penalty

        # TAS prior KL bonus
        kl_bonus = self.kl_bonus_coeff * np.log(self.tas_prior[action] + 1e-8)
        reward += kl_bonus
        self._stats["total_kl_bonus"] += kl_bonus

        self._prev_pos = (x, y, z)

        # Stuck detection
        self._position_history.append((x, z))
        if len(self._position_history) >= self.stuck_window:
            old_x, old_z = self._position_history[-self.stuck_window]
            dist_moved = np.sqrt((x - old_x) ** 2 + (z - old_z) ** 2)
            if dist_moved < self.stuck_threshold:
                reward += self.stuck_penalty
                self._stats["total_stuck_penalty"] += self.stuck_penalty
                self._stuck_count += 1
                if self.stuck_terminate and self._stuck_count >= self.stuck_patience:
                    truncated = True
                    self._stats["stuck_terminations"] = 1

        max_hist = self.stuck_window * 3
        if len(self._position_history) > max_hist:
            self._position_history = self._position_history[-self.stuck_window:]

        if self._step_count >= self.max_steps:
            truncated = True

        # Big terminal bonus to push toward 10+ coins (when episode ends)
        if terminated or truncated:
            reward += 150.0 * (coins / 10.0)
            info["terminal_episode_stats"] = self._stats.copy()

        self._stats["episode_length"] = self._step_count
        info["episode_stats"] = self._stats.copy()

        return obs, reward, terminated, truncated, info
