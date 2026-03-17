"""
SM64 Training Logger
Writes episode stats + training metrics to a JSON-lines file.
Each line is one JSON object = one episode or one training update.

Usage: Add alongside your existing SM64TrainingCallback in the CallbackList.

Output: {log_dir}/sm64_training_log.jsonl
"""

import os
import json
import time
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class SM64JSONLogger(BaseCallback):
    def __init__(self, log_dir: str, verbose: int = 0):
        super().__init__(verbose)
        self.log_path = os.path.join(log_dir, "sm64_training_log.jsonl")
        self._start_time = None
        self._ep_count = 0

        self._recent_returns = []
        self._recent_coins = []
        self._recent_cells = []
        self._recent_lengths = []
        self._summary_interval = 100

    def _on_training_start(self):
        self._start_time = time.time()
        self._write({
            "type": "training_start",
            "timestamp": time.time(),
            "total_timesteps": self.locals.get("total_timesteps", 0),
            "n_envs": self.training_env.num_envs,
        })

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" not in info:
                continue

            stats = info.get("episode_stats", {})
            if not stats and "terminal_info" in info:
                stats = info["terminal_info"].get("episode_stats", {})
            if not stats:
                stats = info.get("terminal_episode_stats", {})

            self._ep_count += 1
            ep_return = info["episode"]["r"]
            ep_length = info["episode"]["l"]

            record = {
                "type": "episode",
                "timestamp": time.time(),
                "elapsed_hours": (time.time() - self._start_time) / 3600,
                "global_step": self.num_timesteps,
                "episode": self._ep_count,

                "return": float(ep_return),
                "length": int(ep_length),
                "coins": stats.get("coins_collected", 0),
                "cells": stats.get("cells_explored", 0),
                "stars": stats.get("stars_collected", 0),

                "rwd_coins": round(stats.get("total_coin_reward", 0), 2),
                "rwd_exploration": round(stats.get("total_exploration_reward", 0), 2),
                "rwd_stars": round(stats.get("total_star_reward", 0), 2),
                "pen_steps": round(stats.get("total_step_penalty", 0), 2),
                "pen_stuck": round(stats.get("total_stuck_penalty", 0), 2),
                "pen_wall": round(stats.get("total_wall_penalty", 0), 2),
                "pen_health": round(stats.get("total_health_penalty", 0), 2),
                "pen_death": round(stats.get("total_death_penalty", 0), 2),

                "stuck_terminated": stats.get("stuck_terminations", 0),
                "death_terminated": stats.get("death_terminations", 0),
            }
            self._write(record)

            self._recent_returns.append(ep_return)
            self._recent_coins.append(stats.get("coins_collected", 0))
            self._recent_cells.append(stats.get("cells_explored", 0))
            self._recent_lengths.append(ep_length)

            if self._ep_count % self._summary_interval == 0:
                self._write_summary()

        return True

    def _write_summary(self):
        n = min(self._summary_interval, len(self._recent_returns))
        if n == 0:
            return

        ret = self._recent_returns[-n:]
        coins = self._recent_coins[-n:]
        cells = self._recent_cells[-n:]
        lengths = self._recent_lengths[-n:]

        summary = {
            "type": "summary",
            "timestamp": time.time(),
            "elapsed_hours": (time.time() - self._start_time) / 3600,
            "global_step": self.num_timesteps,
            "episode": self._ep_count,
            "window": n,

            "avg_return": round(float(np.mean(ret)), 2),
            "std_return": round(float(np.std(ret)), 2),
            "min_return": round(float(np.min(ret)), 2),
            "max_return": round(float(np.max(ret)), 2),

            "avg_coins": round(float(np.mean(coins)), 2),
            "max_coins": int(np.max(coins)),

            "avg_cells": round(float(np.mean(cells)), 2),
            "max_cells": int(np.max(cells)),

            "avg_length": round(float(np.mean(lengths)), 1),

            "steps_per_sec": round(self.num_timesteps / max(time.time() - self._start_time, 1), 1),
        }
        self._write(summary)

        keep = 1000
        if len(self._recent_returns) > keep:
            self._recent_returns = self._recent_returns[-keep:]
            self._recent_coins = self._recent_coins[-keep:]
            self._recent_cells = self._recent_cells[-keep:]
            self._recent_lengths = self._recent_lengths[-keep:]

    def _on_training_end(self):
        n = len(self._recent_returns)
        if n == 0:
            return

        self._write({
            "type": "training_end",
            "timestamp": time.time(),
            "elapsed_hours": (time.time() - self._start_time) / 3600,
            "global_step": self.num_timesteps,
            "total_episodes": self._ep_count,
            "final_avg_return_100": round(float(np.mean(self._recent_returns[-100:])), 2),
            "final_avg_coins_100": round(float(np.mean(self._recent_coins[-100:])), 2),
            "final_avg_cells_100": round(float(np.mean(self._recent_cells[-100:])), 2),
            "best_coins_ever": int(np.max(self._recent_coins)) if self._recent_coins else 0,
            "best_cells_ever": int(np.max(self._recent_cells)) if self._recent_cells else 0,
        })

    def _write(self, record):
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")
