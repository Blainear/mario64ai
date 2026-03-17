"""
SM64 Training Callback
Logs game-specific metrics to TensorBoard and prints periodic summaries.
Requires VecMonitor to inject info["episode"] on episode completion.
"""

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class SM64TrainingCallback(BaseCallback):
    def __init__(self, log_dir: str = None, print_freq: int = 10, verbose: int = 1):
        super().__init__(verbose)
        self.log_dir = log_dir
        self.print_freq = print_freq

        self._ep_coins = []
        self._ep_cells = []
        self._ep_lengths = []
        self._ep_returns = []
        self._ep_stars = []
        self._stuck_terms = []
        self._death_terms = []
        self._ep_count = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" not in info:
                continue

            ep_return = info["episode"]["r"]
            ep_length = info["episode"]["l"]
            self._ep_returns.append(ep_return)
            self._ep_lengths.append(ep_length)

            stats = info.get("episode_stats", {})
            if not stats and "terminal_info" in info:
                stats = info["terminal_info"].get("episode_stats", {})
            if not stats:
                stats = info.get("terminal_episode_stats", {})

            self._ep_coins.append(stats.get("coins_collected", 0))
            self._ep_cells.append(stats.get("cells_explored", 0))
            self._ep_stars.append(stats.get("stars_collected", 0))
            self._stuck_terms.append(stats.get("stuck_terminations", 0))
            self._death_terms.append(stats.get("death_terminations", 0))
            self._ep_count += 1

            if self.logger is not None:
                self.logger.record("sm64/coins_collected", stats.get("coins_collected", 0))
                self.logger.record("sm64/cells_explored", stats.get("cells_explored", 0))
                self.logger.record("sm64/stars_collected", stats.get("stars_collected", 0))
                self.logger.record("sm64/episode_length", stats.get("episode_length", 0))
                self.logger.record("sm64/stuck_terminated", stats.get("stuck_terminations", 0))
                self.logger.record("sm64/death_terminated", stats.get("death_terminations", 0))
                self.logger.record("sm64/rwd_coins", stats.get("total_coin_reward", 0))
                self.logger.record("sm64/rwd_exploration", stats.get("total_exploration_reward", 0))
                self.logger.record("sm64/rwd_stars", stats.get("total_star_reward", 0))
                self.logger.record("sm64/pen_steps", stats.get("total_step_penalty", 0))
                self.logger.record("sm64/pen_stuck", stats.get("total_stuck_penalty", 0))
                self.logger.record("sm64/pen_wall", stats.get("total_wall_penalty", 0))
                self.logger.record("sm64/pen_health", stats.get("total_health_penalty", 0))
                self.logger.record("sm64/pen_death", stats.get("total_death_penalty", 0))

                if self._ep_count >= 10:
                    n = min(100, len(self._ep_coins))
                    self.logger.record("sm64/avg_coins_100", np.mean(self._ep_coins[-n:]))
                    self.logger.record("sm64/avg_cells_100", np.mean(self._ep_cells[-n:]))
                    self.logger.record("sm64/avg_return_100", np.mean(self._ep_returns[-n:]))

            if self.verbose and self._ep_count % self.print_freq == 0:
                self._print_summary()

        return True

    def _print_summary(self):
        n = min(self.print_freq, len(self._ep_coins))
        if n == 0:
            return
        print(f"\n{'='*65}")
        print(f"  Episode {self._ep_count:>6}  |  Step {self.num_timesteps:>10,}")
        print(f"  Last {n} episodes:")
        print(f"    Return:   {np.mean(self._ep_returns[-n:]):>8.1f}  "
              f"(best {np.max(self._ep_returns[-n:]):.1f})")
        print(f"    Coins:    {np.mean(self._ep_coins[-n:]):>8.1f}  "
              f"(max {np.max(self._ep_coins[-n:])})")
        print(f"    Cells:    {np.mean(self._ep_cells[-n:]):>8.1f}  "
              f"(max {np.max(self._ep_cells[-n:])})")
        print(f"    Stars:    {sum(self._ep_stars[-n:])}")
        print(f"    Length:   {np.mean(self._ep_lengths[-n:]):>8.0f}")
        print(f"    Stuck:    {sum(self._stuck_terms[-n:])}/{n}  "
              f"Deaths: {sum(self._death_terms[-n:])}/{n}")
        print(f"{'='*65}")

    def _on_training_end(self):
        if not self._ep_coins:
            return
        n = min(100, len(self._ep_coins))
        print(f"\n{'='*65}")
        print(f"  TRAINING COMPLETE — {self._ep_count} episodes")
        print(f"  Best coin run:   {max(self._ep_coins)}")
        print(f"  Best cells:      {max(self._ep_cells)}")
        print(f"  Total stars:     {sum(self._ep_stars)}")
        print(f"  Final avg (last {n}):")
        print(f"    Return: {np.mean(self._ep_returns[-n:]):.1f}")
        print(f"    Coins:  {np.mean(self._ep_coins[-n:]):.1f}")
        print(f"    Cells:  {np.mean(self._ep_cells[-n:]):.1f}")
        print(f"{'='*65}\n")
