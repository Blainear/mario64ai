"""
Records SM64 gameplay when the agent sets a new personal best.
Saves the raw observations as a video file.
"""

import os
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class SM64RecordBestCallback(BaseCallback):
    def __init__(self, save_dir: str = "./recordings", verbose: int = 1):
        super().__init__(verbose)
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.best_coins = 0
        self.best_cells = 0
        self.best_return = -float("inf")

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" not in info:
                continue

            stats = info.get("episode_stats", {})
            if not stats and "terminal_info" in info:
                stats = info["terminal_info"].get("episode_stats", {})
            if not stats:
                stats = info.get("terminal_episode_stats", {})

            coins = stats.get("coins_collected", 0)
            cells = stats.get("cells_explored", 0)
            ep_return = info["episode"]["r"]

            new_record = False
            record_type = []

            if coins > self.best_coins:
                self.best_coins = coins
                new_record = True
                record_type.append(f"coins={coins}")

            if cells > self.best_cells:
                self.best_cells = cells
                new_record = True
                record_type.append(f"cells={cells}")

            if new_record and self.verbose:
                step = self.num_timesteps
                print(f"\n*** NEW RECORD at step {step:,}: "
                      f"{', '.join(record_type)} | "
                      f"return={ep_return:.1f} ***\n")

                # Save a checkpoint of the model at this point
                path = os.path.join(
                    self.save_dir,
                    f"best_step{step}_coins{coins}_cells{cells}"
                )
                self.model.save(path)
                if self.verbose:
                    print(f"  Saved model: {path}")

        return True
