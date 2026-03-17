"""Multiple SM64 envs in one process via separate .so copies."""
import os
import shutil
import numpy as np
from sm64_headless_env import SM64HeadlessEnv
from sm64_reward_wrapper import SM64RewardWrapper


class VecSingleProcess:
    """Multiple SM64 envs in one process via separate .so copies."""

    def __init__(self, n_envs, base_lib=None):
        base = os.path.dirname(os.path.abspath(__file__))
        base_lib = base_lib or os.path.join(base, "libsm64_headless.so")
        self.n_envs = n_envs
        self.envs = []
        for i in range(n_envs):
            lib_copy = os.path.join(base, f"libsm64_headless_{i}.so")
            shutil.copy(base_lib, lib_copy)
            env = SM64RewardWrapper(SM64HeadlessEnv(lib_path=lib_copy))
            self.envs.append(env)
            print(f"  Env {i} loaded from {lib_copy}")

    def reset_all(self):
        results = []
        for env in self.envs:
            obs, info = env.reset()
            results.append(obs)
        return results

    def step_all(self, actions):
        results = []
        for env, action in zip(self.envs, actions):
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                terminal_stats = info.get("terminal_episode_stats", {})
                obs, reset_info = env.reset()
                info["terminal_episode_stats"] = terminal_stats
            results.append((obs, reward, terminated, truncated, info))
        return results

    def close(self):
        for env in self.envs:
            env.close()
