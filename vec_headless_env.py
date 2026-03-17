"""Vectorized headless SM64 environments using multiprocessing."""
import multiprocessing as mp
import numpy as np
import traceback


def _worker(pipe, env_fn):
    """Worker process that owns one SM64 headless env."""
    try:
        env = env_fn()
        pipe.send("ready")
        while True:
            cmd, data = pipe.recv()
            if cmd == "step":
                try:
                    obs, reward, terminated, truncated, info = env.step(data)
                except Exception:
                    obs = {"state": np.zeros(env.observation_space["state"].shape[0], dtype=np.float32)}
                    reward, terminated, truncated, info = 0.0, True, False, {}

                if terminated or truncated:
                    terminal_stats = info.get("terminal_episode_stats", {})
                    for attempt in range(3):
                        try:
                            new_obs, reset_info = env.reset()
                            obs = new_obs
                            break
                        except Exception:
                            try:
                                env.close()
                            except Exception:
                                pass
                            env = env_fn()
                    info["terminal_episode_stats"] = terminal_stats

                pipe.send((obs, reward, terminated, truncated, info))
            elif cmd == "reset":
                obs, info = None, {}
                for attempt in range(3):
                    try:
                        obs, info = env.reset()
                        break
                    except Exception:
                        try:
                            env.close()
                        except Exception:
                            pass
                        env = env_fn()
                if obs is None:
                    pipe.send(("error", "reset failed after 3 attempts"))
                else:
                    pipe.send((obs, info))
            elif cmd == "close":
                env.close()
                pipe.send("closed")
                break
    except Exception as e:
        pipe.send(("error", traceback.format_exc()))


class VecHeadlessEnv:
    def __init__(self, env_fn, n_envs):
        self.n_envs = n_envs
        self.env_fn = env_fn
        self.pipes = []
        self.procs = []
        tmp = env_fn()
        self._obs_dim = tmp.observation_space["state"].shape[0]
        tmp.close()

        for i in range(n_envs):
            self._start_worker(i)

    def _fallback_obs(self):
        return {"state": np.zeros(self._obs_dim, dtype=np.float32)}

    def _start_worker(self, idx):
        parent_pipe, child_pipe = mp.Pipe()
        p = mp.Process(target=_worker, args=(child_pipe, self.env_fn), daemon=True)
        p.start()
        child_pipe.close()
        msg = parent_pipe.recv()
        assert msg == "ready", f"Worker {idx} failed: {msg}"
        print(f"  Worker {idx} ready (pid={p.pid})")

        if idx < len(self.pipes):
            self.pipes[idx] = parent_pipe
            self.procs[idx] = p
        else:
            self.pipes.append(parent_pipe)
            self.procs.append(p)

    def _respawn_worker(self, idx):
        print(f"  Respawning worker {idx}...")
        try:
            self.procs[idx].terminate()
            self.procs[idx].join(timeout=3)
        except Exception:
            pass
        self._start_worker(idx)

    def reset_all(self):
        for pipe in self.pipes:
            pipe.send(("reset", None))
        results = []
        for i, pipe in enumerate(self.pipes):
            try:
                r = pipe.recv()
                if isinstance(r, tuple) and len(r) == 2 and r[0] == "error":
                    print(f"  Worker {i} reset error: {r[1][:200]}")
                    self._respawn_worker(i)
                    self.pipes[i].send(("reset", None))
                    r = self.pipes[i].recv()
                    if isinstance(r, tuple) and len(r) == 2 and r[0] == "error":
                        results.append(self._fallback_obs())
                    else:
                        results.append(r[0])
                else:
                    results.append(r[0])
            except (EOFError, ConnectionResetError, BrokenPipeError):
                self._respawn_worker(i)
                self.pipes[i].send(("reset", None))
                r = self.pipes[i].recv()
                if isinstance(r, tuple) and len(r) == 2 and r[0] == "error":
                    results.append(self._fallback_obs())
                else:
                    results.append(r[0])
        return results

    def step_all(self, actions):
        for pipe, action in zip(self.pipes, actions):
            try:
                pipe.send(("step", action))
            except (BrokenPipeError, ConnectionResetError):
                pass

        results = []
        for i, pipe in enumerate(self.pipes):
            try:
                result = pipe.recv()
                if isinstance(result, tuple) and len(result) == 2 and result[0] == "error":
                    print(f"  Worker {i} error: {result[1][:200]}")
                    self._respawn_worker(i)
                    self.pipes[i].send(("reset", None))
                    r = self.pipes[i].recv()
                    if isinstance(r, tuple) and len(r) == 2 and r[0] == "error":
                        obs = self._fallback_obs()
                    else:
                        obs = r[0]
                    results.append((obs, 0.0, True, False, {}))
                else:
                    results.append(result)
            except (EOFError, ConnectionResetError, BrokenPipeError):
                print(f"  Worker {i} died, respawning...")
                self._respawn_worker(i)
                self.pipes[i].send(("reset", None))
                r = self.pipes[i].recv()
                if isinstance(r, tuple) and len(r) == 2 and r[0] == "error":
                    obs = self._fallback_obs()
                else:
                    obs = r[0]
                results.append((obs, 0.0, True, False, {}))

        return results

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(("close", None))
                pipe.recv()
            except Exception:
                pass
        for p in self.procs:
            p.terminate()
            p.join(timeout=3)
