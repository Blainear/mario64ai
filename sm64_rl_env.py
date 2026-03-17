import gymnasium as gym
import numpy as np
import struct
import socket
import subprocess
import time
import os
import signal
import math

# Button constants
A_BUTTON = 0x8000
B_BUTTON = 0x4000
Z_TRIG  = 0x2000
START_BUTTON = 0x1000
L_TRIG  = 0x0010
R_TRIG  = 0x0020

# Must match RLStatePacket (80 bytes)
STATE_FMT = '<3f3ffiihhhhhh fffff II BB 2x'
STATE_SIZE = struct.calcsize(STATE_FMT)  # should be 80

FRAME_W = 84
FRAME_H = 84
FRAME_SIZE = FRAME_W * FRAME_H * 3  # 21168
PACKET_SIZE = STATE_SIZE + FRAME_SIZE  # 80 + 21168 = 21248
N_FRAME_STACK = 4

CMD_ACTION = 0x01
CMD_RESET  = 0x04

STICK_DIRS = [
    (0, 0),    # neutral
    (0, 127),  # forward
    (0, -127), # back
    (127, 0),  # right
    (-127, 0), # left
    (90, 90),  # fwd-right
    (-90, 90), # fwd-left
    (90, -90), # back-right
    (-90, -90),# back-left
]

BUTTON_COMBOS = [
    0,                # none
    A_BUTTON,         # A
    B_BUTTON,         # B
    Z_TRIG,           # Z
    A_BUTTON | Z_TRIG, # A+Z
]

# Mountain waypoints (BoB)
WAYPOINTS = [
    np.array([-5500, 128, 5600]),
    np.array([-3500, 768, 200]),
    np.array([-1535, 768, 2048]),
    np.array([1280, 768, 3840]),
    np.array([3072, 2560, 1200]),
    np.array([3072, 4097, -2700]),
    np.array([4846, 4294, -5631]),
]
MOUNTAIN_PEAK = np.array([4846.0, 4294.0, -5631.0])

_RECV_BUF = bytearray(PACKET_SIZE)
_RECV_VIEW = memoryview(_RECV_BUF)
_GREY_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


class SM64RLEnv(gym.Env):
    """Gymnasium env that communicates with the SM64 PC port via TCP."""

    metadata = {"render_modes": []}

    def __init__(self, port=7654, sm64_path=None, max_steps=3000,
                 display=":99", render_game=False, record_path=None):
        super().__init__()

        self.port = port
        self.sm64_path = sm64_path or os.path.expanduser(
            "~/mario64ai/build/us_pc/sm64.us"
        )
        self.max_steps = max_steps
        self.display = display
        self.render_game = render_game
        self.record_path = record_path

        self.n_stick = len(STICK_DIRS)
        self.n_buttons = len(BUTTON_COMBOS)
        self.action_space = gym.spaces.Discrete(self.n_stick * self.n_buttons)

        # Observation: state vector (14) + image stack (4 x 84 x 84)
        self.observation_space = gym.spaces.Dict({
            "state": gym.spaces.Box(low=-1.0, high=1.0, shape=(14,), dtype=np.float32),
            "image": gym.spaces.Box(low=0, high=255, shape=(N_FRAME_STACK, 84, 84), dtype=np.uint8),
        })

        self.sock = None
        self.process = None
        self._stderr_f = None
        self.step_count = 0
        self.current_waypoint = 0
        self.prev_pos = None
        self.max_height = 0
        self.pos_history = []
        self.frame_stack = np.zeros((N_FRAME_STACK, 84, 84), dtype=np.uint8)
        self._paused = False
        self._lifetime_steps = 0
        self._restart_interval = 2000
        self._episodes_since_boot = 0
        self._episode_count = 0

    def _ensure_xvfb(self):
        """Start Xvfb for this env's display if not running."""
        display_num = self.display.replace(":", "")
        lock_file = f"/tmp/.X{display_num}-lock"
        if os.path.exists(lock_file):
            try:
                with open(lock_file, "r") as f:
                    pid = int(f.read().strip())
                os.kill(pid, 0)
                return
            except (ValueError, ProcessLookupError, PermissionError, OSError):
                try:
                    os.remove(lock_file)
                except OSError:
                    pass
        try:
            subprocess.Popen(
                ["Xvfb", self.display, "-screen", "0", "320x240x24", "-ac", "+extension", "GLX"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(0.5)
            print(f"[SM64] Started Xvfb on {self.display}", flush=True)
        except FileNotFoundError:
            pass

    def _pause_game(self):
        pass

    def _resume_game(self):
        pass

    def _start_game(self):
        """Launch SM64 in its own process group for clean teardown."""
        self._ensure_xvfb()
        if self._stderr_f:
            try:
                self._stderr_f.close()
            except Exception:
                pass
        env = os.environ.copy()
        env["SM64_RL_PORT"] = str(self.port)
        env["DISPLAY"] = self.display
        if self.record_path:
            env["SM64_RECORD_VIDEO"] = self.record_path

        crash_log = os.path.expanduser(f"~/mario64ai/crash_{self.port}.log")
        self._stderr_f = open(crash_log, "w")
        self.process = subprocess.Popen(
            [self.sm64_path],
            cwd=os.path.dirname(self.sm64_path),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_f,
            start_new_session=True,  # own process group for killpg
        )

    def _connect(self):
        """Connect to the SM64 RL server."""
        restarts = 0
        for attempt in range(120):
            if self.process and self.process.poll() is not None:
                rc = self.process.returncode
                print(f"[SM64] Process on port {self.port} died (code={rc}), restart #{restarts+1}", flush=True)
                crash_log = os.path.expanduser(f"~/mario64ai/crash_{self.port}.log")
                try:
                    with open(crash_log, "r") as f:
                        log_tail = f.read()[-500:]
                        if log_tail.strip():
                            print(f"[SM64] stderr: {log_tail}", flush=True)
                except Exception:
                    pass
                time.sleep(0.5)
                self._start_game()
                time.sleep(1.0)
                restarts += 1
                if restarts > 5:
                    raise RuntimeError(f"SM64 on port {self.port} crashed {restarts} times on startup")
            try:
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.sock.connect(("127.0.0.1", self.port))
                self.sock.settimeout(10.0)
                return
            except (ConnectionRefusedError, OSError):
                time.sleep(1.0)
                if self.sock:
                    self.sock.close()
                self.sock = None
        raise RuntimeError(f"Could not connect to SM64 RL server on port {self.port} after {attempt+1} attempts")

    def _recv_state(self):
        """Receive state + frame packet. Retries up to 3 times on timeout with 5s, 10s, 20s."""
        retry_timeouts = [5.0, 10.0, 20.0]
        for attempt, timeout in enumerate(retry_timeouts):
            try:
                self.sock.settimeout(timeout)
                received = 0
                while received < PACKET_SIZE:
                    n = self.sock.recv_into(_RECV_VIEW[received:])
                    if n == 0:
                        raise ConnectionError("SM64 disconnected")
                    received += n
                self.sock.settimeout(10.0)
                break
            except socket.timeout:
                if attempt == len(retry_timeouts) - 1:
                    raise
                continue

        fields = struct.unpack(STATE_FMT, _RECV_BUF[:STATE_SIZE])

        rgb = np.frombuffer(_RECV_BUF, dtype=np.uint8, offset=STATE_SIZE,
                            count=FRAME_H * FRAME_W * 3).reshape(FRAME_H, FRAME_W, 3).copy()
        frame = np.dot(rgb.astype(np.float32), _GREY_WEIGHTS).astype(np.uint8)
        self.last_rgb = rgb

        return {
            "pos": np.array(fields[0:3], dtype=np.float32),
            "vel": np.array(fields[3:6], dtype=np.float32),
            "yaw": fields[6],
            "action": fields[7],
            "health": fields[8],
            "coins": fields[9],
            "stars": fields[10],
            "lives": fields[11],
            "level": fields[12],
            "area": fields[13],
            "flags": fields[14],
            "wall_dist": fields[15],
            "floor_height": fields[16],
            "ceil_height": fields[17],
            "forward_vel": fields[18],
            "peak_height": fields[19],
            "collided_types": fields[20],
            "frame_num": fields[21],
            "dead": bool(fields[22]),
            "star_grabbed": bool(fields[23]),
            "pos_y": float(fields[1]),
            "frame": frame,
        }

    def _send_action(self, stick_x, stick_y, buttons):
        """Send CMD_ACTION + 4 bytes."""
        data = struct.pack('<B b b H', CMD_ACTION, stick_x, stick_y, buttons)
        self.sock.sendall(data)

    def _send_reset(self):
        """Send CMD_RESET."""
        self.sock.sendall(struct.pack('<B', CMD_RESET))

    def _boot_to_bob(self):
        """Boot SM64 and navigate to BoB."""
        env_idx = self.port - 7654
        time.sleep(env_idx * 1.0)

        os.system(f"fuser -k {self.port}/tcp 2>/dev/null")
        time.sleep(0.5)
        self._start_game()
        if self.process is not None:
            print(f"[SM64] port {self.port}: subprocess launched (pid={self.process.pid})", flush=True)
        self._connect()
        print(f"[SM64] port {self.port}: connection succeeded", flush=True)

        self.sock.settimeout(60.0)
        deadline = time.time() + 120
        frame = 0

        while time.time() < deadline:
            state = self._recv_state()
            level = state.get("level", 0) if state else 0
            health = state.get("health", 0) if state else 0

            # Already in BoB
            if level == 9 and health > 0:
                self._send_reset()
                for _ in range(5):
                    state = self._recv_state()
                    self._send_action(0, 0, 0)
                self.sock.settimeout(10.0)
                self._episodes_since_boot = 0
                print(f"[SM64] port {self.port}: boot to BoB complete", flush=True)
                return state

            # In castle or any gameplay level — send CMD_RESET to teleport to BoB
            if level > 3 and health > 0:
                print(f"[SM64] port {self.port}: at level {level}, sending CMD_RESET to reach BoB", flush=True)
                self._send_reset()
                for i in range(30):
                    state = self._recv_state()
                    self._send_action(0, 0, 0)
                    if state and state.get("level") == 9:
                        for _ in range(5):
                            state = self._recv_state()
                            self._send_action(0, 0, 0)
                        self.sock.settimeout(10.0)
                        self._episodes_since_boot = 0
                        print(f"[SM64] port {self.port}: boot to BoB complete", flush=True)
                        return state
                continue

            # Still in menus — press START/A
            if frame % 15 < 3:
                self._send_action(0, 0, START_BUTTON | A_BUTTON)
            else:
                self._send_action(0, 0, 0)

            frame += 1
            if frame % 50 == 0:
                elapsed = time.time() - (deadline - 120)
                print(f"[SM64] port {self.port}: boot frame {frame}, {elapsed:.1f}s, level={level}", flush=True)

        self.sock.settimeout(10.0)
        raise TimeoutError(f"port {self.port}: boot timed out after 120s at frame {frame}")

    def _soft_reset_to_bob(self):
        """Teleport to BoB spawn; fall back to full boot on failure."""
        t0 = time.perf_counter()
        try:
            self._send_reset()
            state = self._recv_state()
            self._send_action(0, 0, 0)
            state = self._recv_state()
            self._send_action(0, 0, 0)
            if state["level"] == 9 and state["health"] > 0:
                self._episodes_since_boot += 1
                print(f"[RESET] teleport: {(time.perf_counter()-t0)*1000:.1f}ms", flush=True)
                return state
            raise ConnectionError("teleport did not land in BoB")
        except (ConnectionError, ConnectionResetError, BrokenPipeError, OSError, RuntimeError, TimeoutError) as e:
            print(f"[RESET] teleport failed ({e}), full restart", flush=True)
            self._teardown()
            state = self._boot_to_bob()
            print(f"[RESET] reboot fallback: {(time.perf_counter()-t0)*1000:.1f}ms", flush=True)
            return state

    def _teardown(self):
        """Kill SM64 process and clean up completely. Uses process group kill."""
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None
        if self._stderr_f:
            try:
                self._stderr_f.close()
            except Exception:
                pass
            self._stderr_f = None
        self._resume_game()
        self._paused = False

        if self.process:
            pid = self.process.pid
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            try:
                self.process.kill()
            except Exception:
                pass
            try:
                self.process.wait(timeout=3)
            except Exception:
                pass
            self.process = None

        try:
            subprocess.run(
                ["fuser", "-k", f"{self.port}/tcp"],
                capture_output=True, timeout=5, check=False,
            )
        except Exception:
            pass
        time.sleep(0.5)

    def _make_obs(self, state):
        pos = state["pos"]
        vel = state["vel"]

        to_peak = MOUNTAIN_PEAK - pos
        dist = max(np.linalg.norm(to_peak), 1.0)

        state_vec = np.array([
            pos[0] / 8192.0, pos[1] / 8192.0, pos[2] / 8192.0,
            vel[0] / 100.0, vel[1] / 100.0, vel[2] / 100.0,
            state["yaw"] / 65536.0,
            min(state["health"], 0x0880) / 0x0880,
            state["coins"] / 100.0,
            to_peak[0] / dist, to_peak[1] / dist, to_peak[2] / dist,
            min(dist / 15000.0, 1.0),
            max(min(pos[1] / 5000.0, 1.0), -1.0),
        ], dtype=np.float32)
        np.clip(state_vec, -1.0, 1.0, out=state_vec)

        self.frame_stack[:-1] = self.frame_stack[1:]
        self.frame_stack[-1] = state["frame"]

        return {"state": state_vec, "image": self.frame_stack.copy()}

    def _compute_reward(self, state):
        reward = 0.0

        # 1. Coin collection (+10 per coin)
        new_coins = state["coins"] - self.prev_coins
        if new_coins > 0:
            reward += new_coins * 10.0
        self.prev_coins = state["coins"]

        # 2. Time pressure (-0.1 per step)
        reward -= 0.1

        # 3. Exploration bonus — reward distance from spawn
        import math
        dx = state["pos"][0] - self.spawn_pos[0]
        dz = state["pos"][2] - self.spawn_pos[2]
        dist = math.sqrt(dx * dx + dz * dz)
        reward += dist / 50000.0  # tiny: ~0.06 at dist=3000

        # 4. Health loss (-2 per wedge)
        wedges_lost = (self.prev_health - state["health"]) / 256.0
        if wedges_lost > 0:
            reward -= wedges_lost * 2.0
        self.prev_health = state["health"]

        # 5. Death (-20)
        if state["dead"]:
            reward -= 20.0

        # 6. Star bonus
        if state["stars"] > self.prev_stars:
            reward += 500.0
        self.prev_stars = state["stars"]

        # 7. Wall contact penalty
        if state["wall_dist"] < 30:
            reward -= 0.05

        return reward

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.current_waypoint = 0
        self.prev_pos = None
        self.max_height = 0
        self.prev_coins = 0
        self.prev_stars = 0
        self.prev_health = 0
        self.star_grabbed = False
        self.pos_history = []

        self.frame_stack = np.zeros((N_FRAME_STACK, 84, 84), dtype=np.uint8)

        # Periodic full restart
        self._episode_count += 1
        if self._episode_count % 100 == 0 and self.process is not None:
            self._teardown()

        # Step-based restart
        if self._lifetime_steps >= self._restart_interval and self.sock is not None:
            self._teardown()

        for attempt in range(10):
            try:
                self._resume_game()
                if self.sock is None:
                    state = self._boot_to_bob()
                    self._lifetime_steps = 0
                else:
                    state = self._soft_reset_to_bob()

                t2 = time.perf_counter()
                for _ in range(5):
                    state = self._recv_state()
                    self._send_action(0, 0, 0)
                t3 = time.perf_counter()
                print(f"[RESET] settle: {(t3-t2)*1000:.1f}ms", flush=True)
                self._pause_game()

                self.spawn_pos = state["pos"].copy()
                self.prev_pos = state["pos"].copy()
                self.max_height = state["pos"][1]
                obs = self._make_obs(state)
                return obs, {}

            except (ConnectionError, ConnectionResetError, BrokenPipeError, OSError, RuntimeError, TimeoutError) as e:
                print(f"[SM64] reset attempt {attempt+1}/10 failed (port {self.port}: {e}), tearing down", flush=True)
                self._teardown()
                time.sleep(1.0)

        print(f"[SM64] WARNING: port {self.port} failed to reset after 10 attempts, returning zero obs", flush=True)
        zero_obs = {"state": np.zeros(14, dtype=np.float32), "image": self.frame_stack.copy()}
        return zero_obs, {"boot_failed": True}

    def step(self, action):
        # If boot failed, return terminated to trigger reset retry
        if self.sock is None:
            obs = {"state": np.zeros(14, dtype=np.float32), "image": self.frame_stack.copy()}
            info = {"pos": [0, 0, 0], "height": 0, "coins": 0, "stars": 0,
                    "waypoint": 0, "vel": [0, 0, 0], "speed": 0, "wall_dist": 0,
                    "health": 0, "dead": True, "face_angle": 0, "forward_vel": 0, "action": 0, "boot_failed": True}
            return obs, 0.0, True, False, info

        stick_idx = action % self.n_stick
        btn_idx = action // self.n_stick
        stick_x, stick_y = STICK_DIRS[stick_idx]
        buttons = BUTTON_COMBOS[btn_idx]

        try:
            self._resume_game()
            self._send_action(stick_x, stick_y, buttons)
            state = self._recv_state()
            self._pause_game()
        except (ConnectionError, ConnectionResetError, BrokenPipeError, OSError, socket.timeout) as e:
            print(f"[SM64] Instance on port {self.port} crashed at step {self.step_count} ({e}), tearing down", flush=True)
            self._teardown()
            obs = {"state": np.zeros(14, dtype=np.float32), "image": self.frame_stack.copy()}
            info = {"pos": [0, 0, 0], "height": 0, "coins": 0, "stars": 0,
                    "waypoint": 0, "vel": [0, 0, 0], "speed": 0, "wall_dist": 0,
                    "health": 0, "dead": True, "face_angle": 0, "forward_vel": 0, "action": 0, "crashed": True}
            return obs, 0.0, True, False, info

        if self.prev_health == 0:
            self.prev_health = state["health"]

        obs = self._make_obs(state)
        reward = self._compute_reward(state)

        self.step_count += 1
        self._lifetime_steps += 1
        terminated = bool(state["dead"])
        truncated = self.step_count >= self.max_steps

        vel = state["vel"]
        speed = float(np.sqrt(vel[0] ** 2 + vel[2] ** 2))
        wall_dist = float(state.get("wall_dist", 9999.0))
        face_angle_norm = float(state.get("yaw", 0)) / 65536.0
        info = {
            "pos": state["pos"].tolist(),
            "height": float(state["pos"][1]),
            "coins": int(state["coins"]),
            "stars": int(state["stars"]),
            "waypoint": self.current_waypoint,
            "vel": vel.tolist(),
            "speed": speed,
            "wall_dist": wall_dist,
            "health": int(state["health"]),
            "dead": bool(state.get("dead", False)),
            "face_angle": face_angle_norm,
            "forward_vel": float(state.get("forward_vel", 0.0)),
            "action": int(state.get("action", 0)),
        }

        return obs, reward, terminated, truncated, info

    def close(self):
        try:
            if self.sock:
                self.sock.close()
        except Exception:
            pass
        self.sock = None
        if self._stderr_f:
            try:
                self._stderr_f.close()
            except Exception:
                pass
            self._stderr_f = None
        self._resume_game()
        if self.process:
            try:
                self.process.kill()
                self.process.wait(timeout=3)
            except Exception:
                pass
            self.process = None
