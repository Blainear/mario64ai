"""
Headless SM64 Gymnasium environment using libsm64_headless.so.
No rendering, no sockets, no subprocesses - loads the shared library via ctypes.
"""

import os
import sys
import time
import math
import ctypes
from ctypes import c_int8, c_int16, c_int32, c_uint8, c_uint16, c_uint32, c_float, Structure, POINTER
import numpy as np
import gymnasium as gym

# Button constants (match SM64RLEnv)
A_BUTTON = 0x8000
B_BUTTON = 0x4000
Z_TRIG = 0x2000
START_BUTTON = 0x1000
L_TRIG = 0x0010
R_TRIG = 0x0020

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


class SM64State(Structure):
    """C struct layout for SM64State returned by sm64h_get_state."""
    _fields_ = [
        ("pos", c_float * 3),
        ("vel", c_float * 3),
        ("face_angle", c_float),
        ("health", c_int32),
        ("coins", c_int16),
        ("stars", c_int16),
        ("action", c_uint32),
        ("level", c_int16),
        ("dead", c_uint8),
        ("nearest_coin_dist", c_int32),
        ("nearest_coin_angle", c_int32),
    ]


def _find_lib():
    """Find libsm64_headless.so (or .dll on Windows)."""
    base = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base, "libsm64_headless.so"),
        os.path.join(base, "sm64-port", "build", "us_pc", "libsm64_headless.so"),
        os.path.join(base, "build", "us_pc", "libsm64_headless.so"),
        os.path.join(base, "sm64-port", "build", "us_pc", "libsm64_headless.dll"),
        os.path.join(base, "build", "us_pc", "libsm64_headless.dll"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


class SM64HeadlessEnv(gym.Env):
    """Gymnasium env that loads libsm64_headless.so and runs SM64 headlessly."""

    metadata = {"render_modes": []}

    def __init__(self, lib_path=None, max_steps=3000):
        super().__init__()
        self.lib_path = lib_path or _find_lib()
        if not self.lib_path or not os.path.isfile(self.lib_path):
            raise FileNotFoundError(
                f"libsm64_headless.so not found. Build with: cd sm64-port && make headless\n"
                f"Searched: {_find_lib()}"
            )
        self.max_steps = max_steps
        self._lib = None
        # Run from sm64-port dir so configfile and assets are found
        self._orig_cwd = os.getcwd()
        base = os.path.dirname(os.path.abspath(__file__))
        # If lib is in base (e.g. libsm64_headless.so), sm64-port is base/sm64-port
        if os.path.dirname(self.lib_path) == base:
            sm64_root = os.path.join(base, "sm64-port")
        else:
            sm64_root = os.path.dirname(os.path.dirname(os.path.dirname(self.lib_path)))
        if os.path.isdir(sm64_root) and (os.path.isfile(os.path.join(sm64_root, "baserom.us.z64")) or os.path.isdir(os.path.join(sm64_root, "build"))):
            os.chdir(sm64_root)
        self._load_lib()

        rc = self._lib.sm64h_init()
        if rc != 0:
            raise RuntimeError("sm64h_init failed (boot to BoB timeout)")

        self.n_stick = len(STICK_DIRS)
        self.n_buttons = len(BUTTON_COMBOS)
        self.action_space = gym.spaces.Discrete(self.n_stick * self.n_buttons)

        # Observation: 24 floats (pos, vel, core state, normalized nearest_coin dist/sin/cos, coins/20)
        state_size = 24
        self.observation_space = gym.spaces.Dict({
            "state": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(state_size,), dtype=np.float32),
        })

        self.step_count = 0
        self._state_buf = SM64State()

    def _load_lib(self):
        self._lib = ctypes.CDLL(self.lib_path)
        self._lib.sm64h_init.restype = c_int32
        self._lib.sm64h_init.argtypes = []

        self._lib.sm64h_reset.restype = c_int32
        self._lib.sm64h_reset.argtypes = []

        self._lib.sm64h_step.argtypes = [c_int8, c_int8, c_uint16]
        self._lib.sm64h_step.restype = SM64State

        self._lib.sm64h_get_state.argtypes = [POINTER(SM64State)]
        self._lib.sm64h_get_state.restype = None

        self._lib.sm64h_close.restype = None
        self._lib.sm64h_close.argtypes = []

    def _state_to_obs(self):
        """Convert SM64State to observation dict. Normalized coin obs for PPO stability."""
        s = self._state_buf
        pos = np.array([s.pos[0], s.pos[1], s.pos[2]], dtype=np.float32)
        vel = np.array([s.vel[0], s.vel[1], s.vel[2]], dtype=np.float32)
        # Normalized nearest coin: dist ~0-1 (BoB diameter ~1500), angle as sin/cos
        dist_norm = min(1.0, s.nearest_coin_dist / 1500.0) if s.nearest_coin_dist < 9999 else 1.0
        angle_rad = (s.nearest_coin_angle / 255.0) * 2.0 * math.pi
        coin_sin = math.sin(angle_rad)
        coin_cos = math.cos(angle_rad)
        coins_norm = min(1.0, s.coins / 20.0)
        state_vec = np.array([
            pos[0], pos[1], pos[2],
            vel[0], vel[1], vel[2],
            s.face_angle,
            float(s.health),
            float(s.coins),
            float(s.stars),
            float(s.action),
            float(s.level),
            float(s.dead),
            dist_norm,
            coin_sin,
            coin_cos,
            coins_norm,
            # Extra for compatibility
            pos[0], pos[2],
            vel[0], vel[2],
            s.face_angle,
            float(s.health),
            float(s.coins),
        ], dtype=np.float32)
        return {"state": state_vec}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        for attempt in range(10):
            rc = self._lib.sm64h_reset()
            if rc == 0:
                break
            time.sleep(0.1)
        else:
            # Don't reinit — just return current state as-is
            print("WARNING: sm64h_reset failed after 10 attempts, returning current state")
        self._lib.sm64h_get_state(ctypes.byref(self._state_buf))
        obs = self._state_to_obs()
        s = self._state_buf
        info = {
            "pos": [s.pos[0], s.pos[1], s.pos[2]],
            "coins": int(s.coins),
            "stars": int(s.stars),
            "health": int(s.health),
            "dead": bool(s.dead),
            "vel": [s.vel[0], s.vel[1], s.vel[2]],
            "speed": float(np.sqrt(s.vel[0] ** 2 + s.vel[2] ** 2)),
            "wall_dist": 9999.0,
            "nearest_coin_dist": int(s.nearest_coin_dist),
        }
        return obs, info

    def step(self, action):
        stick_idx = action % self.n_stick
        btn_idx = action // self.n_stick
        stick_x, stick_y = STICK_DIRS[stick_idx]
        buttons = BUTTON_COMBOS[btn_idx]

        self._state_buf = self._lib.sm64h_step(c_int8(stick_x), c_int8(stick_y), c_uint16(buttons))

        obs = self._state_to_obs()
        s = self._state_buf
        self.step_count += 1

        terminated = bool(s.dead)
        truncated = self.step_count >= self.max_steps
        reward = 0.0

        vel = [s.vel[0], s.vel[1], s.vel[2]]
        speed = float(np.sqrt(s.vel[0] ** 2 + s.vel[2] ** 2))
        info = {
            "pos": [s.pos[0], s.pos[1], s.pos[2]],
            "height": float(s.pos[1]),
            "coins": int(s.coins),
            "stars": int(s.stars),
            "vel": vel,
            "speed": speed,
            "wall_dist": 9999.0,
            "health": int(s.health),
            "dead": bool(s.dead),
            "face_angle": s.face_angle / 360.0,
            "action": int(s.action),
            "level": int(s.level),
            "nearest_coin_dist": int(s.nearest_coin_dist),
        }
        return obs, reward, terminated, truncated, info

    def close(self):
        if self._lib:
            self._lib.sm64h_close()
            self._lib = None
        if hasattr(self, "_orig_cwd"):
            try:
                os.chdir(self._orig_cwd)
            except OSError:
                pass
