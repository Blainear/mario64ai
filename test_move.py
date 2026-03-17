"""Test Mario movement over 30 steps with forward stick."""
import ctypes
import os

base = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(base, "libsm64_headless.so"))

class SM64State(ctypes.Structure):
    _fields_ = [
        ("pos", ctypes.c_float * 3),
        ("vel", ctypes.c_float * 3),
        ("face_angle", ctypes.c_float),
        ("health", ctypes.c_int32),
        ("coins", ctypes.c_int16),
        ("stars", ctypes.c_int16),
        ("action", ctypes.c_uint32),
        ("level", ctypes.c_int16),
        ("dead", ctypes.c_uint8),
    ]

lib.sm64h_step.argtypes = [ctypes.c_int8, ctypes.c_int8, ctypes.c_uint16]
lib.sm64h_step.restype = SM64State

lib.sm64h_init()
lib.sm64h_reset()
# Stick forward (0, 127), A button
for i in range(30):
    state = lib.sm64h_step(0, 127, 1)
    if i % 10 == 0 or i < 3:
        print(f"Step {i}: pos=({state.pos[0]:.1f},{state.pos[1]:.1f},{state.pos[2]:.1f})")
lib.sm64h_close()
