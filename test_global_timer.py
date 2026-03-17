"""Test gGlobalTimer during steps."""
import ctypes
import os

base = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(base, "libsm64_headless.so"))

# Access gGlobalTimer (exported from game_init.c)
gGlobalTimer = ctypes.c_uint32.in_dll(lib, "gGlobalTimer")

lib.sm64h_init()
print(f"After init: gGlobalTimer = {gGlobalTimer.value}")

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

for i in range(5):
    state = lib.sm64h_step(0, 127, 0)
    print(f"Step {i}: gGlobalTimer={gGlobalTimer.value} pos=({state.pos[0]:.1f},{state.pos[1]:.1f},{state.pos[2]:.1f}) action=0x{state.action:08X}")

lib.sm64h_close()
