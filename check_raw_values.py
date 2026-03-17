"""Check raw values returned by C library."""
import ctypes
import os

lib_path = os.path.expanduser("~/mario64ai/libsm64_headless.so")
if not os.path.isfile(lib_path):
    lib_path = "/mnt/f/mario64ai/libsm64_headless.so"
lib = ctypes.CDLL(lib_path)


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


lib.sm64h_init()
lib.sm64h_reset()
state = SM64State()
lib.sm64h_get_state(ctypes.byref(state))
print(f"Raw pos: ({state.pos[0]:.1f}, {state.pos[1]:.1f}, {state.pos[2]:.1f})")
print(f"Raw health: {state.health}, level: {state.level}")

lib.sm64h_step.argtypes = [ctypes.c_int8, ctypes.c_int8, ctypes.c_uint16]
lib.sm64h_step.restype = SM64State
for i in range(50):
    state = lib.sm64h_step(0, 127, 0)  # stick forward
print(f"After 50 steps: pos=({state.pos[0]:.1f}, {state.pos[1]:.1f}, {state.pos[2]:.1f})")
print(f"vel=({state.vel[0]:.1f}, {state.vel[1]:.1f}, {state.vel[2]:.1f})")
lib.sm64h_close()
