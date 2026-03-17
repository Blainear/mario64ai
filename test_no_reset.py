"""Test: steps without reset vs after reset."""
import ctypes
import os

base = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(base, "libsm64_headless.so"))
lib.sm64h_init()

# Don't reset - just step immediately after init (Mario should be in BoB from boot)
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

# sm64h_step returns SM64State by value, takes (stick_x, stick_y, buttons)
lib.sm64h_step.argtypes = [ctypes.c_int8, ctypes.c_int8, ctypes.c_uint16]
lib.sm64h_step.restype = SM64State

lib.sm64h_get_state.argtypes = [ctypes.POINTER(SM64State)]
lib.sm64h_get_state.restype = None

state = SM64State()

# Skip reset, just step with forward input
print("=== Steps WITHOUT reset (right after boot) ===")
for i in range(20):
    state = lib.sm64h_step(0, 127, 0)
    if i % 3 == 0:
        print(f"Step {i}: pos=({state.pos[0]:.1f},{state.pos[1]:.1f},{state.pos[2]:.1f}) action=0x{int(state.action):08X}")

# Now reset and try again
print()
print("=== Steps AFTER reset ===")
lib.sm64h_reset()
lib.sm64h_get_state(ctypes.byref(state))
print(f"After reset: pos=({state.pos[0]:.1f},{state.pos[1]:.1f},{state.pos[2]:.1f}) action=0x{int(state.action):08X}")

for i in range(20):
    state = lib.sm64h_step(0, 127, 0)
    if i % 3 == 0:
        print(f"Step {i}: pos=({state.pos[0]:.1f},{state.pos[1]:.1f},{state.pos[2]:.1f}) action=0x{int(state.action):08X}")

lib.sm64h_close()
