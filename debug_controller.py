"""Debug controller: step with forward stick and check action/position."""
import ctypes
import os

base = os.path.dirname(os.path.abspath(__file__))
lib_path = os.path.join(base, "libsm64_headless.so")
if not os.path.isfile(lib_path):
    lib_path = os.path.join(base, "sm64-port", "build", "us_pc", "libsm64_headless.so")

# Must run from sm64-port for config/assets
sm64_root = os.path.join(base, "sm64-port")
if os.path.isdir(sm64_root):
    os.chdir(sm64_root)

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

lib.sm64h_init.restype = ctypes.c_int32
lib.sm64h_reset.restype = ctypes.c_int32
lib.sm64h_step.argtypes = [ctypes.c_int8, ctypes.c_int8, ctypes.c_uint16]
lib.sm64h_step.restype = SM64State

lib.sm64h_init()
lib.sm64h_reset()

# Try max stick forward (stick_x=0, stick_y=127)
print("=== 10 steps with stick forward (0, 127) ===")
for i in range(10):
    state = lib.sm64h_step(0, 127, 0)
    print(f"Step {i}: pos=({state.pos[0]:.1f},{state.pos[1]:.1f},{state.pos[2]:.1f}) action=0x{state.action:08X}")

# Try with A button
print("\n=== 10 steps with stick forward + A (0x8000) ===")
for i in range(10):
    state = lib.sm64h_step(0, 127, 0x8000)
    print(f"Step {i}+A: pos=({state.pos[0]:.1f},{state.pos[1]:.1f},{state.pos[2]:.1f}) action=0x{state.action:08X}")

lib.sm64h_close()
