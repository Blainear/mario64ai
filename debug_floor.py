"""Check floor height and Mario state - does collision load?"""
import ctypes
import os

base = os.path.dirname(os.path.abspath(__file__))
lib_path = os.path.join(base, "libsm64_headless.so")
if not os.path.isfile(lib_path):
    lib_path = os.path.join(base, "sm64-port", "build", "us_pc", "libsm64_headless.so")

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

# Run 30 frames with no input - see if Mario falls
print("=== 30 frames, no input - check pos, vel, action, level ===")
for i in range(30):
    state = lib.sm64h_step(0, 0, 0)
    if i % 5 == 0:
        print(f"Step {i}: pos=({state.pos[0]:.1f},{state.pos[1]:.1f},{state.pos[2]:.1f}) vel=({state.vel[0]:.1f},{state.vel[1]:.1f},{state.vel[2]:.1f}) action=0x{state.action:08X} level={state.level}")

lib.sm64h_close()
