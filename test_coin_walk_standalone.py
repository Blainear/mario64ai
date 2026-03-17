"""Standalone coin walk test - no gymnasium dependency."""
import ctypes
from ctypes import c_float, c_int8, c_int16, c_int32, c_uint8, c_uint16, c_uint32, Structure

class SM64State(Structure):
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
    ]

lib = ctypes.CDLL('./libsm64_headless.so')
lib.sm64h_init.restype = ctypes.c_int
lib.sm64h_reset.restype = ctypes.c_int
lib.sm64h_step.argtypes = [ctypes.c_int8, ctypes.c_int8, ctypes.c_uint16]
lib.sm64h_step.restype = SM64State
lib.sm64h_get_state.argtypes = [ctypes.POINTER(SM64State)]
lib.sm64h_get_state.restype = None

lib.sm64h_init()
lib.sm64h_reset()

# Step a few frames to let objects spawn
state = SM64State()
for i in range(30):
    lib.sm64h_step(0, 0, 0)
lib.sm64h_get_state(ctypes.byref(state))
print(f'pos: ({state.pos[0]:.0f}, {state.pos[1]:.0f}, {state.pos[2]:.0f})')
print(f'coins: {state.coins}')

# Try walking into known coin locations in BoB
for step in range(200):
    lib.sm64h_step(90, -90, 0)  # diagonal toward coins
    lib.sm64h_get_state(ctypes.byref(state))
    if state.coins > 0:
        print(f'Step {step}: GOT COIN at ({state.pos[0]:.0f},{state.pos[1]:.0f},{state.pos[2]:.0f})')
        break
else:
    print(f'No coins after 200 steps, final pos: ({state.pos[0]:.0f},{state.pos[1]:.0f},{state.pos[2]:.0f})')

lib.sm64h_close()
print('OK')
