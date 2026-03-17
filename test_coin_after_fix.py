import ctypes, random

class SM64State(ctypes.Structure):
    _fields_ = [
        ('pos', ctypes.c_float * 3),
        ('vel', ctypes.c_float * 3),
        ('face_angle', ctypes.c_float),
        ('health', ctypes.c_int32),
        ('coins', ctypes.c_int16),
        ('stars', ctypes.c_int16),
        ('action', ctypes.c_uint32),
        ('level', ctypes.c_int16),
        ('dead', ctypes.c_uint8),
        ('nearest_coin_dist', ctypes.c_int32),
        ('nearest_coin_angle', ctypes.c_int32),
    ]

lib = ctypes.CDLL('./libsm64_headless.so')
lib.sm64h_init.restype = ctypes.c_int
lib.sm64h_reset.restype = ctypes.c_int
lib.sm64h_step.argtypes = [ctypes.c_int8, ctypes.c_int8, ctypes.c_uint16]
lib.sm64h_step.restype = SM64State
lib.sm64h_debug_mario.restype = ctypes.c_int

lib.sm64h_init()
lib.sm64h_reset()

print('After reset:')
lib.sm64h_debug_mario()
print()

coins = 0
for step in range(5000):
    sx = random.choice([-127, -90, 0, 90, 127])
    sy = random.choice([-127, -90, 0, 90, 127])
    btn = random.choice([0, 0x8000, 0])
    state = lib.sm64h_step(sx, sy, btn)
    if state.coins > coins:
        coins = state.coins
        print(f'Step {step}: COIN! total={coins} pos=({state.pos[0]:.0f},{state.pos[1]:.0f},{state.pos[2]:.0f})')
    if step % 1000 == 0:
        print(f'Step {step}: pos=({state.pos[0]:.0f},{state.pos[1]:.0f},{state.pos[2]:.0f}) coins={state.coins}')

print(f'Final: coins={coins}')
lib.sm64h_close()
