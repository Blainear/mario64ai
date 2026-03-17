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
        ('dead', ctypes.c_int16),
    ]

lib = ctypes.CDLL('./libsm64_headless.so')
lib.sm64h_init.restype = ctypes.c_int
lib.sm64h_reset.restype = ctypes.c_int
lib.sm64h_step.argtypes = [ctypes.c_int8, ctypes.c_int8, ctypes.c_uint16]
lib.sm64h_step.restype = SM64State

lib.sm64h_init()
lib.sm64h_reset()

coins = 0
max_x, min_x, max_z, min_z = -99999, 99999, -99999, 99999
for step in range(5000):
    sx = random.choice([-127, -90, 0, 90, 127])
    sy = random.choice([-127, -90, 0, 90, 127])
    btn = random.choice([0, 0x8000, 0])  # sometimes A to jump
    state = lib.sm64h_step(sx, sy, btn)
    x, z = state.pos[0], state.pos[2]
    max_x = max(max_x, x)
    min_x = min(min_x, x)
    max_z = max(max_z, z)
    min_z = min(min_z, z)
    if state.coins > coins:
        coins = state.coins
        print(f'Step {step}: COIN! total={coins} pos=({x:.0f},{state.pos[1]:.0f},{z:.0f})')
    if step % 1000 == 0:
        print(f'Step {step}: pos=({x:.0f},{state.pos[1]:.0f},{z:.0f}) coins={state.coins}')

print(f'Coverage: X=[{min_x:.0f},{max_x:.0f}] Z=[{min_z:.0f},{max_z:.0f}]')
print(f'Final coins: {coins}')
lib.sm64h_close()
