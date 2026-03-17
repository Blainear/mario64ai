import ctypes
from sm64_headless_env import SM64State

lib = ctypes.CDLL('./libsm64_headless.so')
lib.sm64h_init.restype = ctypes.c_int
lib.sm64h_reset.restype = ctypes.c_int
lib.sm64h_step.argtypes = [ctypes.c_int8, ctypes.c_int8, ctypes.c_uint16]
lib.sm64h_get_state.argtypes = [ctypes.POINTER(SM64State)]
lib.sm64h_get_state.restype = None

lib.sm64h_init()
print('Init OK')

# Do 50 resets to trigger full warp on reset 50
for i in range(50):
    rc = lib.sm64h_reset()
print(f'After 50 resets: rc={rc}')

state = SM64State()
lib.sm64h_get_state(ctypes.byref(state))
print(f'pos: ({state.pos[0]:.0f}, {state.pos[1]:.0f}, {state.pos[2]:.0f})')
print(f'health: {state.health}, coins: {state.coins}, level: {state.level}')

# Walk around with different directions to find coins
coins = 0
actions = [(0, 127, 0), (127, 0, 0), (0, -127, 0), (-127, 0, 0)]  # N E S W
for d, (sx, sy, btn) in enumerate(actions):
    for step in range(300):
        lib.sm64h_step(sx, sy, btn)
        lib.sm64h_get_state(ctypes.byref(state))
        c = state.coins
        if c > coins:
            coins = c
            print(f'  Dir {d} step {step}: coin! total={coins} pos=({state.pos[0]:.0f},{state.pos[1]:.0f},{state.pos[2]:.0f})')

print(f'Final coins: {coins}')
lib.sm64h_close()
