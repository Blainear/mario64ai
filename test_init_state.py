import ctypes
from sm64_headless_env import SM64State

lib = ctypes.CDLL('./libsm64_headless.so')
lib.sm64h_init.restype = ctypes.c_int
lib.sm64h_get_state.argtypes = [ctypes.POINTER(SM64State)]
lib.sm64h_get_state.restype = None

rc = lib.sm64h_init()
print(f'init: {rc}')

state = SM64State()
lib.sm64h_get_state(ctypes.byref(state))
print(f'After init - pos: ({state.pos[0]:.0f}, {state.pos[1]:.0f}, {state.pos[2]:.0f})')
print(f'After init - health: {state.health}, coins: {state.coins}, level: {state.level}, dead: {state.dead}')

lib.sm64h_reset.restype = ctypes.c_int
rc2 = lib.sm64h_reset()
print(f'reset: {rc2}')

lib.sm64h_get_state(ctypes.byref(state))
print(f'After reset - pos: ({state.pos[0]:.0f}, {state.pos[1]:.0f}, {state.pos[2]:.0f})')
print(f'After reset - health: {state.health}, coins: {state.coins}, level: {state.level}, dead: {state.dead}')

lib.sm64h_close()
