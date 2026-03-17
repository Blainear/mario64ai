import ctypes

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
lib.sm64h_debug_mario.restype = ctypes.c_int

lib.sm64h_init()
lib.sm64h_reset()

# Step 50 frames with forward movement
for i in range(50):
    lib.sm64h_step(0, 127, 0)

print('Mario debug:')
lib.sm64h_debug_mario()
lib.sm64h_close()
