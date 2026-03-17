import ctypes

lib = ctypes.CDLL('./libsm64_headless.so')
lib.sm64h_init.restype = ctypes.c_int
lib.sm64h_reset.restype = ctypes.c_int
lib.sm64h_debug_area.restype = ctypes.c_int

lib.sm64h_init()
lib.sm64h_reset()
print('Debug area info:')
lib.sm64h_debug_area()
lib.sm64h_close()
