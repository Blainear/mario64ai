import ctypes
lib = ctypes.CDLL('./libsm64_headless.so')
lib.sm64h_init.restype = ctypes.c_int
rc = lib.sm64h_init()
print(f'sm64h_init returned: {rc}')

lib.sm64h_reset.restype = ctypes.c_int
rc2 = lib.sm64h_reset()
print(f'sm64h_reset returned: {rc2}')
lib.sm64h_close()
