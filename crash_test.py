"""Reproduce reset crash for GDB debugging."""
import ctypes
import os

lib_path = "/mnt/f/mario64ai/libsm64_headless.so"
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


lib.sm64h_init.restype = ctypes.c_int
lib.sm64h_reset.restype = ctypes.c_int
lib.sm64h_step.argtypes = [ctypes.c_int8, ctypes.c_int8, ctypes.c_uint16]
lib.sm64h_step.restype = SM64State

lib.sm64h_init()
for i in range(20):
    lib.sm64h_reset()
    print(f"Reset {i} OK")
    for j in range(200):
        lib.sm64h_step(0, 127, 0)
    print(f"  200 steps OK")
lib.sm64h_close()
