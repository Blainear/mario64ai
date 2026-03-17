#!/usr/bin/env python3
"""Run sm64h_debug before and after one step with forward stick."""
import ctypes
import os

os.chdir("sm64-port")  # so config and assets are found
lib_path = os.path.abspath("build/us_pc/libsm64_headless.so")
lib = ctypes.CDLL(lib_path)

lib.sm64h_init()
lib.sm64h_reset()
print("--- After reset ---")
lib.sm64h_debug()
lib.sm64h_step(ctypes.c_int8(0), ctypes.c_int8(127), ctypes.c_uint16(0))
print("--- After 1 step with forward stick ---")
lib.sm64h_debug()
lib.sm64h_close()
