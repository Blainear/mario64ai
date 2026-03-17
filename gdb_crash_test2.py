"""Pinpoint: crash during steps or during second reset?"""
import ctypes
import os

lib_path = "/mnt/f/mario64ai/libsm64_headless.so"
os.chdir("/mnt/f/mario64ai")
lib = ctypes.CDLL(lib_path)

lib.sm64h_init()
lib.sm64h_reset()
print("Reset 1 OK")
for i in range(100):
    lib.sm64h_step(0, 127, 0)
    if (i + 1) % 25 == 0:
        print(f"  step {i+1} OK")
print("100 steps OK, calling reset 2...")
lib.sm64h_reset()
print("Reset 2 OK")
