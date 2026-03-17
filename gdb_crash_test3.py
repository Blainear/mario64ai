"""Pinpoint crash with more prints."""
import ctypes
import os
import sys

print("1", flush=True)
lib_path = "/mnt/f/mario64ai/libsm64_headless.so"
os.chdir("/mnt/f/mario64ai")
print("2", flush=True)
lib = ctypes.CDLL(lib_path)
print("3", flush=True)
lib.sm64h_init()
print("4", flush=True)
lib.sm64h_reset()
print("Reset 1 OK", flush=True)
for i in range(100):
    lib.sm64h_step(0, 127, 0)
    if (i + 1) % 25 == 0:
        print(f"  step {i+1} OK", flush=True)
print("100 steps OK, calling reset 2...", flush=True)
lib.sm64h_reset()
print("Reset 2 OK", flush=True)
