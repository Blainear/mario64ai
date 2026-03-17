"""Test: init only, no reset - do steps work?"""
import ctypes
import os
import sys

lib_path = "/mnt/f/mario64ai/libsm64_headless.so"
os.chdir("/mnt/f/mario64ai")
lib = ctypes.CDLL(lib_path)
lib.sm64h_init()
# No reset - sm64h_init already gets us to BoB
print("Init OK, stepping...", flush=True)
for i in range(150):
    lib.sm64h_step(0, 127, 0)
    if (i + 1) % 50 == 0:
        print(f"  step {i+1} OK", flush=True)
print("150 steps OK", flush=True)
