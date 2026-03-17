"""Narrow down crash location."""
import ctypes
import os
import sys

lib_path = "/mnt/f/mario64ai/libsm64_headless.so"
lib = ctypes.CDLL(lib_path)

print("Calling sm64h_init...", flush=True)
lib.sm64h_init()
print("sm64h_init OK", flush=True)

print("Calling sm64h_reset (first time)...", flush=True)
lib.sm64h_reset()
print("sm64h_reset OK", flush=True)

print("Calling sm64h_step 200 times...", flush=True)
for j in range(200):
    lib.sm64h_step(0, 127, 0)
    if j % 5 == 0:
        print(f"  step {j} OK", flush=True)
print("200 steps OK", flush=True)

print("Calling sm64h_reset (second time)...", flush=True)
lib.sm64h_reset()
print("sm64h_reset (2nd) OK", flush=True)

print("Calling sm64h_step 200 times...", flush=True)
for j in range(200):
    lib.sm64h_step(0, 127, 0)
print("200 steps OK", flush=True)

print("Calling sm64h_reset (third time)...", flush=True)
lib.sm64h_reset()
print("All OK", flush=True)
lib.sm64h_close()
