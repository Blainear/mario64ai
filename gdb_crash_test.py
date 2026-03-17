"""Minimal script to trigger second reset crash for GDB."""
import ctypes
import os

lib_path = os.path.expanduser("~/mario64ai/libsm64_headless.so")
if not os.path.isfile(lib_path):
    lib_path = "/mnt/f/mario64ai/libsm64_headless.so"

os.chdir(os.path.dirname(lib_path) or "/mnt/f/mario64ai")

lib = ctypes.CDLL(lib_path)
lib.sm64h_init()
lib.sm64h_reset()
print("Reset 1 OK")
for i in range(100):
    lib.sm64h_step(0, 127, 0)
print("100 steps OK")
lib.sm64h_reset()
print("Reset 2 OK")
