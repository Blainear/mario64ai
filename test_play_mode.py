"""Check play mode and area globals."""
import ctypes
import os

base = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(base, "libsm64_headless.so"))

gGlobalTimer = ctypes.c_uint32.in_dll(lib, "gGlobalTimer")
gCurrLevelNum = ctypes.c_int16.in_dll(lib, "gCurrLevelNum")
gCurrAreaIndex = ctypes.c_int16.in_dll(lib, "gCurrAreaIndex")

lib.sm64h_init()
print(f"After init: timer={gGlobalTimer.value} level={gCurrLevelNum.value} area={gCurrAreaIndex.value}")

try:
    sCurrPlayMode = ctypes.c_int16.in_dll(lib, "sCurrPlayMode")
    print(f"playMode={sCurrPlayMode.value}")
except Exception as e:
    print(f"sCurrPlayMode not accessible: {e}")

lib.sm64h_close()
