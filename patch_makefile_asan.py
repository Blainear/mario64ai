"""Add ASAN flags to SM64 Makefile."""
import os
path = os.path.expanduser("~/sm64/Makefile")
with open(path, "r") as f:
    mk = f.read()

mk = mk.replace(
    "  PLATFORM_CFLAGS  := -DTARGET_LINUX",
    "  PLATFORM_CFLAGS  := -g -fsanitize=address -fno-omit-frame-pointer -DTARGET_LINUX"
)
mk = mk.replace(
    "  PLATFORM_LDFLAGS := -lm -lpthread",
    "  PLATFORM_LDFLAGS := -fsanitize=address -rdynamic -lm -lpthread"
)

with open(path, "w") as f:
    f.write(mk)
print("Makefile patched for ASAN")
