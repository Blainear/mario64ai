"""Disable glReadPixels in rl_frame_capture.c to test if OpenGL causes crash."""
import os
path = os.path.expanduser("~/sm64/src/pc/rl_frame_capture.c")
with open(path, "r") as f:
    code = f.read()

code = code.replace(
    "glReadPixels(0, 0, SRC_W, SRC_H, GL_RGB, GL_UNSIGNED_BYTE, full);",
    "memset(full, 0, SRC_W * SRC_H * 3); /* glReadPixels disabled for testing */"
)

with open(path, "w") as f:
    f.write(code)
print("Disabled glReadPixels")
