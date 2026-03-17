"""Patch exec_display_list to skip gfx_run when RL is active."""
import os
path = os.path.expanduser("~/sm64/src/pc/pc_main.c")
with open(path, "r") as f:
    code = f.read()

old = """void exec_display_list(struct SPTask *spTask) {
    if (!inited) {
        return;
    }
    gfx_run((Gfx *)spTask->task.t.data_ptr);
}"""

new = """void exec_display_list(struct SPTask *spTask) {
    if (!inited) {
        return;
    }
    if (rl_is_connected()) {
        return;
    }
    gfx_run((Gfx *)spTask->task.t.data_ptr);
}"""

code = code.replace(old, new, 1)

with open(path, "w") as f:
    f.write(code)
print("Patched exec_display_list")
