#!/usr/bin/env python3
"""Patch sm64-port: frame dump + gate inputs behind LEVEL_BOB"""

# Patch 1: Add frame dumping to gfx_pc.c
with open("src/pc/gfx/gfx_pc.c", "r") as f:
    code = f.read()

if "frame_dump_counter" not in code:
    code = code.replace(
        "#include <math.h>",
        "#include <math.h>\n#include <stdio.h>\n#include <sys/stat.h>\n#include <GL/gl.h>\nstatic int frame_dump_counter = 0;",
        1
    )
    old = """void gfx_end_frame(void) {
    if (!dropped_frame) {
        gfx_rapi->finish_render();
        gfx_wapi->swap_buffers_end();
    }
}"""
    new = """void gfx_end_frame(void) {
    if (!dropped_frame) {
        gfx_rapi->finish_render();
        {
            static int dir_created = 0;
            if (!dir_created) { mkdir("/tmp/sm64frames", 0755); dir_created = 1; }
            int w = gfx_current_dimensions.width;
            int h = gfx_current_dimensions.height;
            unsigned char *buf = (unsigned char *)malloc(w * h * 3);
            if (buf) {
                glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, buf);
                char fname[256];
                snprintf(fname, sizeof(fname), "/tmp/sm64frames/frame_%06d.raw", frame_dump_counter);
                FILE *fp = fopen(fname, "wb");
                if (fp) {
                    for (int y = h - 1; y >= 0; y--)
                        fwrite(buf + y * w * 3, 1, w * 3, fp);
                    fclose(fp);
                }
                free(buf);
            }
            frame_dump_counter++;
        }
        gfx_wapi->swap_buffers_end();
    }
}"""
    code = code.replace(old, new)
    with open("src/pc/gfx/gfx_pc.c", "w") as f:
        f.write(code)
    print("Patched gfx_pc.c")
else:
    print("gfx_pc.c already patched")

# Patch 2: Gate controller_file.c behind LEVEL_BOB
with open("src/pc/controller/controller_file.c", "r") as f:
    code = f.read()

if "gCurrLevelNum" not in code:
    code = code.replace(
        '#include "controller_api.h"',
        '#include "controller_api.h"\n#include "game/area.h"'
    )
    code = code.replace(
        "if (!input_file) return;",
        "if (!input_file) return;\n    if (gCurrLevelNum != LEVEL_BOB) return;"
    )
    with open("src/pc/controller/controller_file.c", "w") as f:
        f.write(code)
    print("Patched controller_file.c")
else:
    print("controller_file.c already patched")

print("Done")
