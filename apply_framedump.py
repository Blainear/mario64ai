#!/usr/bin/env python3
"""Apply frame dump patch to gfx_pc.c"""

with open("src/pc/gfx/gfx_pc.c", "r") as f:
    code = f.read()

# Add includes at top
if "frame_dump_counter" not in code:
    code = code.replace(
        "#include <math.h>",
        "#include <math.h>\n#include <stdio.h>\n#include <sys/stat.h>\n#include <GL/gl.h>\nstatic int frame_dump_counter = 0;",
        1
    )

    # Add frame dump in gfx_end_frame
    old = """void gfx_end_frame(void) {
    if (!dropped_frame) {
        gfx_rapi->finish_render();
        gfx_wapi->swap_buffers_end();
    }
}"""

    new = """void gfx_end_frame(void) {
    if (!dropped_frame) {
        gfx_rapi->finish_render();
        // Frame dump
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
                    // Flip vertically (OpenGL is bottom-up)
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
    print("Patched gfx_pc.c with frame dumping")
else:
    print("Already patched")
