#include "rl_frame_capture.h"
#include <stdlib.h>
#include <string.h>

#ifdef ENABLE_OPENGL
#ifdef __MINGW32__
#define FOR_WINDOWS 1
#else
#define FOR_WINDOWS 0
#endif
#if FOR_WINDOWS
#include <GL/glew.h>
#else
#include <SDL2/SDL.h>
#include <SDL2/SDL_opengles2.h>
#endif
#endif

#define SRC_W 640
#define SRC_H 480

int rl_capture_frame(uint8_t *out_buf) {
#ifdef ENABLE_OPENGL
    uint8_t *full = (uint8_t *)malloc(SRC_W * SRC_H * 3);
    if (!full) return -1;

    glReadPixels(0, 0, SRC_W, SRC_H, GL_RGB, GL_UNSIGNED_BYTE, full);

    for (int dy = 0; dy < RL_FRAME_H; dy++) {
        int sy = (SRC_H - 1) - (dy * SRC_H / RL_FRAME_H);
        for (int dx = 0; dx < RL_FRAME_W; dx++) {
            int sx = dx * SRC_W / RL_FRAME_W;
            int src_idx = (sy * SRC_W + sx) * 3;
            int dst_idx = (dy * RL_FRAME_W + dx) * 3;
            out_buf[dst_idx + 0] = full[src_idx + 0];
            out_buf[dst_idx + 1] = full[src_idx + 1];
            out_buf[dst_idx + 2] = full[src_idx + 2];
        }
    }

    free(full);
    return 0;
#else
    (void)out_buf;
    return -1;
#endif
}
