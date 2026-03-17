#!/usr/bin/env python3
"""Fix corrupted gfx_sdl2.c - restore sync_framerate_with_timer and gfx_sdl_swap_buffers_*"""
import sys

# Path for ~/sm64 in WSL
path = "/home/mario/sm64/src/pc/gfx/gfx_sdl2.c"
if len(sys.argv) > 1:
    path = sys.argv[1]

with open(path, "r") as f:
    content = f.read()

old = """static void sync_framerate_with_timer(void) {    SDL_Delay(30);}static void gfx_sdl_swap_buffers_begin(void) {    if (!vsync_enabled) {        sync_framerate_with_timer();    }    SDL_GL_SwapWindow(wnd);}

static double gfx_sdl_get_time(void) {"""

new = """static void sync_framerate_with_timer(void) {
    if (getenv("SM64_RL_PORT")) return;  /* uncapped for RL training */
    static Uint32 last_time = 0;
    Uint32 now = SDL_GetTicks();
    Uint32 elapsed = now - last_time;
    if (elapsed < 33) {
        SDL_Delay(33 - elapsed);
    }
    last_time = SDL_GetTicks();
}

static void gfx_sdl_swap_buffers_begin(void) {
    if (!vsync_enabled) {
        sync_framerate_with_timer();
    }

    SDL_GL_SwapWindow(wnd);
}

static void gfx_sdl_swap_buffers_end(void) {
}

static double gfx_sdl_get_time(void) {"""

if old in content:
    content = content.replace(old, new)
    with open(path, "w") as f:
        f.write(content)
    print(f"Fixed {path}")
else:
    print("Pattern not found - file may already be fixed or have different content")
    sys.exit(1)
