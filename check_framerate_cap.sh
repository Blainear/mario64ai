#!/bin/bash
# Run from the directory that contains the full SM64 PC source (e.g. sm64-port clone
# with src/pc/). If your build is in mario64ai, the source may be in a sibling sm64-port
# or the same repo — adjust SM64_SRC or run from that repo root.
#
# Usage: bash check_framerate_cap.sh [path-to-sm64-source-root]

SM64_SRC="${1:-.}"
echo "Searching in: $SM64_SRC"
echo ""

echo "=== fps / vsync / frame_rate / framerate ==="
grep -rn 'fps\|vsync\|frame_rate\|framerate' "$SM64_SRC"/src/ "$SM64_SRC"/include/ 2>/dev/null | grep -v '\.o:' | head -20

echo ""
echo "=== SDL_GL_SetSwapInterval / SwapWindow / Present ==="
grep -rn 'SDL_GL_SetSwapInterval\|SwapWindow\|SDL_RenderPresent\|glFinish\|glFlush' "$SM64_SRC"/src/ 2>/dev/null | head -20

echo ""
echo "=== sleep / usleep / nanosleep / delay (timing) ==="
grep -rn 'sleep\|usleep\|nanosleep\|SDL_Delay' "$SM64_SRC"/src/ 2>/dev/null | grep -v '//\|/\*' | head -20

echo ""
echo "=== 30 or 60 (possible FPS constants) ==="
grep -rn '\b30\b\|FPS\|frames_per_sec\|TARGET_FPS' "$SM64_SRC"/src/ 2>/dev/null | grep -v '\.o:\|0x30\|anim_30\|0,30' | head -20
