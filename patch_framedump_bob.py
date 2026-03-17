#!/usr/bin/env python3
"""Gate frame dump behind LEVEL_BOB for performance."""

with open("src/pc/gfx/gfx_pc.c", "r") as f:
    code = f.read()

# Add the level header include if not present
if "game/area.h" not in code:
    code = code.replace(
        "#include <GL/gl.h>",
        "#include <GL/gl.h>\n#include \"game/area.h\""
    )

# Gate frame dumping behind LEVEL_BOB (9)
code = code.replace(
    "static int dir_created = 0;",
    "static int dir_created = 0;\n            if (gCurrLevelNum != LEVEL_BOB) goto skip_dump;"
)

code = code.replace(
    "frame_dump_counter++;",
    "frame_dump_counter++;\n            skip_dump: ;"
)

with open("src/pc/gfx/gfx_pc.c", "w") as f:
    f.write(code)
print("Patched: frame dump only in BoB")
