"""Patch level_update.c: RL reset with forced cross-level warp via valid level number."""
import os

path = os.path.expanduser("~/sm64/src/game/level_update.c")
with open(path, "r") as f:
    code = f.read()

if "rl_server.h" not in code:
    code = code.replace(
        '#include "debug_course.h"',
        '#include "debug_course.h"\n#include "pc/rl_server.h"'
    )

old_block = """    if (gCurrDemoInput != NULL) {
        print_intro_text();"""

new_block = """    if (rl_get_and_clear_reset()) {
        gCurrLevelNum = LEVEL_CASTLE;
        initiate_warp(LEVEL_BOB, 1, 0x0A, 0);
        set_play_mode(PLAY_MODE_CHANGE_LEVEL);
        gMarioState->health = 0x0880;
        gMarioState->healCounter = 0;
        gMarioState->hurtCounter = 0;
        gMarioState->numCoins = 0;
        gHudDisplay.coins = 0;
        return 0;
    }

    if (gCurrDemoInput != NULL) {
        print_intro_text();"""

if "rl_get_and_clear_reset" in code:
    # Replace existing RL reset block
    import re
    code = re.sub(
        r'    if \(rl_get_and_clear_reset\(\)\) \{[^}]+\}',
        """    if (rl_get_and_clear_reset()) {
        gCurrLevelNum = LEVEL_CASTLE;
        initiate_warp(LEVEL_BOB, 1, 0x0A, 0);
        set_play_mode(PLAY_MODE_CHANGE_LEVEL);
        gMarioState->health = 0x0880;
        gMarioState->healCounter = 0;
        gMarioState->hurtCounter = 0;
        gMarioState->numCoins = 0;
        gHudDisplay.coins = 0;
        return 0;
    }""",
        code,
        count=1
    )
else:
    code = code.replace(old_block, new_block, 1)

with open(path, "w") as f:
    f.write(code)

print("Patched level_update.c with LEVEL_CASTLE fake origin")
