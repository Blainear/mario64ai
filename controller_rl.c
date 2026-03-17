#include <stdio.h>
#include "controller_api.h"
#include "../rl_server.h"

static int rl_read_count = 0;

static void rl_init(void) {
    rl_server_init();
}

static void rl_read(OSContPad *pad) {
    if (rl_has_input) {
        pad->stick_x = rl_stick_x;
        pad->stick_y = rl_stick_y;
        pad->button = rl_buttons;
        rl_read_count++;
        if (rl_read_count % 100 == 0) {
            fprintf(stderr, "RL_READ #%d: stick=(%d,%d) btn=0x%04X\n",
                    rl_read_count, rl_stick_x, rl_stick_y, rl_buttons);
        }
    }
}

struct ControllerAPI controller_rl = {
    rl_init,
    rl_read
};
