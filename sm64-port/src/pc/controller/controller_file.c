#include <stdio.h>
#include <stdlib.h>
#include <ultra64.h>
#include "controller_api.h"

static FILE *input_file = NULL;
static int inputs_done = 0;
static int done_frames = 0;

static void file_init(void) {
    /* When RL socket is active, never use inputs.bin — let live policy control */
    if (getenv("SM64_RL_PORT")) {
        printf("controller_file: skipped (SM64_RL_PORT active, using RL socket)\n");
        return;
    }
    input_file = fopen("inputs.bin", "rb");
    if (input_file) {
        printf("controller_file: opened inputs.bin\n");
    } else {
        printf("controller_file: no inputs.bin found\n");
    }
}

static void file_read(OSContPad *pad) {
    if (inputs_done) {
        done_frames++;
        if (done_frames > 60) {  // 2 seconds after last input
            printf("controller_file: inputs finished, exiting\n");
            exit(0);
        }
        return;
    }
    if (!input_file) return;
    /* Read inputs in menu too (for boot sequence to reach BoB) */
    int8_t stick_x, stick_y;
    uint16_t buttons;
    if (fread(&stick_x, 1, 1, input_file) != 1 ||
        fread(&stick_y, 1, 1, input_file) != 1 ||
        fread(&buttons, 2, 1, input_file) != 1) {
        fclose(input_file);
        input_file = NULL;
        inputs_done = 1;
        printf("controller_file: end of inputs, exiting in 2s\n");
        return;
    }
    pad->stick_x = stick_x;
    pad->stick_y = stick_y;
    pad->button = buttons;
}

struct ControllerAPI controller_file = { file_init, file_read };
