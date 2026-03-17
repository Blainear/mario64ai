import re

with open("src/pc/pc_main.c", "r") as f:
    code = f.read()

# 1. Add #include "rl_server.h" after the configfile.h include
code = code.replace(
    '#include "configfile.h"',
    '#include "configfile.h"\n#include "rl_server.h"'
)

# 2. Replace produce_one_frame with RL-aware version that skips rendering
old_func = '''void produce_one_frame(void) {
    gfx_start_frame();
    game_loop_one_iteration();
    
    int samples_left = audio_api->buffered();
    u32 num_audio_samples = samples_left < audio_api->get_desired_buffered() ? SAMPLES_HIGH : SAMPLES_LOW;
    //printf("Audio samples: %d %u\\n", samples_left, num_audio_samples);
    s16 audio_buffer[SAMPLES_HIGH * 2 * 2];
    for (int i = 0; i < 2; i++) {
        /*if (audio_cnt-- == 0) {
            audio_cnt = 2;
        }
        u32 num_audio_samples = audio_cnt < 2 ? 528 : 544;*/
        create_next_audio_buffer(audio_buffer + i * (num_audio_samples * 2), num_audio_samples);
    }
    //printf("Audio samples before submitting: %d\\n", audio_api->buffered());
    audio_api->play((u8 *)audio_buffer, 2 * num_audio_samples * 4);
    
    gfx_end_frame();
}'''

new_func = '''void produce_one_frame(void) {
    extern int rl_is_connected(void);
    int rl_active = rl_is_connected();

    if (!rl_active) {
        gfx_start_frame();
    }

    game_loop_one_iteration();

    if (rl_active) {
        rl_server_frame();
    }

    if (!rl_active) {
        int samples_left = audio_api->buffered();
        u32 num_audio_samples = samples_left < audio_api->get_desired_buffered() ? SAMPLES_HIGH : SAMPLES_LOW;
        s16 audio_buffer[SAMPLES_HIGH * 2 * 2];
        for (int i = 0; i < 2; i++) {
            create_next_audio_buffer(audio_buffer + i * (num_audio_samples * 2), num_audio_samples);
        }
        audio_api->play((u8 *)audio_buffer, 2 * num_audio_samples * 4);
        gfx_end_frame();
    }
}'''

code = code.replace(old_func, new_func)

with open("src/pc/pc_main.c", "w") as f:
    f.write(code)

print("Patched successfully")
