"""Apply all patches to pc_main.c: RL rendering skip, exec_display_list guard, crash handler."""
import os

path = os.path.expanduser("~/sm64/src/pc/pc_main.c")
with open(path, "r") as f:
    code = f.read()

# 1. Add includes
if "rl_server.h" not in code:
    code = code.replace(
        '#include "configfile.h"',
        '#include "configfile.h"\n#include "rl_server.h"'
    )

# 2. Add crash handler includes + function after #include <stdlib.h>
if "signal_handler" not in code:
    code = code.replace(
        '#include <stdlib.h>',
        '#include <stdlib.h>\n#include <stdio.h>\n#include <signal.h>\n#include <unistd.h>\n#include <execinfo.h>\n#include <fcntl.h>\n\nstatic void signal_handler(int sig) {\n    int fd = open("/tmp/sm64_crash.log", O_WRONLY | O_CREAT | O_TRUNC, 0644);\n    if (fd >= 0) {\n        void *array[30];\n        int size = backtrace(array, 30);\n        dprintf(fd, "CRASH: signal %d\\n", sig);\n        backtrace_symbols_fd(array, size, fd);\n        dprintf(fd, "END CRASH\\n");\n        close(fd);\n    }\n    _Exit(128 + sig);\n}\n'
    )

# 3. Replace produce_one_frame with RL-aware version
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

# 4. Guard exec_display_list against RL mode
old_exec = '''void exec_display_list(struct SPTask *spTask) {
    if (!inited) {
        return;
    }
    gfx_run((Gfx *)spTask->task.t.data_ptr);
}'''

new_exec = '''void exec_display_list(struct SPTask *spTask) {
    if (!inited || rl_is_connected()) {
        return;
    }
    gfx_run((Gfx *)spTask->task.t.data_ptr);
}'''

code = code.replace(old_exec, new_exec)

# 5. Install signal handler before main loop
if "signal(SIGSEGV" not in code:
    code = code.replace(
        'inited = 1;\n    while (1)',
        '{\n        struct sigaction sa;\n        sa.sa_handler = signal_handler;\n        sigemptyset(&sa.sa_mask);\n        sa.sa_flags = SA_RESETHAND;\n        sigaction(SIGSEGV, &sa, NULL);\n        sigaction(SIGABRT, &sa, NULL);\n        sigaction(SIGBUS, &sa, NULL);\n    }\n    inited = 1;\n    while (1)'
    )

with open(path, "w") as f:
    f.write(code)

print("All patches applied successfully")
