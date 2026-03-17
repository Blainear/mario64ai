#ifndef RL_FRAME_CAPTURE_H
#define RL_FRAME_CAPTURE_H

#include <stdint.h>

#define RL_FRAME_W 84
#define RL_FRAME_H 84
#define RL_FRAME_SIZE (RL_FRAME_W * RL_FRAME_H * 3)  /* 21168 bytes RGB */

int rl_capture_frame(uint8_t *out_buf);

#endif
