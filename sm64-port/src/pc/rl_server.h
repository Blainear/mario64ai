#ifndef RL_SERVER_H
#define RL_SERVER_H

#include <stdint.h>

void rl_server_init(void);
void rl_server_frame(void);
void rl_server_shutdown(void);

/* Controller inputs set by RL server */
extern int8_t rl_stick_x;
extern int8_t rl_stick_y;
extern uint16_t rl_buttons;
extern int rl_has_input;

#endif
