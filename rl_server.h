#ifndef RL_SERVER_H
#define RL_SERVER_H

#include <stdint.h>

void rl_server_init(void);
void rl_server_frame(void);
void rl_apply_deferred_reset(void);
void rl_server_shutdown(void);
int rl_is_connected(void);
int rl_get_and_clear_reset(void);

/* Controller inputs set by RL server */
extern int8_t rl_stick_x;
extern int8_t rl_stick_y;
extern uint16_t rl_buttons;
extern int rl_has_input;

#endif
