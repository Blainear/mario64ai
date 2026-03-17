#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <fcntl.h>
#include <errno.h>

#include "rl_server.h"
#include "rl_frame_capture.h"
#include "sm64.h"
#include "types.h"
#include "level_table.h"
#include "game/level_update.h"
#include "game/area.h"
#include "game/camera.h"
#include "game/mario.h"
#include "game/object_list_processor.h"
#include "engine/surface_collision.h"
#include "engine/math_util.h"
#include "object_constants.h"

/* State packet sent to Python each frame (80 bytes) */
typedef struct {
    float pos_x, pos_y, pos_z;           /* 12 */
    float vel_x, vel_y, vel_z;           /* 12 */
    float face_angle_yaw;                /* 4 */
    int32_t action;                      /* 4 */
    int32_t health;                      /* 4 */
    int16_t num_coins;                   /* 2 */
    int16_t num_stars;                   /* 2 */
    int16_t num_lives;                   /* 2 */
    int16_t level_num;                   /* 2 */
    int16_t area_index;                  /* 2 */
    int16_t flags;                       /* 2 */
    float wall_dist;                     /* 4 */
    float floor_height;                  /* 4 */
    float ceil_height;                   /* 4 */
    float forward_vel;                   /* 4 */
    float peak_height;                   /* 4 */
    uint32_t collided_types;             /* 4 */
    uint32_t frame_num;                  /* 4 */
    uint8_t dead;                        /* 1 */
    uint8_t star_grabbed;                /* 1 */
    uint8_t padding[2];                  /* 2 */
} __attribute__((packed)) RLStatePacket;

/* Action packet received from Python (4 bytes) */
typedef struct {
    int8_t stick_x;
    int8_t stick_y;
    uint16_t buttons;
} __attribute__((packed)) RLActionPacket;

#define CMD_ACTION      0x01
#define CMD_SAVE_STATE  0x02
#define CMD_LOAD_STATE  0x03
#define CMD_RESET       0x04

static int server_fd = -1;
static int client_fd = -1;
static int rl_enabled = 0;
static uint32_t frame_counter = 0;
static int boot_frame_counter = 0;

int8_t rl_stick_x = 0;
int8_t rl_stick_y = 0;
uint16_t rl_buttons = 0;
int rl_has_input = 0;

extern void initiate_warp(s16 destLevel, s16 destArea, s16 destWarpNode, s32 arg3);
extern void set_play_mode(s16 playMode);
extern void game_loop_one_iteration(void);

#define PLAY_MODE_CHANGE_LEVEL 4
#define BOB_SPAWN_X (-6558.0f)
#define BOB_SPAWN_Y (1000.0f)
#define BOB_SPAWN_Z (6464.0f)
#define BOB_SPAWN_YAW (0x6000)
#define BOB_AUTORESET_X (-6552.0f)
#define BOB_AUTORESET_Y (0.0f)
#define BOB_AUTORESET_Z (6471.0f)

void rl_server_init(void) {
    const char *port_str = getenv("SM64_RL_PORT");
    if (!port_str) return;

    int port = atoi(port_str);
    if (port <= 0) return;

    server_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) { perror("rl_server socket"); return; }

    int opt = 1;
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)port);

    if (bind(server_fd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        perror("rl_server bind"); close(server_fd); server_fd = -1; return;
    }
    listen(server_fd, 1);

    printf("RL Server: waiting for connection on port %d...\n", port);
    client_fd = accept(server_fd, NULL, NULL);
    if (client_fd < 0) {
        perror("rl_server accept"); close(server_fd); server_fd = -1; return;
    }

    int flag = 1;
    setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));

    printf("RL Server: client connected!\n");
    rl_enabled = 1;
    frame_counter = 0;
}

void rl_server_frame(void) {
    if (!rl_enabled) return;

    struct MarioState *m = gMarioState;

    /* Delayed auto-warp + teleport to BoB (title screen safe — wait for boot) */
    {
        boot_frame_counter++;

        if (boot_frame_counter == 300 && gCurrLevelNum != LEVEL_BOB) {
            gCurrSaveFileNum = 1;
            initiate_warp(LEVEL_BOB, 1, 0x0A, 0);
            set_play_mode(PLAY_MODE_CHANGE_LEVEL);
        }

        /* Teleport at 340 disabled — causes segfault; warp already puts Mario at BoB spawn */
    }

    // Build state packet — use zeros if Mario isn't initialized yet
    RLStatePacket state;
    memset(&state, 0, sizeof(state));

    if (m && m->marioObj) {
        state.pos_x = m->pos[0];
        state.pos_y = m->pos[1];
        state.pos_z = m->pos[2];
        state.vel_x = m->vel[0];
        state.vel_y = m->vel[1];
        state.vel_z = m->vel[2];
        state.face_angle_yaw = (float)(m->faceAngle[1]);
        state.action = (int32_t)m->action;
        state.health = (int32_t)m->health;
        state.flags = (int16_t)(m->flags & 0xFFFF);
        state.floor_height = m->floorHeight;
        state.forward_vel = m->forwardVel;
        state.peak_height = m->peakHeight;
        state.collided_types = m->collidedObjInteractTypes;
        state.dead = (m->health <= 0x0110 || m->pos[1] < -1000) ? 1 : 0;
    }

    state.num_coins = gHudDisplay.coins;
    state.num_stars = gHudDisplay.stars;
    state.num_lives = gHudDisplay.lives;
    state.level_num = gCurrLevelNum;
    state.area_index = gCurrAreaIndex;
    state.frame_num = frame_counter++;

    /* Send state + frame pixels */
    uint8_t send_buf[sizeof(RLStatePacket) + RL_FRAME_SIZE];
    memcpy(send_buf, &state, sizeof(state));

    if (rl_capture_frame(send_buf + sizeof(state)) != 0) {
        memset(send_buf + sizeof(state), 0, RL_FRAME_SIZE);
    }

    ssize_t total = sizeof(send_buf);
    ssize_t sent_bytes = 0;
    while (sent_bytes < total) {
#ifdef __linux__
        ssize_t n = send(client_fd, send_buf + sent_bytes, total - sent_bytes, MSG_NOSIGNAL);
#else
        ssize_t n = send(client_fd, send_buf + sent_bytes, total - sent_bytes, 0);
#endif
        if (n <= 0) { close(client_fd); client_fd = -1; return; }
        sent_bytes += n;
    }

    uint8_t cmd;
    ssize_t rcvd = recv(client_fd, &cmd, 1, MSG_WAITALL);
    if (rcvd != 1) {
        printf("RL Server: client disconnected (recv cmd)\n");
        rl_enabled = 0;
        return;
    }

    rl_has_input = 0;
    if (cmd == CMD_ACTION) {
        RLActionPacket action;
        rcvd = recv(client_fd, &action, sizeof(action), MSG_WAITALL);
        if (rcvd != (ssize_t)sizeof(action)) {
            rl_enabled = 0;
            return;
        }
        rl_stick_x = action.stick_x;
        rl_stick_y = action.stick_y;
        rl_buttons = action.buttons;
        rl_has_input = 1;

        // Debug: print every 100 frames
        if (frame_counter % 100 == 0) {
            fprintf(stderr, "RL frame %u: stick=(%d,%d) btn=0x%04X level=%d pos=(%.0f,%.0f,%.0f)\n",
                    (unsigned)frame_counter, action.stick_x, action.stick_y, action.buttons,
                    gCurrLevelNum, state.pos_x, state.pos_y, state.pos_z);
        }
    } else if (cmd == CMD_RESET) {
        gHudDisplay.coins = 0;
        rl_stick_x = 0;
        rl_stick_y = 0;
        rl_buttons = 0;
        rl_has_input = 1;

        /* Fast teleport when already in BoB (no warp, no menu, instant) */
        if (gCurrLevelNum == LEVEL_BOB && m && m->marioObj) {
            f32 floorY = find_floor(BOB_SPAWN_X, BOB_SPAWN_Y, BOB_SPAWN_Z, &m->floor);
            if (floorY <= -11000.0f) floorY = BOB_SPAWN_Y;

            m->pos[0] = BOB_SPAWN_X;
            m->pos[1] = floorY;
            m->pos[2] = BOB_SPAWN_Z;
            vec3f_set(m->vel, 0, 0, 0);
            m->forwardVel = 0;
            m->slideVelX = 0;
            m->slideVelZ = 0;
            m->faceAngle[0] = 0;
            m->faceAngle[1] = BOB_SPAWN_YAW;
            m->faceAngle[2] = 0;
            vec3s_set(m->angleVel, 0, 0, 0);
            m->health = 0x880;
            m->numCoins = 0;
            m->hurtCounter = 0;
            m->healCounter = 0;
            m->capTimer = 0;
            m->quicksandDepth = 0.0f;
            m->floorHeight = floorY;
            m->ceilHeight = 20000.0f;
            m->waterLevel = -11000;

            set_mario_action(m, ACT_IDLE, 0);
            m->marioObj = gMarioObject;

            if (gMarioObject) {
                struct Object *o = gMarioObject;
                o->oPosX = m->pos[0];
                o->oPosY = m->pos[1];
                o->oPosZ = m->pos[2];
                o->oMoveAnglePitch = m->faceAngle[0];
                o->oMoveAngleYaw = m->faceAngle[1];
                o->oMoveAngleRoll = m->faceAngle[2];
                vec3f_copy(o->header.gfx.pos, m->pos);
                vec3s_set(o->header.gfx.angle, 0, m->faceAngle[1], 0);
                o->oVelX = 0;
                o->oVelY = 0;
                o->oVelZ = 0;
                o->hitboxRadius = 37.0f;
                o->hitboxHeight = 160.0f;
                o->hurtboxRadius = 0.0f;
                o->hurtboxHeight = 0.0f;
                o->oInteractType = 0;
                o->activeFlags = ACTIVE_FLAG_ACTIVE;
            }

            for (int f = 0; f < 15; f++) {
                rl_stick_x = 0;
                rl_stick_y = 0;
                rl_buttons = 0;
                rl_has_input = 1;
                game_loop_one_iteration();
            }
            printf("Fast teleport reset complete - now in BoB area 1\n");
        } else {
            /* Not in BoB yet: use warp to get there */
            initiate_warp(LEVEL_BOB, 1, 0x0A, 0);
            set_play_mode(PLAY_MODE_CHANGE_LEVEL);
            if (m) m->health = 0x0880;
        }
    }

    /* During boot: press START+A to get past title screen (like headless) */
    if (boot_frame_counter < 300 && boot_frame_counter % 15 < 3) {
        rl_buttons = A_BUTTON | START_BUTTON;
        rl_has_input = 1;
    }
}

void rl_server_shutdown(void) {
    if (client_fd >= 0) { close(client_fd); client_fd = -1; }
    if (server_fd >= 0) { close(server_fd); server_fd = -1; }
    rl_enabled = 0;
}
