/**
 * Headless SM64 shared library for RL training.
 * No rendering, no sockets, no subprocesses.
 * Export: sm64h_init, sm64h_reset, sm64h_step, sm64h_get_state, sm64h_close
 */

#define HEADLESS 1

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#include "sm64.h"
#include "game/memory.h"
#include "audio/external.h"
#include "gfx/gfx_pc.h"
#include "gfx/gfx_stubs.h"
#include "audio/audio_api.h"
#include "audio/audio_null.h"
#include "game/game_init.h"
#include "game/level_update.h"
#include "game/area.h"
#include "game/mario.h"
#include "game/macro_special_objects.h"
#include "game/object_list_processor.h"
#include "game/interaction.h"
#include "object_constants.h"
#include "object_fields.h"
#include "engine/surface_collision.h"
#include "engine/math_util.h"
#include "configfile.h"
#include "level_table.h"

/* RL input variables - defined here since we don't link rl_server */
int8_t rl_stick_x;
int8_t rl_stick_y;
uint16_t rl_buttons;
int rl_has_input;

/* Reuse pc_main globals - we need these for the game to work */
OSMesg gMainReceivedMesg;
OSMesgQueue gSIEventMesgQueue;
s8 gResetTimer;
s8 gNmiResetBarsTimer;
s8 gDebugLevelSelect;
s8 gShowProfiler;
s8 gShowDebugText;

static struct AudioAPI *audio_api;
static struct GfxWindowManagerAPI *wm_api;
static struct GfxRenderingAPI *rendering_api;

extern void gfx_run(Gfx *commands);
extern void thread5_game_loop(void *arg);
extern void create_next_audio_buffer(s16 *samples, u32 num_samples);
extern void gfx_init(struct GfxWindowManagerAPI *wm_api, struct GfxRenderingAPI *rendering_api, const char *game_name, bool start_in_fullscreen);
extern void gfx_start_frame(void);
extern void gfx_end_frame(void);

void game_loop_one_iteration(void);

void dispatch_audio_sptask(UNUSED struct SPTask *spTask) {}
void set_vblank_handler(UNUSED s32 index, UNUSED struct VblankHandler *handler, UNUSED OSMesgQueue *queue, UNUSED OSMesg *msg) {}

static uint8_t inited = 0;

void exec_display_list(struct SPTask *spTask) {
    if (!inited) return;
    gfx_run((Gfx *)spTask->task.t.data_ptr);
}

#ifdef VERSION_EU
#define SAMPLES_HIGH 656
#define SAMPLES_LOW 640
#else
#define SAMPLES_HIGH 544
#define SAMPLES_LOW 528
#endif

#define PLAY_MODE_CHANGE_LEVEL 4
extern void set_play_mode(s16 playMode);
extern void initiate_warp(s16 destLevel, s16 destArea, s16 destWarpNode, s32 arg3);

static bool headless_key_down(UNUSED int scancode) { return false; }
static bool headless_key_up(UNUSED int scancode) { return false; }
static void headless_all_keys_up(void) {}

/* State struct returned to Python */
typedef struct SM64State SM64State;
struct SM64State {
    float pos[3];
    float vel[3];
    float face_angle;
    int32_t health;
    int16_t coins;
    int16_t stars;
    uint32_t action;
    int16_t level;
    uint8_t dead;
    int32_t nearest_coin_dist;   /* euclidean dist to closest INTERACT_COIN, 9999 if none */
    int32_t nearest_coin_angle;  /* relative yaw 0-255: 0=front, 64=right, 128=behind, 192=left */
};

void sm64h_get_state(SM64State *out);

static void headless_one_frame(void) {
    game_loop_one_iteration();
}

/* Boot: advance frames with START+A until level==9 (BoB) */
int sm64h_init(void) {
#ifdef USE_SYSTEM_MALLOC
    main_pool_init();
    gGfxAllocOnlyPool = alloc_only_pool_init();
#else
    static u64 pool[0x165000/8 / 4 * sizeof(void *)];
    main_pool_init(pool, pool + sizeof(pool) / sizeof(pool[0]));
#endif
    gEffectsMemoryPool = mem_pool_init(0x4000, MEMORY_POOL_LEFT);

    configfile_load("sm64config.txt");

    rendering_api = &gfx_headless_renderer_api;
    wm_api = &gfx_headless_wm_api;
    gfx_init(wm_api, rendering_api, "SM64 Headless", false);
    wm_api->set_keyboard_callbacks(headless_key_down, headless_key_up, headless_all_keys_up);
    audio_api = &audio_null;
    audio_init();
    sound_init();
    /* rl_server_init skipped - no sockets */

    thread5_game_loop(NULL);
    /* Force controller 0 connected for headless RL (no real hardware) */
    gControllerBits = 1;
    gControllers[0].controllerData = &gControllerPads[0];
    inited = 1;

    /* Advance frames with menu inputs until we reach BoB (level 9) */
    rl_has_input = 1;
    rl_stick_x = 0;
    rl_stick_y = 0;
    rl_buttons = 0;

    for (int frame = 0; frame < 10000; frame++) {
        if (gCurrLevelNum == LEVEL_BOB && gMarioState && gMarioState->health > 0) {
            rl_buttons = 0;
            set_play_mode(0); /* PLAY_MODE_NORMAL - ensure area_update_objects runs */
            /* Warmup: step 100 frames to let area transition to area 1 (macro objects) */
            for (int f = 0; f < 100; f++) {
                rl_buttons = 0;
                rl_stick_x = 0;
                rl_stick_y = 0;
                headless_one_frame();
            }
            return 0;
        }
        /* After intro (~150 frames), initiate warp to BoB if not there yet */
        if (frame == 150 && gCurrLevelNum != LEVEL_BOB) {
            gCurrSaveFileNum = 1;
            initiate_warp(LEVEL_BOB, 1, 0x0A, 0);
            set_play_mode(PLAY_MODE_CHANGE_LEVEL);
        }
        /* In menus: press START+A */
        if (frame % 15 < 3) {
            rl_buttons = START_BUTTON | A_BUTTON;
        } else {
            rl_buttons = 0;
        }
        headless_one_frame();
    }
    return -1; /* timeout */
}

/* BoB spawn: from level script MARIO_POS area 1. Yaw 135 = 0x6000 in 16-bit angle. */
#define BOB_SPAWN_X (-6558.0f)
#define BOB_SPAWN_Y (1000.0f)
#define BOB_SPAWN_Z (6464.0f)
#define BOB_SPAWN_YAW (0x6000)  /* 135 degrees */

static int reset_count = 0;

/* Reset: teleport by default; every 50 resets do full warp to refresh coins/enemies. */
int sm64h_reset(void) {
    reset_count++;

    /* Every 50 resets, do a full warp to refresh coins/enemies */
    if (reset_count % 50 == 0) {
        initiate_warp(LEVEL_CASTLE_GROUNDS, 1, 0x0A, 0);
        set_play_mode(PLAY_MODE_CHANGE_LEVEL);
        for (int f = 0; f < 150; f++) {
            rl_has_input = 1;
            rl_stick_x = rl_stick_y = 0;
            rl_buttons = 0;
            game_loop_one_iteration();
        }
        initiate_warp(LEVEL_BOB, 1, 0x0A, 0);
        set_play_mode(PLAY_MODE_CHANGE_LEVEL);
        for (int f = 0; f < 100; f++) {
            rl_has_input = 1;
            rl_stick_x = rl_stick_y = 0;
            rl_buttons = 0;
            game_loop_one_iteration();
            if (gCurrLevelNum == LEVEL_BOB && gMarioStates[0].health > 0x0100
                && gMarioStates[0].marioObj != NULL
                && gMarioStates[0].marioObj->activeFlags != 0) {
                return 0;
            }
        }
        /* If warp failed, fall through to teleport */
    }

    /* Fast teleport reset (crash-proof, instant) */
    struct MarioState *m = gMarioState;
    if (gCurrLevelNum != LEVEL_BOB || !m) {
        return -1;
    }

#if 0 /* DISABLED: macro respawn causes segfault - BoB may use different format */
    if (gCurrentArea != NULL && gCurrentArea->macroObjects != NULL) {
        s16 *macroObjList = gCurrentArea->macroObjects;
        while (*macroObjList != -1) {
            s32 presetID = (*macroObjList & 0x1FF) - 31;
            if (presetID < 0) break;
            macroObjList += 4;
            s16 params = *macroObjList++;
            if (((params >> 8) & RESPAWN_INFO_DONT_RESPAWN) == RESPAWN_INFO_DONT_RESPAWN) {
                *(macroObjList - 1) = (s16)(params & 0x00FF);
            }
        }
        spawn_macro_objects((s16) gCurrentArea->index, gCurrentArea->macroObjects);
    }
#endif

    /* Teleport Mario to spawn */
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

    /* Ensure gMarioObject is linked */
    if (gMarioObject != NULL) {
        m->marioObj = gMarioObject;
    }

    /* Sync marioObj: position, velocity, angles, hitbox, flags */
    if (m->marioObj) {
        struct Object *o = m->marioObj;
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

        /* Hitbox - required for coin/object interaction */
        o->hitboxRadius = 37.0f;
        o->hitboxHeight = 160.0f;
        o->hurtboxRadius = 0.0f;
        o->hurtboxHeight = 0.0f;
        o->oInteractType = 0;

        /* Active flags - avoid FAR_AWAY which may skip collision */
        o->activeFlags = ACTIVE_FLAG_ACTIVE;
    }

    /* Run 15 warmup frames to let bhv_mario_update establish proper interaction state */
    for (int f = 0; f < 15; f++) {
        rl_stick_x = 0;
        rl_stick_y = 0;
        rl_buttons = 0;
        rl_has_input = 1;
        headless_one_frame();
    }

    return 0;
}

/* Step: set inputs, run one frame, return state */
SM64State sm64h_step(int8_t stick_x, int8_t stick_y, uint16_t buttons) {
    SM64State out;
    rl_has_input = 1;
    rl_stick_x = stick_x;
    rl_stick_y = stick_y;
    rl_buttons = buttons;
    headless_one_frame();
    sm64h_get_state(&out);
    return out;
}

void sm64h_get_state(SM64State *out) {
    struct MarioState *m = gMarioState;
    memset(out, 0, sizeof(SM64State));
    if (!m) return;

    out->pos[0] = m->pos[0];
    out->pos[1] = m->pos[1];
    out->pos[2] = m->pos[2];
    out->vel[0] = m->vel[0];
    out->vel[1] = m->vel[1];
    out->vel[2] = m->vel[2];
    out->face_angle = (float)(m->faceAngle[1] * 360.0f / 65536.0f);
    out->health = m->health;
    out->coins = m->numCoins;
    out->stars = m->numStars;
    out->action = m->action;
    out->level = gCurrLevelNum;
    out->dead = (m->health < 0x100) ? 1 : 0;

    /* Nearest coin: dist + relative yaw for RL */
    out->nearest_coin_dist = 9999;
    out->nearest_coin_angle = 128; /* center when unknown */
    for (int i = 0; i < NUM_OBJ_LISTS; i++) {
        struct ObjectNode *list = &gObjectLists[i];
        struct ObjectNode *node = list->next;
        while (node != list) {
            struct Object *o = (struct Object *)node;
            node = node->next;
            if (!(o->oInteractType & INTERACT_COIN)) continue;
            if (o->activeFlags == 0) continue;
            float dx = o->oPosX - m->pos[0];
            float dz = o->oPosZ - m->pos[2];
            float d = sqrtf(dx * dx + dz * dz);
            if (d < (float)out->nearest_coin_dist) {
                out->nearest_coin_dist = (int32_t)d;
                /* relative yaw: 0=front, 64=right, 128=behind, 192=left */
                s32 angle_to_coin = atan2s(dz, dx);
                if (angle_to_coin < 0) angle_to_coin += 65536;
                s32 rel = angle_to_coin - (s32)m->faceAngle[1];
                while (rel < 0) rel += 65536;
                while (rel >= 65536) rel -= 65536;
                out->nearest_coin_angle = (int32_t)((rel * 255) / 65536);
            }
        }
    }
}

/* Diagnostic export */
void sm64h_debug(void) {
    extern s16 gCurrLevelNum;
    extern struct Area *gCurrentArea;
    extern struct MarioState gMarioStates[];
    extern struct Controller *gPlayer1Controller;
    extern u8 gControllerBits;
    extern u32 gGlobalTimer;

    struct MarioState *m = &gMarioStates[0];

    printf("=== SM64H DEBUG ===\n");
    printf("inited=%d gGlobalTimer=%u\n", inited, gGlobalTimer);
    printf("gCurrLevelNum=%d\n", gCurrLevelNum);
    printf("gCurrentArea=%p\n", (void*)gCurrentArea);
    printf("gControllerBits=%d\n", gControllerBits);
    printf("rl_has_input=%d rl_stick=(%d,%d) rl_buttons=0x%04X\n",
           rl_has_input, rl_stick_x, rl_stick_y, rl_buttons);
    printf("gPlayer1Controller=%p\n", (void*)gPlayer1Controller);
    if (gPlayer1Controller) {
        printf("  rawStick=(%d,%d) stickX=%.1f stickY=%.1f mag=%.1f\n",
               gPlayer1Controller->rawStickX, gPlayer1Controller->rawStickY,
               gPlayer1Controller->stickX, gPlayer1Controller->stickY,
               gPlayer1Controller->stickMag);
        printf("  buttonDown=0x%04X buttonPressed=0x%04X\n",
               gPlayer1Controller->buttonDown, gPlayer1Controller->buttonPressed);
        printf("  controllerData=%p\n", (void*)gPlayer1Controller->controllerData);
    }
    printf("marioState=%p\n", (void*)m);
    if (m) {
        printf("  pos=(%.1f,%.1f,%.1f)\n", m->pos[0], m->pos[1], m->pos[2]);
        printf("  vel=(%.1f,%.1f,%.1f) fwdVel=%.1f\n", m->vel[0], m->vel[1], m->vel[2], m->forwardVel);
        printf("  action=0x%08X flags=0x%08X\n", m->action, m->flags);
        printf("  health=0x%04X\n", m->health);
        printf("  controller=%p\n", (void*)m->controller);
        printf("  marioObj=%p\n", (void*)m->marioObj);
        printf("  floor=%p floorHeight=%.1f\n", (void*)m->floor, m->floorHeight);
        if (m->marioObj) {
            printf("  marioObj->activeFlags=0x%04X\n", m->marioObj->activeFlags);
        }
    }
    printf("==================\n");
    fflush(stdout);
}

/* Debug: count active objects by list */
#include "game/object_list_processor.h"

int sm64h_count_objects(void) {
    int count = 0;
    for (int i = 0; i < NUM_OBJ_LISTS; i++) {
        struct ObjectNode *list = &gObjectLists[i];
        struct ObjectNode *node = list->next;
        while (node != list) {
            count++;
            node = node->next;
        }
    }
    return count;
}

int sm64h_debug_area(void) {
    if (!gCurrentArea) { printf("gCurrentArea is NULL\n"); return -1; }
    printf("area index: %d\n", gCurrentArea->index);
    printf("macroObjects ptr: %p\n", (void*)gCurrentArea->macroObjects);
    printf("objectSpawnInfos ptr: %p\n", (void*)gCurrentArea->objectSpawnInfos);
    if (gCurrentArea->macroObjects) {
        printf("first macro value: %d\n", gCurrentArea->macroObjects[0]);
    } else {
        printf("macroObjects is NULL\n");
    }
    if (gCurrentArea->objectSpawnInfos) {
        printf("objectSpawnInfos exists\n");
    }
    return gCurrentArea->index;
}

int sm64h_debug_mario(void) {
    struct MarioState *m = gMarioState;
    if (!m) { printf("gMarioState is NULL\n"); return -1; }
    printf("pos: (%.0f, %.0f, %.0f)\n", m->pos[0], m->pos[1], m->pos[2]);
    printf("action: 0x%08X\n", m->action);
    printf("flags: 0x%04X\n", m->flags);
    printf("collidedObjInteractTypes: 0x%08X\n", m->collidedObjInteractTypes);
    printf("health: %d\n", m->health);
    if (m->marioObj) {
        printf("marioObj active: %d\n", m->marioObj->activeFlags);
        printf("marioObj collidedObjInteractTypes: 0x%08X\n", m->marioObj->collidedObjInteractTypes);
        printf("marioObj hitboxRadius: %.1f\n", m->marioObj->hitboxRadius);
        printf("marioObj hitboxHeight: %.1f\n", m->marioObj->hitboxHeight);
    } else {
        printf("marioObj is NULL\n");
    }
    return 0;
}

void sm64h_close(void) {
    inited = 0;
    /* Minimal cleanup - library unload will free memory */
}
