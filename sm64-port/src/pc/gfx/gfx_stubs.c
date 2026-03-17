/**
 * Headless gfx/audio stubs - no-op implementations for RL training.
 * No rendering, no window, no audio output.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "macros.h"
#include "gfx_window_manager_api.h"
#include "gfx_rendering_api.h"

struct ShaderProgram;

/* Window manager stubs */
static void wm_init(UNUSED const char *game_name, UNUSED bool start_in_fullscreen) {}
static void wm_set_keyboard_callbacks(UNUSED bool (*on_key_down)(int), UNUSED bool (*on_key_up)(int), UNUSED void (*on_all_keys_up)(void)) {}
static void wm_set_fullscreen_changed_callback(UNUSED void (*cb)(bool)) {}
static void wm_set_fullscreen(UNUSED bool enable) {}
static void wm_main_loop(UNUSED void (*run_one_game_iter)(void)) {}
static void wm_get_dimensions(uint32_t *width, uint32_t *height) { *width = 320; *height = 240; }
static void wm_handle_events(void) {}
static bool wm_start_frame(void) { return true; }
static void wm_swap_buffers_begin(void) {}
static void wm_swap_buffers_end(void) {}  /* No sleep - max speed for headless */
static double wm_get_time(void) { return 0.0; }

/* Rendering API stubs */
static bool renderer_z_is_from_0_to_1(void) { return false; }
static void renderer_unload_shader(UNUSED struct ShaderProgram *old_prg) {}
static void renderer_load_shader(UNUSED struct ShaderProgram *new_prg) {}
static struct ShaderProgram *renderer_create_and_load_new_shader(UNUSED uint32_t shader_id) { return NULL; }
static struct ShaderProgram *renderer_lookup_shader(UNUSED uint32_t shader_id) { return NULL; }
static void renderer_shader_get_info(UNUSED struct ShaderProgram *prg, uint8_t *num_inputs, bool used_textures[2]) {
    *num_inputs = 0; used_textures[0] = false; used_textures[1] = false;
}
static uint32_t renderer_new_texture(void) { return 0; }
static void renderer_select_texture(UNUSED int tile, UNUSED uint32_t texture_id) {}
static void renderer_upload_texture(UNUSED const uint8_t *rgba32_buf, UNUSED int width, UNUSED int height) {}
static void renderer_set_sampler_parameters(UNUSED int sampler, UNUSED bool linear_filter, UNUSED uint32_t cms, UNUSED uint32_t cmt) {}
static void renderer_set_depth_test(UNUSED bool depth_test) {}
static void renderer_set_depth_mask(UNUSED bool z_upd) {}
static void renderer_set_zmode_decal(UNUSED bool zmode_decal) {}
static void renderer_set_viewport(UNUSED int x, UNUSED int y, UNUSED int width, UNUSED int height) {}
static void renderer_set_scissor(UNUSED int x, UNUSED int y, UNUSED int width, UNUSED int height) {}
static void renderer_set_use_alpha(UNUSED bool use_alpha) {}
static void renderer_draw_triangles(UNUSED float buf_vbo[], UNUSED size_t buf_vbo_len, UNUSED size_t buf_vbo_num_tris) {}
static void renderer_init(void) {}
static void renderer_on_resize(void) {}
static void renderer_start_frame(void) {}
static void renderer_end_frame(void) {}
static void renderer_finish_render(void) {}

struct GfxWindowManagerAPI gfx_headless_wm_api = {
    wm_init, wm_set_keyboard_callbacks, wm_set_fullscreen_changed_callback, wm_set_fullscreen,
    wm_main_loop, wm_get_dimensions, wm_handle_events, wm_start_frame,
    wm_swap_buffers_begin, wm_swap_buffers_end, wm_get_time
};

struct GfxRenderingAPI gfx_headless_renderer_api = {
    renderer_z_is_from_0_to_1, renderer_unload_shader, renderer_load_shader,
    renderer_create_and_load_new_shader, renderer_lookup_shader, renderer_shader_get_info,
    renderer_new_texture, renderer_select_texture, renderer_upload_texture,
    renderer_set_sampler_parameters, renderer_set_depth_test, renderer_set_depth_mask,
    renderer_set_zmode_decal, renderer_set_viewport, renderer_set_scissor,
    renderer_set_use_alpha, renderer_draw_triangles,
    renderer_init, renderer_on_resize, renderer_start_frame, renderer_end_frame, renderer_finish_render
};
