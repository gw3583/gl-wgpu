//! Rendering tests on hand-built programs (WGSL plus reflection), so they do
//! not depend on the GLSL frontend.

mod common;

use common::*;
use gl_wgpu_core::{gl, FramebufferConfig};

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const BLACK: [u8; 4] = [0, 0, 0, 0];

#[test]
fn clear_and_read() {
    let mut h = Harness::new(8, 8);
    let ctx = &mut h.ctx;
    ctx.clear_color(1.0, 0.0, 0.0, 1.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    let all = read_all(ctx, 8, 8);
    assert!(all.chunks(4).all(|p| p == RED));
    ctx.clear_color(0.0, 1.0, 0.0, 1.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    assert_px(ctx, 7, 7, GREEN, 0);
    h.finish();
}

#[test]
fn scissored_and_masked_clears() {
    let mut h = Harness::new(8, 8);
    let ctx = &mut h.ctx;
    ctx.clear_color(1.0, 0.0, 0.0, 1.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.enable(gl::SCISSOR_TEST);
    ctx.scissor(0, 0, 4, 2);
    ctx.clear_color(0.0, 0.0, 1.0, 1.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.disable(gl::SCISSOR_TEST);
    assert_px(ctx, 0, 0, BLUE, 0);
    assert_px(ctx, 3, 1, BLUE, 0);
    assert_px(ctx, 4, 1, RED, 0);
    assert_px(ctx, 0, 2, RED, 0);
    ctx.color_mask(false, true, false, false);
    ctx.clear_color(1.0, 1.0, 1.0, 0.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.color_mask(true, true, true, true);
    assert_px(ctx, 0, 0, [0, 255, 255, 255], 0);
    assert_px(ctx, 7, 7, [255, 255, 0, 255], 0);
    h.finish();
}

/// GL window row 0 is the bottom row: a triangle in the lower-left half of
/// clip space covers pixel (0, 0) as read by glReadPixels.
#[test]
fn orientation_and_front_face() {
    let mut h = Harness::new(16, 16);
    let ctx = &mut h.ctx;
    solid_program(ctx);
    let loc = ctx.get_uniform_location(1, "u_color");
    assert_eq!(loc, 0);
    ctx.uniform_4f(loc, 0.0, 1.0, 0.0, 1.0);
    let ccw_lower_left = [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0];
    array_buffer(ctx, &ccw_lower_left);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.enable(gl::CULL_FACE);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    assert_px(ctx, 1, 1, GREEN, 0);
    assert_px(ctx, 14, 14, BLACK, 0);
    ctx.front_face(gl::CW);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    assert_px(ctx, 1, 1, BLACK, 0);
    ctx.cull_face(gl::FRONT);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    assert_px(ctx, 1, 1, GREEN, 0);
    h.finish();
}

#[test]
fn viewport_origin_is_bottom_left() {
    let mut h = Harness::new(16, 16);
    let ctx = &mut h.ctx;
    solid_program(ctx);
    ctx.uniform_4f(0, 1.0, 0.0, 0.0, 1.0);
    draw_quad(ctx);
    ctx.uniform_4f(0, 0.0, 0.0, 1.0, 1.0);
    ctx.viewport(0, 0, 8, 4);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 0, 0, BLUE, 0);
    assert_px(ctx, 7, 3, BLUE, 0);
    assert_px(ctx, 8, 0, RED, 0);
    assert_px(ctx, 0, 4, RED, 0);
    ctx.viewport(0, 0, 16, 16);
    ctx.enable(gl::SCISSOR_TEST);
    ctx.scissor(12, 10, 2, 3);
    ctx.uniform_4f(0, 0.0, 1.0, 0.0, 1.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 12, 10, GREEN, 0);
    assert_px(ctx, 13, 12, GREEN, 0);
    assert_px(ctx, 13, 13, RED, 0);
    assert_px(ctx, 11, 10, RED, 0);
    h.finish();
}

#[test]
fn uniform_changes_between_draws() {
    let mut h = Harness::new(16, 16);
    let ctx = &mut h.ctx;
    solid_program(ctx);
    let left = [-1.0, -1.0, 0.0, -1.0, -1.0, 1.0, 0.0, 1.0];
    let right = [0.0, -1.0, 1.0, -1.0, 0.0, 1.0, 1.0, 1.0];
    let mut quad = left.to_vec();
    quad.extend_from_slice(&right);
    array_buffer(ctx, &quad);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.uniform_4f(0, 1.0, 0.0, 0.0, 1.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.uniform_4f(0, 0.0, 0.0, 1.0, 1.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 4, 4);
    assert_px(ctx, 2, 8, RED, 0);
    assert_px(ctx, 13, 8, BLUE, 0);
    assert_eq!(ctx.get_uniformfv(1, 0), vec![0.0, 0.0, 1.0, 1.0]);
    h.finish();
}

#[test]
fn buffer_sub_data_between_draws() {
    let mut h = Harness::new(16, 16);
    let ctx = &mut h.ctx;
    color_program(ctx);
    let tri: Vec<f32> = vec![
        -1.0, -1.0, 1.0, 0.0, 0.0, 1.0, //
        1.0, -1.0, 1.0, 0.0, 0.0, 1.0, //
        -1.0, 1.0, 1.0, 0.0, 0.0, 1.0,
    ];
    array_buffer(ctx, &tri);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 24, 0);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 4, gl::FLOAT, false, 24, 8);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    let moved: Vec<f32> = vec![
        1.0, 1.0, 0.0, 0.0, 1.0, 1.0, //
        -1.0, 1.0, 0.0, 0.0, 1.0, 1.0, //
        1.0, -1.0, 0.0, 0.0, 1.0, 1.0,
    ];
    let bytes = f32_bytes(&moved);
    ctx.buffer_sub_data(gl::ARRAY_BUFFER, 0, bytes.len() as isize, &bytes);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    assert_px(ctx, 1, 1, RED, 0);
    assert_px(ctx, 14, 14, BLUE, 0);
    h.finish();
}

#[test]
fn blending_and_constant_alpha() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    solid_program(ctx);
    ctx.clear_color(0.0, 0.0, 1.0, 1.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.enable(gl::BLEND);
    ctx.blend_func(gl::SRC_ALPHA, gl::ONE_MINUS_SRC_ALPHA);
    ctx.uniform_4f(0, 1.0, 0.0, 0.0, 0.5);
    draw_quad(ctx);
    assert_px(ctx, 1, 1, [128, 0, 127, 191], 1);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.blend_color(0.0, 0.0, 0.0, 0.25);
    ctx.blend_func(gl::CONSTANT_ALPHA, gl::ONE_MINUS_CONSTANT_ALPHA);
    ctx.uniform_4f(0, 1.0, 0.0, 0.0, 1.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, [64, 0, 191, 255], 1);
    ctx.blend_equation(gl::FUNC_REVERSE_SUBTRACT);
    ctx.blend_func(gl::ONE, gl::ONE);
    ctx.uniform_4f(0, 0.0, 0.0, 0.5, 0.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, [64, 0, 63, 255], 1);
    h.finish();
}

#[test]
fn depth_test_and_range() {
    let mut h = Harness::new(8, 8);
    let ctx = &mut h.ctx;
    solid_program(ctx);
    ctx.enable(gl::DEPTH_TEST);
    ctx.clear_depthf(1.0);
    ctx.clear(gl::COLOR_BUFFER_BIT | gl::DEPTH_BUFFER_BIT);
    let near = [-1.0, -1.0, -0.5, 1.0, 1.0, -1.0, -0.5, 1.0, -1.0, 1.0, -0.5, 1.0, 1.0, 1.0, -0.5, 1.0];
    let far = [-1.0, -1.0, 0.5, 1.0, 1.0, -1.0, 0.5, 1.0, -1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 0.5, 1.0];
    let mut both = near.to_vec();
    both.extend_from_slice(&far);
    array_buffer(ctx, &both);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 4, gl::FLOAT, false, 0, 0);
    ctx.uniform_4f(0, 1.0, 0.0, 0.0, 1.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.uniform_4f(0, 0.0, 1.0, 0.0, 1.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 4, 4);
    assert_px(ctx, 3, 3, RED, 0);
    ctx.depth_func(gl::GREATER);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 4, 4);
    assert_px(ctx, 3, 3, GREEN, 0);
    // z = 0.5 maps to window depth 0.75 with the default range and to 0.375
    // with [0, 0.5]; the stored depth 0.75 (from the far quad) passes LESS.
    ctx.clear(gl::DEPTH_BUFFER_BIT);
    ctx.depth_func(gl::LESS);
    ctx.uniform_4f(0, 0.0, 0.0, 1.0, 1.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 4, 4);
    ctx.depth_rangef(0.0, 0.5);
    ctx.uniform_4f(0, 1.0, 1.0, 1.0, 1.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 4, 4);
    assert_px(ctx, 3, 3, [255, 255, 255, 255], 0);
    h.finish();
}

#[test]
fn stencil_test() {
    let mut h = Harness::new(8, 8);
    let ctx = &mut h.ctx;
    solid_program(ctx);
    ctx.clear_stencil(0);
    ctx.clear(gl::COLOR_BUFFER_BIT | gl::STENCIL_BUFFER_BIT);
    ctx.enable(gl::STENCIL_TEST);
    ctx.stencil_func(gl::ALWAYS, 1, 0xff);
    ctx.stencil_op(gl::KEEP, gl::KEEP, gl::REPLACE);
    ctx.color_mask(false, false, false, false);
    let lower = [-1.0, -1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 0.0];
    array_buffer(ctx, &lower);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.color_mask(true, true, true, true);
    ctx.stencil_func(gl::EQUAL, 1, 0xff);
    ctx.stencil_op(gl::KEEP, gl::KEEP, gl::KEEP);
    ctx.uniform_4f(0, 0.0, 1.0, 0.0, 1.0);
    draw_quad(ctx);
    assert_px(ctx, 3, 1, GREEN, 0);
    assert_px(ctx, 3, 6, BLACK, 0);
    // Partial stencil clear through the write mask, then test against it.
    ctx.stencil_mask(0x02);
    ctx.clear_stencil(0xff);
    ctx.clear(gl::STENCIL_BUFFER_BIT);
    ctx.stencil_mask(0xff);
    ctx.stencil_func(gl::EQUAL, 3, 0xff);
    ctx.uniform_4f(0, 0.0, 0.0, 1.0, 1.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 3, 1, BLUE, 0);
    assert_px(ctx, 3, 6, BLACK, 0);
    h.finish();
}

#[test]
fn rgb_default_framebuffer_keeps_alpha_one() {
    let mut config = FramebufferConfig::rgba8(4, 4);
    config.alpha_bits = 0;
    let mut h = Harness::with_config(config);
    let ctx = &mut h.ctx;
    assert_eq!(ctx.get_integerv(gl::ALPHA_BITS), vec![0]);
    assert_px(ctx, 0, 0, [0, 0, 0, 255], 0);
    ctx.clear_color(0.5, 0.0, 0.0, 0.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    assert_px(ctx, 0, 0, [128, 0, 0, 255], 0);
    solid_program(ctx);
    ctx.uniform_4f(0, 0.0, 1.0, 0.0, 0.0);
    draw_quad(ctx);
    assert_px(ctx, 0, 0, [0, 255, 0, 255], 0);
    h.finish();
}

#[test]
fn separate_stencil_reference_and_masks() {
    let mut h = Harness::new(8, 8);
    let ctx = &mut h.ctx;
    solid_program(ctx);
    ctx.clear_stencil(0);
    ctx.clear(gl::COLOR_BUFFER_BIT | gl::STENCIL_BUFFER_BIT);
    ctx.enable(gl::STENCIL_TEST);
    ctx.stencil_func_separate(gl::FRONT, gl::ALWAYS, 1, 0xff);
    ctx.stencil_func_separate(gl::BACK, gl::ALWAYS, 3, 0xff);
    ctx.stencil_op(gl::KEEP, gl::KEEP, gl::REPLACE);
    ctx.stencil_mask_separate(gl::BACK, 0x02);
    ctx.color_mask(false, false, false, false);
    // A front-facing triangle on the left and a back-facing one on the right.
    let tris = [-1.0, -1.0, 0.0, -1.0, -1.0, 1.0, 0.0, -1.0, 0.0, 1.0, 1.0, -1.0];
    array_buffer(ctx, &tris);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLES, 0, 6);
    ctx.color_mask(true, true, true, true);
    ctx.stencil_mask(0xff);
    ctx.stencil_op(gl::KEEP, gl::KEEP, gl::KEEP);
    // Back faces compare against 2 through a read mask that ignores bit 0.
    ctx.stencil_func_separate(gl::FRONT, gl::EQUAL, 1, 0xff);
    ctx.stencil_func_separate(gl::BACK, gl::EQUAL, 3, 0xfe);
    ctx.uniform_4f(0, 0.0, 1.0, 0.0, 1.0);
    ctx.draw_arrays(gl::TRIANGLES, 0, 6);
    assert_px(ctx, 1, 1, GREEN, 0);
    assert_px(ctx, 5, 1, GREEN, 0);
    assert_px(ctx, 7, 7, BLACK, 0);
    h.finish();
}

#[test]
fn mixed_constant_color_and_alpha_blending() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    solid_program(ctx);
    ctx.clear_color(0.5, 0.5, 0.5, 0.5);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.enable(gl::BLEND);
    ctx.blend_func(gl::CONSTANT_COLOR, gl::CONSTANT_ALPHA);
    ctx.blend_color(1.0, 0.5, 0.0, 0.5);
    ctx.uniform_4f(0, 0.4, 0.4, 0.4, 1.0);
    draw_quad(ctx);
    assert_px(ctx, 1, 1, [166, 115, 64, 192], 1);
    // Alpha slots: CONSTANT_COLOR and CONSTANT_ALPHA both give the constant alpha.
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.blend_func_separate(gl::CONSTANT_ALPHA, gl::ZERO, gl::CONSTANT_COLOR, gl::ZERO);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, [51, 51, 51, 128], 1);
    h.finish();
}

#[test]
fn long_draw_sequences_are_batched() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    solid_program(ctx);
    ctx.clear(gl::COLOR_BUFFER_BIT | gl::STENCIL_BUFFER_BIT);
    ctx.enable(gl::STENCIL_TEST);
    ctx.stencil_func(gl::ALWAYS, 0, 0xff);
    ctx.stencil_op(gl::KEEP, gl::KEEP, gl::INCR_WRAP);
    ctx.color_mask(false, false, false, false);
    draw_quad(ctx);
    for _ in 1..4100 {
        ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    }
    ctx.color_mask(true, true, true, true);
    ctx.stencil_func(gl::EQUAL, 4100 % 256, 0xff);
    ctx.stencil_op(gl::KEEP, gl::KEEP, gl::KEEP);
    ctx.uniform_4f(0, 0.0, 1.0, 0.0, 1.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, GREEN, 0);
    h.finish();
}
