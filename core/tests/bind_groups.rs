//! Bind group reuse between draws: cached groups must follow GL objects
//! that are deleted, re-specified or resized, and per-draw uniform data.

mod common;

use common::*;
use gl_wgpu_core::{gl, Context};

const VS: &str = "
attribute vec4 a_position;
attribute vec2 a_uv;
varying vec2 v_uv;
void main() { v_uv = a_uv; gl_Position = a_position; }
";

const TEX_FS: &str = "precision mediump float;
uniform sampler2D u_tex;
uniform vec4 u_add;
varying vec2 v_uv;
void main() { gl_FragColor = texture2D(u_tex, v_uv) + u_add; }";

fn texture(ctx: &mut Context, w: i32, h: i32, texel: [u8; 4]) -> u32 {
    let mut t = [0];
    ctx.gen_textures(1, &mut t);
    upload(ctx, t[0], w, h, texel);
    t[0]
}

fn upload(ctx: &mut Context, t: u32, w: i32, h: i32, texel: [u8; 4]) {
    ctx.bind_texture(gl::TEXTURE_2D, t);
    let data = texel.repeat((w * h) as usize);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, w, h, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&data));
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
}

fn setup(ctx: &mut Context) -> u32 {
    let p = glsl_program(ctx, VS, TEX_FS, &["a_position", "a_uv"]);
    array_buffer(ctx, &QUAD);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 16, 0);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 2, gl::FLOAT, false, 16, 8);
    let tex = ctx.get_uniform_location(p, "u_tex");
    ctx.uniform_1i(tex, 0);
    p
}

fn draw(ctx: &mut Context) {
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
}

#[test]
fn repeated_draws_reuse_bind_groups() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    setup(ctx);
    texture(ctx, 1, 1, [255, 0, 0, 255]);
    draw(ctx);
    ctx.finish();
    let (created, hits, _) = ctx.bind_group_stats();
    for _ in 0..10 {
        draw(ctx);
    }
    ctx.finish();
    let (created2, hits2, _) = ctx.bind_group_stats();
    if std::env::var_os("GL_WGPU_NO_BIND_GROUP_CACHE").is_none() {
        assert_eq!(created2, created);
        assert_eq!(hits2 - hits, 10);
    }
    assert_px(ctx, 1, 1, [255, 0, 0, 255], 0);
    h.finish();
}

/// Draws that share a bind group but not their uniform values, recorded in
/// one batch.
#[test]
fn uniform_values_differ_between_cached_draws() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    let p = setup(ctx);
    texture(ctx, 1, 1, [0, 0, 0, 255]);
    let add = ctx.get_uniform_location(p, "u_add");
    ctx.enable(gl::SCISSOR_TEST);
    let colors = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]];
    for (i, c) in colors.iter().enumerate() {
        ctx.scissor(i as i32, 0, 1, 4);
        ctx.uniform_4f(add, c[0], c[1], c[2], c[3]);
        draw(ctx);
    }
    let expected = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 0, 255]];
    for (i, e) in expected.iter().enumerate() {
        assert_px(ctx, i as i32, 2, *e, 0);
    }
    h.finish();
}

/// `glTexImage2D` with a new size replaces the texture's storage under the
/// same name; the next draw must sample the new storage.
#[test]
fn texture_respecified_between_draws() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    setup(ctx);
    let t = texture(ctx, 1, 1, [255, 0, 0, 255]);
    draw(ctx);
    upload(ctx, t, 2, 2, [0, 255, 0, 255]);
    ctx.enable(gl::SCISSOR_TEST);
    ctx.scissor(2, 0, 2, 4);
    draw(ctx);
    assert_px(ctx, 0, 0, [255, 0, 0, 255], 0);
    assert_px(ctx, 3, 0, [0, 255, 0, 255], 0);
    // Same size: same storage, new contents.
    upload(ctx, t, 2, 2, [0, 0, 255, 255]);
    draw(ctx);
    assert_px(ctx, 3, 0, [0, 0, 255, 255], 0);
    // Different mip chain: a new view.
    upload(ctx, t, 1, 1, [255, 255, 255, 255]);
    draw(ctx);
    assert_px(ctx, 3, 0, [255, 255, 255, 255], 0);
    h.finish();
}

/// Deleted textures: draws stop sampling them, and the cached groups that
/// held them are released.
#[test]
fn texture_deleted_between_draws() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    setup(ctx);
    let t = texture(ctx, 64, 64, [255, 0, 0, 255]);
    draw(ctx);
    ctx.finish();
    assert_px(ctx, 1, 1, [255, 0, 0, 255], 0);
    ctx.delete_textures(1, &[t]);
    // The draw samples the incomplete texture now.
    draw(ctx);
    assert_px(ctx, 1, 1, [0, 0, 0, 255], 0);
    let t2 = texture(ctx, 64, 64, [0, 255, 0, 255]);
    draw(ctx);
    assert_px(ctx, 1, 1, [0, 255, 0, 255], 0);
    ctx.delete_textures(1, &[t2]);
    ctx.finish();
    if std::env::var_os("GL_WGPU_NO_BIND_GROUP_CACHE").is_none() {
        let (_, _, now) = ctx.bind_group_stats();
        // Only the incomplete texture's group is left.
        assert_eq!(now, 1, "groups of deleted textures are released");
    }
    h.finish();
}

/// Switching filters between draws changes the sampler, not the texture.
#[test]
fn sampler_state_changes_between_draws() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    setup(ctx);
    let texels: [u8; 16] = [0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255];
    let mut t = [0];
    ctx.gen_textures(1, &mut t);
    ctx.bind_texture(gl::TEXTURE_2D, t[0]);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, 2, 2, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&texels));
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_S, gl::CLAMP_TO_EDGE as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_T, gl::CLAMP_TO_EDGE as i32);
    draw(ctx);
    assert_px(ctx, 1, 1, [0, 0, 0, 255], 0);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::LINEAR as i32);
    draw(ctx);
    let p = pixel(ctx, 1, 1);
    assert!(p[0] > 32 && p[0] < 96, "linear filtering gives a mix, got {p:?}");
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
    draw(ctx);
    assert_px(ctx, 1, 1, [0, 0, 0, 255], 0);
    h.finish();
}

/// The texture is reallocated while a draw that used it is still pending
/// in the same batch, then used again.
#[test]
fn texture_reallocated_within_a_batch() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    setup(ctx);
    let t = texture(ctx, 4, 4, [255, 0, 0, 255]);
    ctx.enable(gl::SCISSOR_TEST);
    let colors = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 0, 255, 255]];
    for (i, c) in colors.iter().enumerate() {
        upload(ctx, t, 4 << i, 4, *c);
        ctx.scissor(i as i32, 0, 1, 4);
        draw(ctx);
    }
    for (i, c) in colors.iter().enumerate() {
        assert_px(ctx, i as i32, 0, *c, 0);
    }
    h.finish();
}

const UBO_VS: &str = "#version 300 es
in vec4 pos;
void main() { gl_Position = pos; }";

const UBO_FS: &str = "#version 300 es
precision mediump float;
layout(std140) uniform Colors { vec4 a; vec4 b; };
out vec4 color;
void main() { color = a + b; }";

fn ubo_data(ctx: &mut Context, size: usize, color: [f32; 4]) {
    let mut bytes = vec![0u8; size];
    let c = f32_bytes(&color);
    bytes[..16].copy_from_slice(&c);
    ctx.buffer_data(gl::UNIFORM_BUFFER, size as isize, Some(&bytes), gl::DYNAMIC_DRAW);
}

/// A uniform buffer re-specified with a new size between draws.
#[test]
fn uniform_buffer_resized_between_draws() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    let p = glsl_program(ctx, UBO_VS, UBO_FS, &["pos"]);
    let block = ctx.get_uniform_block_index(p, "Colors");
    ctx.uniform_block_binding(p, block, 1);
    array_buffer(ctx, &[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let mut b = [0];
    ctx.gen_buffers(1, &mut b);
    ctx.bind_buffer(gl::UNIFORM_BUFFER, b[0]);
    ubo_data(ctx, 32, [1.0, 0.0, 0.0, 1.0]);
    ctx.bind_buffer_base(gl::UNIFORM_BUFFER, 1, b[0]);
    ctx.enable(gl::SCISSOR_TEST);
    ctx.scissor(0, 0, 1, 4);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ubo_data(ctx, 4096, [0.0, 1.0, 0.0, 1.0]);
    ctx.scissor(1, 0, 1, 4);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.delete_buffers(1, &b);
    ctx.gen_buffers(1, &mut b);
    ctx.bind_buffer(gl::UNIFORM_BUFFER, b[0]);
    ubo_data(ctx, 64, [0.0, 0.0, 1.0, 1.0]);
    ctx.bind_buffer_base(gl::UNIFORM_BUFFER, 1, b[0]);
    ctx.scissor(2, 0, 1, 4);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 0, 0, [255, 0, 0, 255], 0);
    assert_px(ctx, 1, 0, [0, 255, 0, 255], 0);
    assert_px(ctx, 2, 0, [0, 0, 255, 255], 0);
    h.finish();
}

/// Scissored clears share one cached group and still clear to their own
/// colours.
#[test]
fn partial_clears_in_one_batch() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    ctx.enable(gl::SCISSOR_TEST);
    let colors = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]];
    for (i, c) in colors.iter().enumerate() {
        ctx.scissor(i as i32, 0, 1, 4);
        ctx.clear_color(c[0], c[1], c[2], c[3]);
        ctx.clear(gl::COLOR_BUFFER_BIT);
    }
    assert_px(ctx, 0, 0, [255, 0, 0, 255], 0);
    assert_px(ctx, 1, 0, [0, 255, 0, 255], 0);
    assert_px(ctx, 2, 0, [0, 0, 255, 255], 0);
    h.finish();
}

/// Not run by default: CPU time per draw for draws alternating among a few
/// programs and textures, and the bind groups they create. Run with
/// `cargo test --release -p gl-wgpu-core --test bind_groups -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_alternating_draws() {
    const FRAMES: usize = 200;
    const DRAWS: usize = 100;
    let mut h = Harness::new(256, 256);
    let ctx = &mut h.ctx;
    println!("adapter: {}", ctx.adapter_info());
    let fs2 = "precision mediump float;
        uniform sampler2D u_tex;
        uniform sampler2D u_mask;
        uniform vec4 u_add;
        varying vec2 v_uv;
        void main() { gl_FragColor = texture2D(u_tex, v_uv) * texture2D(u_mask, v_uv).a + u_add; }";
    let programs = [
        glsl_program(ctx, VS, TEX_FS, &["a_position", "a_uv"]),
        glsl_program(ctx, VS, fs2, &["a_position", "a_uv"]),
    ];
    for &p in &programs {
        ctx.use_program(p);
        let tex = ctx.get_uniform_location(p, "u_tex");
        ctx.uniform_1i(tex, 0);
        let mask = ctx.get_uniform_location(p, "u_mask");
        if mask >= 0 {
            ctx.uniform_1i(mask, 1);
        }
    }
    array_buffer(ctx, &QUAD);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 16, 0);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 2, gl::FLOAT, false, 16, 8);
    let textures: Vec<u32> = (0..4).map(|i| texture(ctx, 64, 64, [i * 60, 255 - i * 60, 0, 255])).collect();
    let mask = texture(ctx, 64, 64, [255, 255, 255, 255]);
    ctx.active_texture(gl::TEXTURE0 + 1);
    ctx.bind_texture(gl::TEXTURE_2D, mask);
    ctx.active_texture(gl::TEXTURE0);
    let adds: Vec<i32> = programs.iter().map(|&p| ctx.get_uniform_location(p, "u_add")).collect();
    let mut run = |ctx: &mut Context, frames: usize| {
        let start = std::time::Instant::now();
        for f in 0..frames {
            for d in 0..DRAWS {
                let pi = (d / 3) % 2;
                ctx.use_program(programs[pi]);
                ctx.bind_texture(gl::TEXTURE_2D, textures[(d + f) % 4]);
                ctx.uniform_4f(adds[pi], d as f32 / DRAWS as f32, 0.0, 0.0, 0.0);
                draw(ctx);
            }
            ctx.flush();
        }
        let elapsed = start.elapsed();
        ctx.finish();
        elapsed
    };
    run(ctx, 10);
    let (c0, h0, _) = ctx.bind_group_stats();
    let elapsed = run(ctx, FRAMES);
    let (c1, h1, cached) = ctx.bind_group_stats();
    let draws = (FRAMES * DRAWS) as f64;
    println!(
        "{} draws: {:.2} us/draw; bind groups created per frame {:.2}; hit rate {:.1}%; cached {}",
        FRAMES * DRAWS,
        elapsed.as_secs_f64() * 1e6 / draws,
        (c1 - c0) as f64 / FRAMES as f64,
        100.0 * (h1 - h0) as f64 / draws,
        cached
    );
    h.finish();
}
