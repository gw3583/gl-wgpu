//! Buffer data reaching draws: re-specification and updates between draws of
//! one submission, the transient arena copies drawn from, and uploads of
//! static buffers. `stream_upload_bench` (ignored) measures the cost.

mod common;

use common::*;
use gl_wgpu_core::{gl, Context};

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];

const COLOR_VS: &str = "#version 300 es
in vec2 pos;
in vec4 col;
out vec4 v;
void main() { v = col; gl_Position = vec4(pos, 0.0, 1.0); }";
const COLOR_FS: &str = "#version 300 es
precision mediump float;
in vec4 v;
out vec4 color;
void main() { color = v; }";

/// Left and right half quads as triangle strips: vertices 0-3 and 4-7.
const HALVES: [f32; 16] = [
    -1.0, -1.0, 0.0, -1.0, -1.0, 1.0, 0.0, 1.0, //
    0.0, -1.0, 1.0, -1.0, 0.0, 1.0, 1.0, 1.0,
];

fn new_buffer(ctx: &mut Context, target: u32, bytes: &[u8], usage: u32) -> u32 {
    let mut b = [0];
    ctx.gen_buffers(1, &mut b);
    ctx.bind_buffer(target, b[0]);
    ctx.buffer_data(target, bytes.len() as isize, Some(bytes), usage);
    b[0]
}

/// Colours for both halves (4 bytes per vertex), padded to `size` bytes.
fn colors(left: [u8; 4], right: [u8; 4], size: usize) -> Vec<u8> {
    let mut v = [left.repeat(4), right.repeat(4)].concat();
    v.resize(size.max(32), 0);
    v
}

/// The colour program with positions from `HALVES` and colours (normalized
/// ubyte4) from a new buffer filled with `initial`. Returns that buffer,
/// left bound to `ARRAY_BUFFER`.
fn color_scene(ctx: &mut Context, initial: &[u8], usage: u32) -> u32 {
    glsl_program(ctx, COLOR_VS, COLOR_FS, &["pos", "col"]);
    let mut vao = [0];
    ctx.gen_vertex_arrays(1, &mut vao);
    ctx.bind_vertex_array(vao[0]);
    new_buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&HALVES), gl::STATIC_DRAW);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let c = new_buffer(ctx, gl::ARRAY_BUFFER, initial, usage);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 4, gl::UNSIGNED_BYTE, true, 0, 0);
    c
}

fn draw_left(ctx: &mut Context) {
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
}

fn draw_right(ctx: &mut Context) {
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 4, 4);
}

#[track_caller]
fn assert_halves(ctx: &mut Context, left: [u8; 4], right: [u8; 4]) {
    for y in 0..2 {
        assert_px(ctx, 1, y, left, 1);
        assert_px(ctx, 6, y, right, 1);
    }
}

const USAGES: [u32; 3] = [gl::STREAM_DRAW, gl::DYNAMIC_DRAW, gl::STATIC_DRAW];

#[test]
fn respecified_between_draws_of_one_submission() {
    for usage in USAGES {
        let mut h = Harness::es3(8, 2);
        let ctx = &mut h.ctx;
        color_scene(ctx, &colors(BLUE, BLUE, 32), usage);
        for round in 0..3 {
            let (a, b) = if round % 2 == 0 { (RED, GREEN) } else { (GREEN, RED) };
            ctx.buffer_data(gl::ARRAY_BUFFER, 32, Some(&colors(a, BLUE, 32)), usage);
            draw_left(ctx);
            // A different size, so the old copy cannot be reused in place.
            ctx.buffer_data(gl::ARRAY_BUFFER, 64, Some(&colors(BLUE, b, 64)), usage);
            draw_right(ctx);
            assert_halves(ctx, a, b);
        }
        h.finish();
    }
}

#[test]
fn sub_data_after_a_draw_of_the_same_submission() {
    for usage in USAGES {
        // Small buffers, and ones large enough for in-place GPU updates.
        for size in [32, 80 << 10] {
            let mut h = Harness::es3(8, 2);
            let ctx = &mut h.ctx;
            color_scene(ctx, &colors(RED, BLUE, size), usage);
            draw_left(ctx);
            ctx.buffer_sub_data(gl::ARRAY_BUFFER, 0, 32, &colors(BLUE, GREEN, 32));
            draw_right(ctx);
            assert_halves(ctx, RED, GREEN);
            ctx.buffer_sub_data(gl::ARRAY_BUFFER, 0, 16, &BLUE.repeat(4));
            draw_left(ctx);
            ctx.flush();
            ctx.buffer_sub_data(gl::ARRAY_BUFFER, 16, 16, &RED.repeat(4));
            draw_right(ctx);
            ctx.buffer_sub_data(gl::ARRAY_BUFFER, 0, 16, &GREEN.repeat(4));
            assert_halves(ctx, BLUE, RED);
            draw_left(ctx);
            assert_halves(ctx, GREEN, RED);
            h.finish();
        }
    }
}

#[test]
fn static_buffers_are_uploaded_once() {
    let mut h = Harness::es3(8, 2);
    let ctx = &mut h.ctx;
    color_scene(ctx, &colors(RED, GREEN, 32), gl::STATIC_DRAW);
    draw_left(ctx);
    ctx.flush();
    let before = ctx.upload_stats();
    for i in 0..60 {
        draw_left(ctx);
        draw_right(ctx);
        if i % 10 == 9 {
            ctx.flush();
        }
    }
    let after = ctx.upload_stats();
    assert_eq!(after.buffers_created, before.buffers_created);
    assert_eq!(after.stream_copies, before.stream_copies);
    // Only the arena (default uniform blocks), once per submission.
    assert!(after.queue_writes - before.queue_writes <= 6);
    assert_halves(ctx, RED, GREEN);
    h.finish();
}

#[test]
fn stream_buffer_specified_once_is_copied_once() {
    let mut h = Harness::es3(8, 2);
    let ctx = &mut h.ctx;
    color_scene(ctx, &colors(RED, GREEN, 32), gl::STREAM_DRAW);
    let before = ctx.upload_stats();
    for i in 0..60 {
        draw_left(ctx);
        draw_right(ctx);
        if i % 10 == 9 {
            ctx.flush();
        }
    }
    let after = ctx.upload_stats();
    assert_eq!(after.stream_copies - before.stream_copies, 1);
    assert!(after.buffers_created - before.buffers_created <= 1);
    assert_halves(ctx, RED, GREEN);
    h.finish();
}

#[test]
fn orphaned_stream_buffers_create_no_wgpu_buffers() {
    let mut h = Harness::es3(8, 2);
    let ctx = &mut h.ctx;
    color_scene(ctx, &colors(RED, GREEN, 32), gl::STREAM_DRAW);
    draw_left(ctx);
    ctx.flush();
    let before = ctx.upload_stats();
    for frame in 0..5 {
        for i in 0..100 {
            let c = if (i + frame) % 2 == 0 { RED } else { GREEN };
            ctx.buffer_data(gl::ARRAY_BUFFER, 32, Some(&colors(c, c, 32)), gl::STREAM_DRAW);
            draw_left(ctx);
        }
        ctx.buffer_data(gl::ARRAY_BUFFER, 32, Some(&colors(BLUE, GREEN, 32)), gl::STREAM_DRAW);
        draw_right(ctx);
        ctx.flush();
    }
    let after = ctx.upload_stats();
    assert_eq!(after.buffers_created, before.buffers_created);
    assert_eq!(after.stream_copies - before.stream_copies, 505);
    // One arena upload per submission.
    assert_eq!(after.queue_writes - before.queue_writes, 5);
    assert_halves(ctx, GREEN, GREEN);
    h.finish();
}

#[test]
fn arena_shrinks_after_a_burst() {
    let mut h = Harness::es3(8, 2);
    let ctx = &mut h.ctx;
    color_scene(ctx, &colors(RED, GREEN, 32), gl::STREAM_DRAW);
    let big = colors(GREEN, RED, 1 << 20);
    for _ in 0..16 {
        ctx.buffer_data(gl::ARRAY_BUFFER, big.len() as isize, Some(&big), gl::STREAM_DRAW);
        draw_left(ctx);
    }
    ctx.flush();
    let peak = ctx.upload_stats().arena_bytes;
    assert!(peak >= 16 << 20, "{peak}");
    for i in 0..200 {
        let c = if i % 2 == 0 { RED } else { BLUE };
        ctx.buffer_data(gl::ARRAY_BUFFER, 32, Some(&colors(c, c, 32)), gl::STREAM_DRAW);
        draw_right(ctx);
        ctx.flush();
    }
    let now = ctx.upload_stats().arena_bytes;
    assert!(now <= 8 << 20, "{now}");
    assert_halves(ctx, GREEN, BLUE);
    h.finish();
}

/// One draw whose attributes fill more than a chunk after a buffer write
/// submitted the batch in the middle of it: the chunk holding its first
/// attribute must not be recycled for the later ones.
#[test]
fn chunk_of_a_draw_in_progress_is_not_recycled() {
    const SIZE: usize = 900 << 10;
    let vs = "#version 300 es
in vec2 pos;
in vec4 c0, c1, c2, c3, c4, c5, c6, c7, c8, c9;
out vec4 v;
void main() {
    v = c0;
    vec4 rest = c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 + c9;
    gl_Position = vec4(pos + 0.0 * rest.xy, 0.0, 1.0);
}";
    let mut h = Harness::es3(8, 2);
    let ctx = &mut h.ctx;
    glsl_program(ctx, vs, COLOR_FS, &["pos", "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9"]);
    let mut vao = [0];
    ctx.gen_vertex_arrays(1, &mut vao);
    ctx.bind_vertex_array(vao[0]);
    new_buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&HALVES), gl::STATIC_DRAW);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let red = RED.repeat(SIZE / 4);
    let green = GREEN.repeat(SIZE / 4);
    let big = RED.repeat((1 << 20) + 4);
    let mut buffers = Vec::new();
    for i in 1..=10 {
        let (data, usage) = if i == 3 { (&big, gl::STATIC_DRAW) } else { (&red, gl::STREAM_DRAW) };
        buffers.push(new_buffer(ctx, gl::ARRAY_BUFFER, &data[..if i == 3 { data.len() } else { 32 }], usage));
        ctx.enable_vertex_attrib_array(i);
        ctx.vertex_attrib_pointer(i, 4, gl::UNSIGNED_BYTE, true, 0, 0);
    }
    draw_left(ctx);
    ctx.flush();
    draw_left(ctx);
    ctx.bind_buffer(gl::ARRAY_BUFFER, buffers[0]);
    for _ in 0..3 {
        ctx.buffer_data(gl::ARRAY_BUFFER, SIZE as isize, Some(&red), gl::STREAM_DRAW);
        draw_left(ctx);
    }
    for (i, &b) in buffers.iter().enumerate() {
        ctx.bind_buffer(gl::ARRAY_BUFFER, b);
        if i == 2 {
            ctx.buffer_sub_data(gl::ARRAY_BUFFER, 0, 16, &RED.repeat(4));
        } else {
            let data = if i == 0 { &green } else { &red };
            ctx.buffer_data(gl::ARRAY_BUFFER, SIZE as isize, Some(data), gl::STREAM_DRAW);
        }
    }
    let submits = ctx.submit_stats().submits;
    draw_left(ctx);
    assert_eq!(ctx.submit_stats().submits, submits + 1);
    assert_px(ctx, 1, 0, GREEN, 1);
    h.finish();
}

#[test]
fn element_buffer_respecified_between_draws() {
    for usage in USAGES {
        let mut h = Harness::es3(8, 2);
        let ctx = &mut h.ctx;
        color_scene(ctx, &colors(RED, GREEN, 32), gl::STATIC_DRAW);
        let idx = |first: u16| -> Vec<u8> { (first..first + 4).flat_map(|i| i.to_ne_bytes()).collect() };
        new_buffer(ctx, gl::ELEMENT_ARRAY_BUFFER, &[0u8; 8], usage);
        ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 8, Some(&idx(0)), usage);
        ctx.draw_elements(gl::TRIANGLE_STRIP, 4, gl::UNSIGNED_SHORT, 0);
        ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 8, Some(&idx(4)), usage);
        ctx.draw_elements(gl::TRIANGLE_STRIP, 4, gl::UNSIGNED_SHORT, 0);
        assert_halves(ctx, RED, GREEN);
        ctx.clear(gl::COLOR_BUFFER_BIT);
        // Draws at an offset, before and after an update there.
        let both: Vec<u8> = [idx(4), idx(0)].concat();
        ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 16, Some(&both), usage);
        ctx.draw_elements(gl::TRIANGLE_STRIP, 4, gl::UNSIGNED_SHORT, 8);
        ctx.buffer_sub_data(gl::ELEMENT_ARRAY_BUFFER, 8, 8, &idx(4));
        ctx.draw_elements(gl::TRIANGLE_STRIP, 4, gl::UNSIGNED_SHORT, 8);
        assert_halves(ctx, RED, GREEN);
        h.finish();
    }
}

#[test]
fn uniform_buffer_respecified_between_draws() {
    let mut h = Harness::es3(8, 2);
    let ctx = &mut h.ctx;
    let vs = "#version 300 es
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }";
    let fs = "#version 300 es
precision mediump float;
layout(std140) uniform Colors { vec4 c; };
out vec4 color;
void main() { color = c; }";
    let p = glsl_program(ctx, vs, fs, &["pos"]);
    let block = ctx.get_uniform_block_index(p, "Colors");
    ctx.uniform_block_binding(p, block, 0);
    new_buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&HALVES), gl::STATIC_DRAW);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let ubo = new_buffer(ctx, gl::UNIFORM_BUFFER, &f32_bytes(&[1.0, 0.0, 0.0, 1.0]), gl::STREAM_DRAW);
    ctx.bind_buffer_base(gl::UNIFORM_BUFFER, 0, ubo);
    draw_left(ctx);
    ctx.buffer_data(gl::UNIFORM_BUFFER, 16, Some(&f32_bytes(&[0.0, 1.0, 0.0, 1.0])), gl::STREAM_DRAW);
    draw_right(ctx);
    assert_halves(ctx, RED, GREEN);
    ctx.buffer_sub_data(gl::UNIFORM_BUFFER, 0, 16, &f32_bytes(&[0.0, 0.0, 1.0, 1.0]));
    draw_left(ctx);
    assert_halves(ctx, BLUE, GREEN);
    h.finish();
}

#[test]
fn pixel_pack_into_a_drawn_buffer() {
    let mut h = Harness::es3(8, 2);
    let ctx = &mut h.ctx;
    let c = color_scene(ctx, &colors(RED, GREEN, 32), gl::STREAM_DRAW);
    draw_left(ctx);
    draw_right(ctx);
    // Read four green pixels into the colour buffer's left half.
    ctx.bind_buffer(gl::PIXEL_PACK_BUFFER, c);
    ctx.read_pixels_at(4, 0, 4, 1, gl::RGBA, gl::UNSIGNED_BYTE, 0);
    ctx.bind_buffer(gl::PIXEL_PACK_BUFFER, 0);
    draw_left(ctx);
    assert_halves(ctx, GREEN, GREEN);
    h.finish();
}

#[test]
fn pixel_unpack_from_a_drawn_buffer() {
    let mut h = Harness::es3(8, 2);
    let ctx = &mut h.ctx;
    let c = color_scene(ctx, &colors(RED, GREEN, 32), gl::DYNAMIC_DRAW);
    draw_left(ctx);
    ctx.buffer_sub_data(gl::ARRAY_BUFFER, 0, 4, &BLUE);
    // Upload a texel from the buffer just changed, then draw with it.
    let mut t = [0];
    ctx.gen_textures(1, &mut t);
    ctx.bind_texture(gl::TEXTURE_2D, t[0]);
    ctx.bind_buffer(gl::PIXEL_UNPACK_BUFFER, c);
    ctx.tex_image_2d_at(gl::TEXTURE_2D, 0, gl::RGBA as i32, 1, 1, 0, gl::RGBA, gl::UNSIGNED_BYTE, 0);
    ctx.bind_buffer(gl::PIXEL_UNPACK_BUFFER, 0);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    let fs = "#version 300 es
precision mediump float;
uniform sampler2D t;
out vec4 color;
void main() { color = texture(t, vec2(0.5)); }";
    let vs = "#version 300 es
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }";
    glsl_program(ctx, vs, fs, &["pos"]);
    draw_right(ctx);
    assert_halves(ctx, RED, BLUE);
    h.finish();
}

#[test]
fn mapped_ranges_between_draws() {
    let mut h = Harness::es3(8, 2);
    let ctx = &mut h.ctx;
    color_scene(ctx, &colors(RED, BLUE, 32), gl::DYNAMIC_DRAW);
    draw_left(ctx);
    let write = |ctx: &mut Context, offset: isize, access: u32, bytes: &[u8]| {
        let p = ctx.map_buffer_range(gl::ARRAY_BUFFER, offset, bytes.len() as isize, access);
        assert!(!p.is_null());
        // SAFETY: the mapping covers `bytes.len()` bytes until unmapped.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
    };
    write(ctx, 16, gl::MAP_WRITE_BIT | gl::MAP_INVALIDATE_RANGE_BIT, &GREEN.repeat(4));
    assert!(ctx.unmap_buffer(gl::ARRAY_BUFFER));
    draw_right(ctx);
    assert_halves(ctx, RED, GREEN);
    // Only the flushed part of an explicitly flushed mapping is defined;
    // write the whole range and flush all of it in two pieces.
    write(ctx, 0, gl::MAP_WRITE_BIT | gl::MAP_FLUSH_EXPLICIT_BIT, &BLUE.repeat(4));
    ctx.flush_mapped_buffer_range(gl::ARRAY_BUFFER, 0, 8);
    ctx.flush_mapped_buffer_range(gl::ARRAY_BUFFER, 8, 8);
    assert!(ctx.unmap_buffer(gl::ARRAY_BUFFER));
    draw_left(ctx);
    assert_halves(ctx, BLUE, GREEN);
    // A read mapping changes nothing.
    let p = ctx.map_buffer_range(gl::ARRAY_BUFFER, 0, 32, gl::MAP_READ_BIT);
    // SAFETY: 32 mapped bytes.
    assert_eq!(unsafe { std::slice::from_raw_parts(p, 32) }, &colors(BLUE, GREEN, 32)[..]);
    assert!(ctx.unmap_buffer(gl::ARRAY_BUFFER));
    draw_right(ctx);
    assert_halves(ctx, BLUE, GREEN);
    // Invalidating the whole buffer.
    write(ctx, 0, gl::MAP_WRITE_BIT | gl::MAP_INVALIDATE_BUFFER_BIT, &colors(GREEN, RED, 32));
    assert!(ctx.unmap_buffer(gl::ARRAY_BUFFER));
    draw_left(ctx);
    draw_right(ctx);
    assert_halves(ctx, GREEN, RED);
    h.finish();
}

#[test]
fn copy_into_a_drawn_buffer() {
    let mut h = Harness::es3(8, 2);
    let ctx = &mut h.ctx;
    let c = color_scene(ctx, &colors(RED, BLUE, 32), gl::STATIC_DRAW);
    draw_left(ctx);
    let src = new_buffer(ctx, gl::COPY_READ_BUFFER, &colors(GREEN, GREEN, 32), gl::STATIC_DRAW);
    ctx.bind_buffer(gl::COPY_WRITE_BUFFER, c);
    ctx.copy_buffer_sub_data(gl::COPY_READ_BUFFER, gl::COPY_WRITE_BUFFER, 16, 16, 16);
    draw_right(ctx);
    assert_halves(ctx, RED, GREEN);
    // And the other way: a buffer drawn from is the copy source.
    ctx.bind_buffer(gl::COPY_READ_BUFFER, c);
    ctx.bind_buffer(gl::COPY_WRITE_BUFFER, src);
    ctx.copy_buffer_sub_data(gl::COPY_READ_BUFFER, gl::COPY_WRITE_BUFFER, 0, 16, 16);
    ctx.bind_buffer(gl::ARRAY_BUFFER, src);
    ctx.vertex_attrib_pointer(1, 4, gl::UNSIGNED_BYTE, true, 0, 0);
    draw_right(ctx);
    assert_halves(ctx, RED, RED);
    h.finish();
}

#[test]
fn transform_feedback_output_replaces_a_streamed_copy() {
    let mut h = Harness::es3(8, 2);
    let ctx = &mut h.ctx;
    let vs = "#version 300 es
in vec4 pos;
void main() { gl_Position = pos; }";
    let fs = "#version 300 es
precision mediump float;
out vec4 color;
void main() { color = vec4(0.0, 1.0, 0.0, 1.0); }";
    let draw = glsl_program(ctx, vs, fs, &["pos"]);
    let capture = ctx.create_program();
    for (ty, src) in [(gl::VERTEX_SHADER, vs), (gl::FRAGMENT_SHADER, fs)] {
        let s = ctx.create_shader(ty);
        ctx.shader_source(s, 1, &[src.as_bytes()]);
        ctx.compile_shader(s);
        ctx.attach_shader(capture, s);
    }
    ctx.bind_attrib_location(capture, 0, "pos");
    ctx.transform_feedback_varyings(capture, 1, &["gl_Position"], gl::INTERLEAVED_ATTRIBS);
    ctx.link_program(capture);
    assert_eq!(ctx.get_programiv(capture, gl::LINK_STATUS), Some(1));
    let quad = [
        -1.0, -1.0, 0.0, 1.0, 1.0, -1.0, 0.0, 1.0, -1.0, 1.0, 0.0, 1.0, //
        -1.0, 1.0, 0.0, 1.0, 1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0,
    ];
    let src = new_buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&quad), gl::STATIC_DRAW);
    // The capture buffer, first drawn from with degenerate positions.
    let out = new_buffer(ctx, gl::ARRAY_BUFFER, &[0u8; 96], gl::STREAM_DRAW);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 4, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLES, 0, 6);
    ctx.use_program(capture);
    ctx.bind_buffer(gl::ARRAY_BUFFER, src);
    ctx.vertex_attrib_pointer(0, 4, gl::FLOAT, false, 0, 0);
    ctx.bind_buffer_base(gl::TRANSFORM_FEEDBACK_BUFFER, 0, out);
    ctx.enable(gl::RASTERIZER_DISCARD);
    ctx.begin_transform_feedback(gl::TRIANGLES);
    ctx.draw_arrays(gl::TRIANGLES, 0, 6);
    ctx.end_transform_feedback();
    ctx.disable(gl::RASTERIZER_DISCARD);
    ctx.bind_buffer_base(gl::TRANSFORM_FEEDBACK_BUFFER, 0, 0);
    ctx.use_program(draw);
    ctx.bind_buffer(gl::ARRAY_BUFFER, out);
    ctx.vertex_attrib_pointer(0, 4, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLES, 0, 6);
    assert_halves(ctx, GREEN, GREEN);
    h.finish();
}

/// CPU time of the calling thread in seconds.
fn thread_cpu() -> f64 {
    let stat = std::fs::read_to_string("/proc/thread-self/stat").unwrap();
    let fields: Vec<&str> = stat[stat.rfind(')').unwrap() + 2..].split(' ').collect();
    let ticks: f64 = fields[11].parse::<f64>().unwrap() + fields[12].parse::<f64>().unwrap();
    ticks / 100.0
}

/// `cargo test --release -p gl-wgpu-core --test buffer_upload -- --ignored --nocapture`
/// with `BENCH_FRAMES`, `BENCH_DRAWS` (per frame), `BENCH_BYTES` (per
/// draw) and `BENCH_MODE` (`orphan`: `glBufferData` before each draw;
/// `subdata`: `glBufferSubData` of the whole buffer; `static`: no updates).
/// `GL_WGPU_NO_STREAM=1` draws from per-buffer wgpu buffers as before the
/// transient arena was used for buffer objects.
#[test]
#[ignore]
fn stream_upload_bench() {
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let frames = env("BENCH_FRAMES", 60);
    let draws = env("BENCH_DRAWS", 2000);
    let bytes = env("BENCH_BYTES", 4096) / 32 * 32;
    let mode = std::env::var("BENCH_MODE").unwrap_or_else(|_| "orphan".into());
    let mut h = Harness::es3(256, 256);
    let ctx = &mut h.ctx;
    let vs = "#version 300 es
in vec2 corner;
in vec4 rect;
in vec4 col;
out vec4 v;
void main() { v = col; gl_Position = vec4(rect.xy + corner * rect.zw, 0.0, 1.0); }";
    glsl_program(ctx, vs, COLOR_FS, &["corner", "rect", "col"]);
    let mut vao = [0];
    ctx.gen_vertex_arrays(1, &mut vao);
    ctx.bind_vertex_array(vao[0]);
    new_buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]), gl::STATIC_DRAW);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let instances = bytes / 32;
    let mut data = Vec::with_capacity(bytes);
    for i in 0..instances {
        let x = (i % 16) as f32 / 8.0 - 1.0;
        let y = (i / 16 % 16) as f32 / 8.0 - 1.0;
        data.extend(f32_bytes(&[x, y, 0.1, 0.1, 0.0, (i % 2) as f32, 0.5, 1.0]));
    }
    let usage = if mode == "static" { gl::STATIC_DRAW } else { gl::STREAM_DRAW };
    new_buffer(ctx, gl::ARRAY_BUFFER, &data, usage);
    for (loc, off) in [(1, 0), (2, 16)] {
        ctx.enable_vertex_attrib_array(loc);
        ctx.vertex_attrib_pointer(loc, 4, gl::FLOAT, false, 32, off);
        ctx.vertex_attrib_divisor(loc, 1);
    }
    let mut fences = std::collections::VecDeque::new();
    let mut times = Vec::new();
    let start_stats = ctx.upload_stats();
    let (mut wall, mut cpu, mut wait) = (0.0, 0.0, 0.0);
    for frame in 0..frames {
        let w0 = std::time::Instant::now();
        if fences.len() >= 2 {
            let f = fences.pop_front().unwrap();
            ctx.client_wait_sync(f, gl::SYNC_FLUSH_COMMANDS_BIT, u64::MAX);
            ctx.delete_sync(f);
        }
        let waited = w0.elapsed().as_secs_f64();
        let (t0, c0) = (std::time::Instant::now(), thread_cpu());
        ctx.clear(gl::COLOR_BUFFER_BIT);
        for d in 0..draws {
            data[4..8].copy_from_slice(&((frame * draws + d) as f32).to_ne_bytes());
            match mode.as_str() {
                "orphan" => ctx.buffer_data(gl::ARRAY_BUFFER, bytes as isize, Some(&data), gl::STREAM_DRAW),
                "subdata" => ctx.buffer_sub_data(gl::ARRAY_BUFFER, 0, bytes as isize, &data),
                _ => {}
            }
            ctx.draw_arrays_instanced(gl::TRIANGLE_STRIP, 0, 4, instances as i32);
        }
        fences.push_back(ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0));
        ctx.flush();
        let dt = t0.elapsed().as_secs_f64();
        // The first frames create pipelines and chunks.
        if frame >= 5 {
            wall += dt;
            cpu += thread_cpu() - c0;
            wait += waited;
            times.push(dt);
        }
    }
    ctx.finish();
    let s = ctx.upload_stats();
    let n = (frames - 5) as f64;
    let total = n * draws as f64;
    let per_frame = |a: u64, b: u64| (a - b) as f64 / frames as f64;
    println!(
        "mode {mode} stream {} adapter {}",
        std::env::var_os("GL_WGPU_NO_STREAM").is_none(),
        ctx.adapter_info()
    );
    println!("frames {frames} draws/frame {draws} bytes/draw {bytes}");
    println!(
        "wall {:.2} us/draw, thread cpu {:.2} us/draw, waiting for the GPU {:.2} ms/frame",
        wall / total * 1e6,
        cpu / total * 1e6,
        wait / n * 1e3
    );
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("frame cpu-side median {:.2} ms", times[times.len() / 2] * 1e3);
    println!(
        "per frame: wgpu buffers created {:.1}, queue writes {:.1} ({:.0} KiB), arena chunks created {:.2}, stream copies {:.1}",
        per_frame(s.buffers_created, start_stats.buffers_created),
        per_frame(s.queue_writes, start_stats.queue_writes),
        per_frame(s.queue_write_bytes, start_stats.queue_write_bytes) / 1024.0,
        per_frame(s.chunks_created, start_stats.chunks_created),
        per_frame(s.stream_copies, start_stats.stream_copies),
    );
    println!(
        "arena now {} KiB, peak {} KiB, submits {}",
        s.arena_bytes / 1024,
        s.arena_peak / 1024,
        s.submits - start_stats.submits
    );
    h.finish();
}
