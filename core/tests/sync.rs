//! Fence sync objects, and how many queue submissions and device polls a
//! frame costs.

mod common;

use std::time::{Duration, Instant};

use common::*;
use gl_wgpu_core::{gl, Context};

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];

/// A 1x1 nearest-filtered texture holding `color`, left bound.
fn texture_1x1(ctx: &mut Context, color: [u8; 4]) -> u32 {
    let mut t = [0];
    ctx.gen_textures(1, &mut t);
    ctx.bind_texture(gl::TEXTURE_2D, t[0]);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, 1, 1, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&color));
    t[0]
}

fn upload(ctx: &mut Context, color: [u8; 4]) {
    ctx.tex_sub_image_2d(gl::TEXTURE_2D, 0, 0, 0, 1, 1, gl::RGBA, gl::UNSIGNED_BYTE, &color);
}

/// A textured program with the full-viewport quad bound, ready for
/// `draw_arrays(TRIANGLE_STRIP, 0, 4)`.
fn textured_quad(ctx: &mut Context) {
    texture_program(ctx);
    array_buffer(ctx, &QUAD);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 16, 0);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 2, gl::FLOAT, false, 16, 8);
}

fn draw(ctx: &mut Context) {
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
}

/// Calls `f` until it returns true, failing after a few seconds.
fn eventually(ctx: &mut Context, mut f: impl FnMut(&mut Context) -> bool) {
    let start = Instant::now();
    while !f(ctx) {
        assert!(start.elapsed() < Duration::from_secs(10), "fence never signalled");
        std::thread::yield_now();
    }
}

fn status(ctx: &mut Context, sync: u64) -> u32 {
    ctx.get_synciv(sync, gl::SYNC_STATUS).unwrap()[0] as u32
}

/// Uploads, a fence, draws and a buffer swap: one submission and no polls.
#[test]
fn frame_with_upload_fence_and_swap_submits_once() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    textured_quad(ctx);
    texture_1x1(ctx, RED);
    let mut syncs = Vec::new();
    for (frame, color) in [RED, GREEN, BLUE, GREEN].into_iter().enumerate() {
        let before = ctx.submit_stats();
        upload(ctx, color);
        syncs.push(ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0));
        ctx.clear_color(0.0, 0.0, 0.0, 1.0);
        ctx.clear(gl::COLOR_BUFFER_BIT);
        draw(ctx);
        draw(ctx);
        ctx.swap_buffers();
        let after = ctx.submit_stats();
        assert_eq!(after.submits - before.submits, 1, "submits in frame {frame}");
        assert_eq!(after.polls - before.polls, 0, "polls in frame {frame}");
    }
    let front = ctx.read_front_buffer();
    assert_eq!(&front[..4], &GREEN);
    // Everything has finished, so the fences report it without asking the
    // device.
    let before = ctx.submit_stats();
    for &s in &syncs {
        assert_eq!(ctx.client_wait_sync(s, 0, 0), gl::ALREADY_SIGNALED);
        assert_eq!(status(ctx, s), gl::SIGNALED);
    }
    let after = ctx.submit_stats();
    assert_eq!((after.submits, after.polls), (before.submits, before.polls));
    for s in syncs {
        ctx.delete_sync(s);
    }
    h.finish();
}

#[test]
fn fence_status_transitions() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    textured_quad(ctx);
    texture_1x1(ctx, RED);
    ctx.finish();

    // Nothing recorded since the last finished submission: signalled at once.
    let before = ctx.submit_stats();
    let idle = ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0);
    assert_eq!(status(ctx, idle), gl::SIGNALED);
    assert_eq!(ctx.submit_stats().submits, before.submits);
    assert_eq!(ctx.submit_stats().polls, before.polls);

    // Creating a fence does not submit; querying its status does.
    draw(ctx);
    let s = ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0);
    assert_eq!(ctx.get_synciv(s, gl::OBJECT_TYPE), Some(vec![gl::SYNC_FENCE as i32]));
    assert_eq!(ctx.get_synciv(s, gl::SYNC_CONDITION), Some(vec![gl::SYNC_GPU_COMMANDS_COMPLETE as i32]));
    assert_eq!(ctx.get_synciv(s, gl::SYNC_FLAGS), Some(vec![0]));
    assert_eq!(ctx.submit_stats().submits, before.submits);
    let first = status(ctx, s);
    assert!(first == gl::SIGNALED || first == gl::UNSIGNALED);
    assert_eq!(ctx.submit_stats().submits, before.submits + 1);
    // A client that only polls the status sees it signalled eventually.
    eventually(ctx, |ctx| status(ctx, s) == gl::SIGNALED);
    assert_eq!(ctx.submit_stats().submits, before.submits + 1);

    // A later fence covers what was recorded after the earlier one.
    draw(ctx);
    let a = ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0);
    draw(ctx);
    let b = ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0);
    ctx.finish();
    let polls = ctx.submit_stats().polls;
    assert_eq!(status(ctx, a), gl::SIGNALED);
    assert_eq!(status(ctx, b), gl::SIGNALED);
    assert_eq!(ctx.submit_stats().polls, polls);

    // A fence after an upload alone covers the upload.
    upload(ctx, GREEN);
    let u = ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0);
    let submits = ctx.submit_stats().submits;
    assert_eq!(ctx.client_wait_sync(u, gl::SYNC_FLUSH_COMMANDS_BIT, u64::MAX), gl::CONDITION_SATISFIED);
    assert_eq!(ctx.submit_stats().submits, submits + 1);

    for sync in [idle, s, a, b, u] {
        ctx.delete_sync(sync);
    }
    h.finish();
}

#[test]
fn client_wait_sync_timeouts_and_flush() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    textured_quad(ctx);
    texture_1x1(ctx, RED);
    ctx.finish();

    // Timeout 0 without the flush bit still submits an unsubmitted fence,
    // so a polling loop ends.
    draw(ctx);
    let a = ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0);
    let submits = ctx.submit_stats().submits;
    let r = ctx.client_wait_sync(a, 0, 0);
    assert!(r == gl::TIMEOUT_EXPIRED || r == gl::ALREADY_SIGNALED, "{r:#x}");
    assert_eq!(ctx.submit_stats().submits, submits + 1);
    eventually(ctx, |ctx| ctx.client_wait_sync(a, 0, 0) == gl::ALREADY_SIGNALED);
    assert_eq!(ctx.submit_stats().submits, submits + 1);

    // The flush bit with timeout 0 submits.
    draw(ctx);
    let b = ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0);
    let submits = ctx.submit_stats().submits;
    let r = ctx.client_wait_sync(b, gl::SYNC_FLUSH_COMMANDS_BIT, 0);
    assert!(r == gl::TIMEOUT_EXPIRED || r == gl::ALREADY_SIGNALED, "{r:#x}");
    assert_eq!(ctx.submit_stats().submits, submits + 1);

    // A non-zero timeout submits and waits.
    draw(ctx);
    let c = ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0);
    let before = ctx.submit_stats();
    assert_eq!(ctx.client_wait_sync(c, 0, 5_000_000_000), gl::CONDITION_SATISFIED);
    let after = ctx.submit_stats();
    assert_eq!(after.submits, before.submits + 1);
    assert_eq!(after.waits, before.waits + 1);
    // Known to be finished now: no further polls.
    assert_eq!(ctx.client_wait_sync(c, 0, 0), gl::ALREADY_SIGNALED);
    assert_eq!(ctx.client_wait_sync(c, gl::SYNC_FLUSH_COMMANDS_BIT, 1000), gl::ALREADY_SIGNALED);
    assert_eq!(ctx.client_wait_sync(b, 0, 1000), gl::ALREADY_SIGNALED);
    assert_eq!(ctx.submit_stats().polls, after.polls);

    // A fence after glFlush is not submitted again by a wait.
    draw(ctx);
    let d = ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0);
    ctx.flush();
    let submits = ctx.submit_stats().submits;
    let r = ctx.client_wait_sync(d, gl::SYNC_FLUSH_COMMANDS_BIT, u64::MAX);
    assert!(r == gl::CONDITION_SATISFIED || r == gl::ALREADY_SIGNALED, "{r:#x}");
    assert_eq!(ctx.submit_stats().submits, submits);

    assert_eq!(ctx.client_wait_sync(d, 0x2, 0), gl::WAIT_FAILED);
    assert_eq!(ctx.get_error(), gl::INVALID_VALUE);
    assert_eq!(ctx.client_wait_sync(12345, 0, 0), gl::WAIT_FAILED);
    assert_eq!(ctx.get_error(), gl::INVALID_VALUE);
    for sync in [a, b, c, d] {
        ctx.delete_sync(sync);
    }
    h.finish();
}

#[test]
fn delete_unsignalled_fence() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    textured_quad(ctx);
    texture_1x1(ctx, GREEN);
    draw(ctx);
    let submits = ctx.submit_stats().submits;
    let s = ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0);
    ctx.delete_sync(s);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    assert!(!ctx.is_sync(s));
    assert_eq!(ctx.submit_stats().submits, submits);
    assert_eq!(ctx.client_wait_sync(s, 0, 0), gl::WAIT_FAILED);
    assert_eq!(ctx.get_error(), gl::INVALID_VALUE);
    assert_eq!(ctx.get_synciv(s, gl::SYNC_STATUS), None);
    assert_eq!(ctx.get_error(), gl::INVALID_VALUE);
    ctx.delete_sync(s);
    assert_eq!(ctx.get_error(), gl::INVALID_VALUE);
    ctx.delete_sync(0);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    assert_px(ctx, 1, 1, GREEN, 0);
    h.finish();
}

/// A draw recorded before an upload samples the old contents, one recorded
/// after it the new ones, with nothing flushed in between.
#[test]
fn upload_after_draw_keeps_order() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    textured_quad(ctx);
    texture_1x1(ctx, RED);
    ctx.finish();
    ctx.viewport(0, 0, 2, 4);
    draw(ctx);
    let s = ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0);
    upload(ctx, GREEN);
    ctx.viewport(2, 0, 2, 4);
    draw(ctx);
    upload(ctx, BLUE);
    ctx.viewport(0, 0, 4, 4);
    ctx.enable(gl::SCISSOR_TEST);
    ctx.scissor(0, 3, 4, 1);
    draw(ctx);
    ctx.disable(gl::SCISSOR_TEST);
    assert_px(ctx, 0, 0, RED, 0);
    assert_px(ctx, 1, 2, RED, 0);
    assert_px(ctx, 2, 0, GREEN, 0);
    assert_px(ctx, 3, 2, GREEN, 0);
    assert_px(ctx, 0, 3, BLUE, 0);
    assert_px(ctx, 3, 3, BLUE, 0);
    assert_eq!(ctx.client_wait_sync(s, 0, 0), gl::ALREADY_SIGNALED);
    ctx.delete_sync(s);
    h.finish();
}

/// The same for a vertex buffer changed between two draws.
#[test]
fn buffer_update_after_draw_keeps_order() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    color_program(ctx);
    let quad: Vec<f32> = QUAD.chunks(4).flat_map(|v| [v[0], v[1]]).collect();
    array_buffer(ctx, &quad);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 8, 0);
    let colors = |c: [f32; 4]| -> Vec<f32> { c.repeat(4) };
    let mut b = [0];
    ctx.gen_buffers(1, &mut b);
    ctx.bind_buffer(gl::ARRAY_BUFFER, b[0]);
    let red = f32_bytes(&colors([1.0, 0.0, 0.0, 1.0]));
    ctx.buffer_data(gl::ARRAY_BUFFER, red.len() as isize, Some(&red), gl::STATIC_DRAW);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 4, gl::FLOAT, false, 16, 0);
    ctx.finish();
    ctx.viewport(0, 0, 2, 4);
    draw(ctx);
    let green = f32_bytes(&colors([0.0, 1.0, 0.0, 1.0]));
    ctx.buffer_sub_data(gl::ARRAY_BUFFER, 0, green.len() as isize, &green);
    ctx.viewport(2, 0, 2, 4);
    draw(ctx);
    assert_px(ctx, 0, 1, RED, 0);
    assert_px(ctx, 3, 1, GREEN, 0);
    h.finish();
}
