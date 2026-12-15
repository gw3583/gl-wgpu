//! GL_EXT_disjoint_timer_query: GL_TIME_ELAPSED_EXT and GL_TIMESTAMP_EXT
//! queries on wgpu timestamp queries.

mod common;

use std::time::{Duration, Instant};

use common::*;
use gl_wgpu_core::backend::{block_on, wgpu};
use gl_wgpu_core::{gl, ApiVersion, Context, FramebufferConfig};

const VS: &str = "#version 300 es
in vec4 a_position;
void main() { gl_Position = a_position; }";

/// Iterates a hash `u_iters` times per fragment.
const HEAVY_FS: &str = "#version 300 es
precision highp float;
uniform int u_iters;
out vec4 o;
void main() {
    float x = gl_FragCoord.x * 0.001 + gl_FragCoord.y;
    for (int i = 0; i < u_iters; i++) {
        x = fract(sin(x) * 43758.5453 + 0.1);
    }
    o = vec4(x, 1.0, 0.0, 1.0);
}";

fn has_timer(ctx: &mut Context) -> bool {
    ctx.get_string(gl::EXTENSIONS).unwrap().split(' ').any(|e| e == "GL_EXT_disjoint_timer_query")
}

fn is_cpu(ctx: &Context) -> bool {
    ctx.adapter_info().contains("llvmpipe")
}

/// The heavy program, current, with `u_iters` set.
fn heavy(ctx: &mut Context, iters: i32) -> u32 {
    let p = glsl_program(ctx, VS, HEAVY_FS, &["a_position"]);
    let loc = ctx.get_uniform_location(p, "u_iters");
    ctx.uniform_1i(loc, iters);
    p
}

fn gen_query(ctx: &mut Context) -> u32 {
    let mut q = [0];
    ctx.gen_queries(1, &mut q);
    q[0]
}

fn result(ctx: &mut Context, q: u32) -> u64 {
    ctx.get_query_objectui64v_ext(q, gl::QUERY_RESULT).unwrap()
}

fn available(ctx: &mut Context, q: u32) -> bool {
    ctx.get_query_objectuiv(q, gl::QUERY_RESULT_AVAILABLE).unwrap() != 0
}

/// Polls `q` until its result is available, checking that no poll blocks.
fn poll_until_available(ctx: &mut Context, q: u32) -> u32 {
    let start = Instant::now();
    let mut polls = 0;
    loop {
        let t = Instant::now();
        let a = available(ctx, q);
        assert!(t.elapsed() < Duration::from_millis(50), "availability poll took {:?}", t.elapsed());
        polls += 1;
        if a {
            return polls;
        }
        assert!(start.elapsed() < Duration::from_secs(20), "query never became available");
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// Times `draws` full-screen draws of the heavy program at `iters`.
fn time_draws(ctx: &mut Context, iters: i32, draws: u32) -> u64 {
    heavy(ctx, iters);
    let q = gen_query(ctx);
    ctx.begin_query(gl::TIME_ELAPSED_EXT, q);
    for _ in 0..draws {
        draw_quad(ctx);
    }
    ctx.end_query(gl::TIME_ELAPSED_EXT);
    result(ctx, q)
}

#[test]
fn advertised_with_counter_bits() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    let features = ctx.wgpu_device().features();
    assert_eq!(has_timer(ctx), features.contains(wgpu::Features::TIMESTAMP_QUERY));
    if !has_timer(ctx) {
        return h.finish();
    }
    assert_eq!(ctx.get_queryiv(gl::TIME_ELAPSED_EXT, gl::QUERY_COUNTER_BITS_EXT), Some(64));
    assert_eq!(ctx.get_queryiv(gl::TIMESTAMP_EXT, gl::QUERY_COUNTER_BITS_EXT), Some(64));
    assert_eq!(ctx.get_queryiv(gl::TIMESTAMP_EXT, gl::CURRENT_QUERY), Some(0));
    assert_eq!(ctx.get_queryiv(gl::TIME_ELAPSED_EXT, gl::CURRENT_QUERY), Some(0));
    assert_eq!(ctx.get_integerv(gl::GPU_DISJOINT_EXT), vec![0]);
    h.finish();

    let mut h = Harness::new(4, 4);
    assert!(has_timer(&mut h.ctx));
    h.finish();
}

#[test]
fn elapsed_is_nonzero_and_polling_does_not_block() {
    let mut h = Harness::es3(256, 256);
    let ctx = &mut h.ctx;
    if !has_timer(ctx) {
        return h.finish();
    }
    let iters = if is_cpu(ctx) { 50 } else { 20000 };
    heavy(ctx, iters);
    let q = gen_query(ctx);
    ctx.begin_query(gl::TIME_ELAPSED_EXT, q);
    assert_eq!(ctx.get_queryiv(gl::TIME_ELAPSED_EXT, gl::CURRENT_QUERY), Some(q as i32));
    for _ in 0..4 {
        draw_quad(ctx);
    }
    ctx.end_query(gl::TIME_ELAPSED_EXT);
    assert_eq!(ctx.get_queryiv(gl::TIME_ELAPSED_EXT, gl::CURRENT_QUERY), Some(0));
    let polls = poll_until_available(ctx, q);
    let ns = result(ctx, q);
    eprintln!("4 heavy draws: {ns} ns after {polls} polls");
    assert!(ns > 0);
    assert_eq!(ctx.get_query_objectuiv(q, gl::QUERY_RESULT), Some(ns.min(u32::MAX as u64) as u32));
    assert_eq!(ctx.get_query_objecti64v_ext(q, gl::QUERY_RESULT), Some(ns as i64));
    assert_eq!(ctx.get_query_objectiv_ext(q, gl::QUERY_RESULT_AVAILABLE), Some(1));
    assert_eq!(pixel(ctx, 0, 0)[1], 255);
    h.finish();
}

#[test]
fn heavier_work_measures_longer() {
    let mut h = Harness::es3(256, 256);
    let ctx = &mut h.ctx;
    if !has_timer(ctx) {
        return h.finish();
    }
    let (light_iters, heavy_iters) = if is_cpu(ctx) { (1, 200) } else { (1, 20000) };
    time_draws(ctx, heavy_iters, 16);
    let light = time_draws(ctx, light_iters, 1);
    let heavy = (0..3).map(|_| time_draws(ctx, heavy_iters, 4)).min().unwrap();
    eprintln!("light {light} ns, heavy {heavy} ns");
    assert!(heavy > light * 4, "heavy {heavy} ns vs light {light} ns");
    if !is_cpu(ctx) {
        // The first heavy run above lets the GPU clock up; until then
        // the same work can take twice as long.
        let doubled = (0..3).map(|_| time_draws(ctx, heavy_iters, 8)).min().unwrap();
        eprintln!("doubled {doubled} ns");
        let ratio = doubled as f64 / heavy as f64;
        assert!((1.4..2.8).contains(&ratio), "8 draws / 4 draws = {ratio}");
    }
    h.finish();
}

#[test]
fn empty_query_is_near_zero() {
    let mut h = Harness::es3(16, 16);
    let ctx = &mut h.ctx;
    if !has_timer(ctx) {
        return h.finish();
    }
    let q = gen_query(ctx);
    ctx.begin_query(gl::TIME_ELAPSED_EXT, q);
    ctx.end_query(gl::TIME_ELAPSED_EXT);
    let ns = result(ctx, q);
    eprintln!("empty query: {ns} ns");
    assert!(ns < 1_000_000, "{ns}");
    h.finish();
}

#[test]
fn misuse_errors() {
    let mut h = Harness::es3(16, 16);
    let ctx = &mut h.ctx;
    if !has_timer(ctx) {
        return h.finish();
    }
    let mut ids = [0; 3];
    ctx.gen_queries(3, &mut ids);
    let [a, b, c] = ids;

    ctx.begin_query(gl::TIME_ELAPSED_EXT, 0);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    ctx.begin_query(gl::TIME_ELAPSED_EXT, 1234);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    ctx.begin_query(gl::TIMESTAMP_EXT, a);
    assert_eq!(ctx.get_error(), gl::INVALID_ENUM);
    ctx.end_query(gl::TIME_ELAPSED_EXT);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    ctx.get_query_objectui64v_ext(a, gl::QUERY_RESULT);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION, "never begun");

    ctx.begin_query(gl::TIME_ELAPSED_EXT, a);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    ctx.begin_query(gl::TIME_ELAPSED_EXT, b);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION, "nested");
    ctx.begin_query(gl::ANY_SAMPLES_PASSED, a);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION, "id already active on another target");
    ctx.begin_query(gl::ANY_SAMPLES_PASSED, b);
    assert_eq!(ctx.get_error(), gl::NO_ERROR, "occlusion overlapping a timer query");
    ctx.query_counter_ext(a, gl::TIMESTAMP_EXT);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION, "counter on an active query");
    ctx.get_query_objectui64v_ext(a, gl::QUERY_RESULT_AVAILABLE);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION, "result of an active query");
    ctx.end_query(gl::ANY_SAMPLES_PASSED);
    ctx.end_query(gl::TIME_ELAPSED_EXT);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);

    ctx.query_counter_ext(a, gl::TIMESTAMP_EXT);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION, "counter on a time-elapsed query");
    ctx.begin_query(gl::TIME_ELAPSED_EXT, b);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION, "time elapsed on an occlusion query");
    ctx.query_counter_ext(c, gl::TIME_ELAPSED_EXT);
    assert_eq!(ctx.get_error(), gl::INVALID_ENUM);
    ctx.query_counter_ext(0, gl::TIMESTAMP_EXT);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    ctx.query_counter_ext(c, gl::TIMESTAMP_EXT);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    ctx.begin_query(gl::TIME_ELAPSED_EXT, c);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION, "time elapsed on a timestamp query");

    ctx.get_query_objectui64v_ext(a, gl::CURRENT_QUERY);
    assert_eq!(ctx.get_error(), gl::INVALID_ENUM);
    ctx.get_queryiv(gl::TIME_ELAPSED_EXT, gl::QUERY_RESULT);
    assert_eq!(ctx.get_error(), gl::INVALID_ENUM);
    ctx.get_queryiv(gl::ANY_SAMPLES_PASSED, gl::QUERY_COUNTER_BITS_EXT);
    assert_eq!(ctx.get_error(), gl::INVALID_ENUM);
    ctx.get_queryiv(gl::TIMESTAMP_EXT + 1, gl::CURRENT_QUERY);
    assert_eq!(ctx.get_error(), gl::INVALID_ENUM);

    ctx.begin_query(gl::TIME_ELAPSED_EXT, a);
    ctx.delete_queries(1, &[a]);
    assert_eq!(ctx.get_queryiv(gl::TIME_ELAPSED_EXT, gl::CURRENT_QUERY), Some(0));
    ctx.end_query(gl::TIME_ELAPSED_EXT);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION, "deleting ends the query");
    for q in [b, c] {
        ctx.get_query_objectui64v_ext(q, gl::QUERY_RESULT);
    }
    h.finish();
}

#[test]
fn es2_context_uses_ext_entry_points() {
    let mut h = Harness::new(16, 16);
    let ctx = &mut h.ctx;
    if !has_timer(ctx) {
        return h.finish();
    }
    let mut q = [0; 2];
    ctx.gen_queries_ext(2, &mut q);
    ctx.begin_query_ext(gl::ANY_SAMPLES_PASSED, q[0]);
    assert_eq!(ctx.get_error(), gl::INVALID_ENUM);
    ctx.get_queryiv_ext(gl::ANY_SAMPLES_PASSED, gl::CURRENT_QUERY);
    assert_eq!(ctx.get_error(), gl::INVALID_ENUM);
    ctx.begin_query_ext(gl::TIME_ELAPSED_EXT, q[0]);
    assert!(ctx.is_query_ext(q[0]));
    solid_program(ctx);
    draw_quad(ctx);
    ctx.end_query_ext(gl::TIME_ELAPSED_EXT);
    ctx.query_counter_ext(q[1], gl::TIMESTAMP_EXT);
    let ns = ctx.get_query_objectui64v_ext(q[0], gl::QUERY_RESULT).unwrap();
    let ts = ctx.get_query_objectui64v_ext(q[1], gl::QUERY_RESULT).unwrap();
    assert!(ns > 0 && ts > 0);
    let now = ctx.get_integer64v_ext(gl::TIMESTAMP_EXT)[0] as u64;
    assert!(now >= ts, "{now} < {ts}");
    ctx.delete_queries_ext(2, &q);
    h.finish();
}

#[test]
fn spans_render_targets_and_submits() {
    let mut h = Harness::es3(64, 64);
    let ctx = &mut h.ctx;
    if !has_timer(ctx) {
        return h.finish();
    }
    let iters = if is_cpu(ctx) { 20 } else { 5000 };
    heavy(ctx, iters);
    let mut tex = [0; 2];
    ctx.gen_textures(2, &mut tex);
    let mut fbo = [0; 2];
    ctx.gen_framebuffers(2, &mut fbo);
    for i in 0..2 {
        ctx.bind_texture(gl::TEXTURE_2D, tex[i]);
        ctx.tex_storage_2d(gl::TEXTURE_2D, 1, gl::RGBA8, 64, 64);
        ctx.bind_framebuffer(gl::FRAMEBUFFER, fbo[i]);
        ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, tex[i], 0);
    }
    let mut q = [0; 3];
    ctx.gen_queries(3, &mut q);
    let [before, span, after] = q;
    ctx.query_counter_ext(before, gl::TIMESTAMP_EXT);
    ctx.begin_query(gl::TIME_ELAPSED_EXT, span);
    for i in 0..2 {
        ctx.bind_framebuffer(gl::FRAMEBUFFER, fbo[i]);
        ctx.clear_color(0.0, 0.0, 1.0, 1.0);
        ctx.clear(gl::COLOR_BUFFER_BIT);
        draw_quad(ctx);
        ctx.flush();
    }
    assert_eq!(pixel(ctx, 1, 1)[1], 255, "a read-back submits and waits mid-query");
    ctx.bind_framebuffer(gl::FRAMEBUFFER, 0);
    draw_quad(ctx);
    ctx.end_query(gl::TIME_ELAPSED_EXT);
    ctx.query_counter_ext(after, gl::TIMESTAMP_EXT);
    let t0 = result(ctx, before);
    let elapsed = result(ctx, span);
    let t1 = result(ctx, after);
    eprintln!("span {elapsed} ns, counters {t0}..{t1} ({} ns)", t1 - t0);
    assert!(elapsed > 0);
    assert!(t1 >= t0 + elapsed, "{t0} + {elapsed} > {t1}");
    h.finish();
}

#[test]
fn timestamps_are_monotonic() {
    let mut h = Harness::es3(64, 64);
    let ctx = &mut h.ctx;
    if !has_timer(ctx) {
        return h.finish();
    }
    heavy(ctx, if is_cpu(ctx) { 5 } else { 500 });
    let mut q = [0; 32];
    ctx.gen_queries(32, &mut q);
    let start = ctx.get_integer64v(gl::TIMESTAMP_EXT)[0];
    assert!(start > 0);
    for (i, &id) in q.iter().enumerate() {
        draw_quad(ctx);
        ctx.query_counter_ext(id, gl::TIMESTAMP_EXT);
        if i % 8 == 7 {
            ctx.flush();
        }
    }
    let values: Vec<u64> = q.iter().map(|&id| result(ctx, id)).collect();
    let end = ctx.get_integer64v(gl::TIMESTAMP_EXT)[0] as u64;
    assert!(values[0] >= start as u64, "{} < {start}", values[0]);
    for w in values.windows(2) {
        assert!(w[1] >= w[0], "{values:?}");
    }
    assert!(end >= *values.last().unwrap());
    assert!(values.last().unwrap() > &values[0]);
    assert_eq!(ctx.get_integerv(gl::GPU_DISJOINT_EXT), vec![0]);
    assert_eq!(ctx.get_booleanv(gl::GPU_DISJOINT_EXT), vec![false]);
    h.finish();
}

/// WebRender's pattern: a few hundred back-to-back queries a frame, read
/// three frames later.
#[test]
fn many_queries_across_frames() {
    let mut h = Harness::es3(32, 32);
    let ctx = &mut h.ctx;
    if !has_timer(ctx) {
        return h.finish();
    }
    solid_program(ctx);
    const PER_FRAME: usize = 300;
    const FRAMES: usize = 4;
    let mut frames = vec![vec![0u32; PER_FRAME]; FRAMES];
    for f in &mut frames {
        ctx.gen_queries(PER_FRAME as i32, f);
    }
    for frame in 0..12 {
        let slot = frame % FRAMES;
        if frame >= FRAMES {
            let ids = frames[slot].clone();
            let total: u64 = ids.iter().map(|&id| result(ctx, id)).sum();
            assert!(total > 0);
        }
        for &id in &frames[slot] {
            ctx.begin_query(gl::TIME_ELAPSED_EXT, id);
            draw_quad(ctx);
            ctx.end_query(gl::TIME_ELAPSED_EXT);
        }
        ctx.flush();
    }
    let ids = frames[0].clone();
    assert!(ctx.get_query_objectuiv(ids[PER_FRAME - 1], gl::QUERY_RESULT_AVAILABLE).is_some());
    h.finish();
}

/// Builds a context on a device with only `features` of the timestamp
/// features, like an embedder's device or a tiler would have.
fn context_with_features(features: wgpu::Features) -> Option<Harness> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    desc.backends = wgpu::Backends::VULKAN;
    desc.flags.remove(wgpu::InstanceFlags::DEBUG);
    let instance = wgpu::Instance::new(desc);
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: options().force_fallback_adapter,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .ok()?;
    if !adapter.features().contains(features) {
        return None;
    }
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        ..Default::default()
    }))
    .ok()?;
    let config = FramebufferConfig::rgba8(32, 32);
    let ctx = Context::from_wgpu_with_version(adapter, device, queue, Some(&config), ApiVersion::Es3).ok()?;
    Some(Harness::from_context(ctx))
}

#[test]
fn absent_feature_is_not_advertised() {
    let Some(mut h) = context_with_features(wgpu::Features::empty()) else { return };
    let ctx = &mut h.ctx;
    assert!(!has_timer(ctx));
    let q = gen_query(ctx);
    ctx.begin_query(gl::TIME_ELAPSED_EXT, q);
    assert_eq!(ctx.get_error(), gl::INVALID_ENUM);
    ctx.query_counter_ext(q, gl::TIMESTAMP_EXT);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    ctx.get_query_objectui64v_ext(q, gl::QUERY_RESULT);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    assert!(ctx.get_integer64v(gl::TIMESTAMP_EXT).is_empty());
    assert_eq!(ctx.get_error(), gl::INVALID_ENUM);
    assert!(ctx.get_integerv(gl::GPU_DISJOINT_EXT).is_empty());
    assert_eq!(ctx.get_error(), gl::INVALID_ENUM);
    ctx.get_queryiv(gl::TIME_ELAPSED_EXT, gl::CURRENT_QUERY);
    assert_eq!(ctx.get_error(), gl::INVALID_ENUM);
    h.finish();
}

/// With timestamps only between passes, a query boundary inside a render
/// pass ends the pass; the results and the rendering must still be right.
#[test]
fn reduced_timestamp_features() {
    use wgpu::Features as F;
    for features in [F::TIMESTAMP_QUERY, F::TIMESTAMP_QUERY | F::TIMESTAMP_QUERY_INSIDE_ENCODERS] {
        let Some(mut h) = context_with_features(features) else { continue };
        let ctx = &mut h.ctx;
        assert!(has_timer(ctx));
        let cpu = is_cpu(ctx);
        let p = heavy(ctx, if cpu { 2000 } else { 5000 });
        let mut q = [0; 3];
        ctx.gen_queries(3, &mut q);
        ctx.clear_color(0.0, 0.0, 1.0, 1.0);
        ctx.clear(gl::COLOR_BUFFER_BIT);
        draw_quad(ctx);
        ctx.begin_query(gl::TIME_ELAPSED_EXT, q[0]);
        ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
        ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
        ctx.end_query(gl::TIME_ELAPSED_EXT);
        ctx.query_counter_ext(q[1], gl::TIMESTAMP_EXT);
        let loc = ctx.get_uniform_location(p, "u_iters");
        ctx.uniform_1i(loc, 1);
        ctx.begin_query(gl::TIME_ELAPSED_EXT, q[2]);
        ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
        ctx.end_query(gl::TIME_ELAPSED_EXT);
        let heavy_ns = result(ctx, q[0]);
        let light_ns = result(ctx, q[2]);
        eprintln!("{features:?}: heavy {heavy_ns} ns, light {light_ns} ns");
        assert!(heavy_ns > light_ns, "{features:?}");
        assert!(result(ctx, q[1]) > 0);
        assert_eq!(pixel(ctx, 1, 1)[1], 255);
        h.finish();
    }
}
