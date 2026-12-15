//! The per-draw CPU path: caches between draws must see every state change
//! that affects a draw, and an ignored benchmark measures time and heap
//! allocations per draw.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

use common::*;
use gl_wgpu_core::{gl, Context};

/// Counts heap allocations made by threads that set `COUNTING`.
struct CountingAlloc;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.with(|c| c.get()) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNTING.with(|c| c.get()) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.with(|c| c.get()) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// CPU time of the calling thread in seconds.
fn thread_cpu() -> f64 {
    let stat = std::fs::read_to_string("/proc/thread-self/stat").unwrap();
    let fields: Vec<&str> = stat[stat.rfind(')').unwrap() + 2..].split(' ').collect();
    let ticks: f64 = fields[11].parse::<f64>().unwrap() + fields[12].parse::<f64>().unwrap();
    ticks / 100.0
}

const BENCH_VS: &str = "#version 300 es
in vec2 aPosition;
in ivec4 aData;
in vec4 aRect;
uniform mat4 uTransform;
flat out vec4 vColor;
out vec2 vUv;
void main() {
    vUv = aPosition;
    vColor = vec4(aData) / 255.0;
    gl_Position = uTransform * vec4(aRect.xy + aPosition * aRect.zw, 0.0, 1.0);
}";

const BENCH_FS: [&str; 3] = [
    "#version 300 es
precision mediump float;
flat in vec4 vColor;
in vec2 vUv;
out vec4 color;
void main() { color = vColor; }",
    "#version 300 es
precision mediump float;
uniform sampler2D sColor0;
flat in vec4 vColor;
in vec2 vUv;
out vec4 color;
void main() { color = texture(sColor0, vUv) * vColor; }",
    "#version 300 es
precision mediump float;
uniform sampler2D sColor0;
uniform sampler2D sColor1;
uniform vec4 uTint;
flat in vec4 vColor;
in vec2 vUv;
out vec4 color;
void main() { color = texture(sColor0, vUv) * texture(sColor1, vUv).r * vColor + uTint; }",
];

fn bench_texture(ctx: &mut Context, size: i32, texel: [u8; 4]) -> u32 {
    let mut t = [0];
    ctx.gen_textures(1, &mut t);
    ctx.bind_texture(gl::TEXTURE_2D, t[0]);
    let data = texel.repeat((size * size) as usize);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA8 as i32, size, size, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&data));
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::LINEAR as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::LINEAR as i32);
    t[0]
}

/// Not run by default: a mix of draws like a 2D compositor's. Three programs
/// with flat varyings, instanced indexed quads whose per-vertex position is
/// two normalized bytes (converted on the CPU) and whose instance data is
/// re-specified before each draw, a texture binding change on every draw, a
/// uniform per draw, an opaque phase with depth testing and a blended phase.
/// Reports CPU time and heap allocations per draw. Run with
/// `cargo test --release -p gl-wgpu-core --test draw_path -- --ignored --nocapture`;
/// `BENCH_FRAMES` and `BENCH_DRAWS` (per frame) change the counts.
#[test]
#[ignore]
fn bench_compositor_draws() {
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let frames = env("BENCH_FRAMES", 600);
    let draws = env("BENCH_DRAWS", 100);
    let mut h = Harness::es3(64, 64);
    let ctx = &mut h.ctx;
    println!("adapter: {}", ctx.adapter_info());

    let mut fb = [0];
    ctx.gen_framebuffers(1, &mut fb);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, fb[0]);
    let target = bench_texture(ctx, 512, [0, 0, 0, 0]);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, target, 0);
    let mut rb = [0];
    ctx.gen_renderbuffers(1, &mut rb);
    ctx.bind_renderbuffer(gl::RENDERBUFFER, rb[0]);
    ctx.renderbuffer_storage(gl::RENDERBUFFER, gl::DEPTH_COMPONENT24, 512, 512);
    ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::DEPTH_ATTACHMENT, gl::RENDERBUFFER, rb[0]);
    assert_eq!(ctx.check_framebuffer_status(gl::FRAMEBUFFER), gl::FRAMEBUFFER_COMPLETE);
    ctx.viewport(0, 0, 512, 512);

    let attribs = ["aPosition", "aData", "aRect"];
    let programs: Vec<u32> = BENCH_FS.iter().map(|fs| glsl_program(ctx, BENCH_VS, fs, &attribs)).collect();
    let mut transforms = Vec::new();
    let mut tints = Vec::new();
    for &p in &programs {
        ctx.use_program(p);
        for (i, name) in ["sColor0", "sColor1"].iter().enumerate() {
            let l = ctx.get_uniform_location(p, name);
            if l >= 0 {
                ctx.uniform_1i(l, i as i32);
            }
        }
        transforms.push(ctx.get_uniform_location(p, "uTransform"));
        tints.push(ctx.get_uniform_location(p, "uTint"));
    }
    let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0f32];

    let mut vao = [0];
    ctx.gen_vertex_arrays(1, &mut vao);
    ctx.bind_vertex_array(vao[0]);
    let mut bufs = [0; 3];
    ctx.gen_buffers(3, &mut bufs);
    ctx.bind_buffer(gl::ARRAY_BUFFER, bufs[0]);
    ctx.buffer_data(gl::ARRAY_BUFFER, 8, Some(&[0, 0, 255, 0, 0, 255, 255, 255]), gl::STATIC_DRAW);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::UNSIGNED_BYTE, true, 2, 0);
    ctx.bind_buffer(gl::ELEMENT_ARRAY_BUFFER, bufs[1]);
    let indices: Vec<u8> = [0u16, 1, 2, 2, 1, 3].iter().flat_map(|i| i.to_ne_bytes()).collect();
    ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 12, Some(&indices), gl::STATIC_DRAW);
    ctx.bind_buffer(gl::ARRAY_BUFFER, bufs[2]);
    const INSTANCES: usize = 64;
    let mut instances = Vec::with_capacity(INSTANCES * 32);
    for i in 0..INSTANCES {
        for c in [i as i32 * 3, 128, 255 - i as i32, 255] {
            instances.extend_from_slice(&c.to_ne_bytes());
        }
        let x = (i % 8) as f32 / 4.0 - 1.0;
        let y = (i / 8) as f32 / 4.0 - 1.0;
        instances.extend(f32_bytes(&[x, y, 0.2, 0.2]));
    }
    ctx.buffer_data(gl::ARRAY_BUFFER, instances.len() as isize, Some(&instances), gl::STREAM_DRAW);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_i_pointer(1, 4, gl::INT, 32, 0);
    ctx.vertex_attrib_divisor(1, 1);
    ctx.enable_vertex_attrib_array(2);
    ctx.vertex_attrib_pointer(2, 4, gl::FLOAT, false, 32, 16);
    ctx.vertex_attrib_divisor(2, 1);

    let textures: Vec<u32> = (0..6u8).map(|i| bench_texture(ctx, 64, [i * 40, 255 - i * 40, 128, 255])).collect();
    let mask = bench_texture(ctx, 64, [255, 255, 255, 255]);
    ctx.active_texture(gl::TEXTURE0 + 1);
    ctx.bind_texture(gl::TEXTURE_2D, mask);
    ctx.active_texture(gl::TEXTURE0);
    ctx.blend_func_separate(gl::ONE, gl::ONE_MINUS_SRC_ALPHA, gl::ONE, gl::ONE_MINUS_SRC_ALPHA);
    ctx.depth_func(gl::LEQUAL);

    let mut frame = |ctx: &mut Context, f: usize| {
        ctx.clear_color(0.0, 0.0, 0.0, 1.0);
        ctx.clear(gl::COLOR_BUFFER_BIT | gl::DEPTH_BUFFER_BIT);
        ctx.enable(gl::DEPTH_TEST);
        ctx.depth_mask(true);
        ctx.disable(gl::BLEND);
        let mut current = usize::MAX;
        for d in 0..draws {
            if d == draws / 3 {
                ctx.depth_mask(false);
                ctx.enable(gl::BLEND);
            }
            let p = (d / 4) % programs.len();
            if p != current {
                ctx.use_program(programs[p]);
                ctx.uniform_matrix_4fv(transforms[p], 1, false, &identity);
                current = p;
            }
            if tints[p] >= 0 {
                ctx.uniform_4f(tints[p], d as f32 / draws as f32, 0.0, 0.0, 0.0);
            }
            ctx.bind_texture(gl::TEXTURE_2D, textures[(d + f) % textures.len()]);
            instances[0..4].copy_from_slice(&(d as i32).to_ne_bytes());
            ctx.buffer_data(gl::ARRAY_BUFFER, instances.len() as isize, Some(&instances), gl::STREAM_DRAW);
            ctx.draw_elements_instanced(gl::TRIANGLES, 6, gl::UNSIGNED_SHORT, 0, INSTANCES as i32);
        }
        ctx.flush();
    };

    for f in 0..20 {
        frame(ctx, f);
    }
    ctx.finish();
    let mut fences = std::collections::VecDeque::new();
    let (mut wall, mut cpu) = (0.0, 0.0);
    let mut allocations = 0;
    for f in 0..frames {
        if fences.len() >= 2 {
            let s = fences.pop_front().unwrap();
            ctx.client_wait_sync(s, gl::SYNC_FLUSH_COMMANDS_BIT, u64::MAX);
            ctx.delete_sync(s);
        }
        let (t0, c0) = (std::time::Instant::now(), thread_cpu());
        let a0 = ALLOCATIONS.load(Ordering::Relaxed);
        COUNTING.with(|c| c.set(true));
        frame(ctx, f);
        COUNTING.with(|c| c.set(false));
        allocations += ALLOCATIONS.load(Ordering::Relaxed) - a0;
        wall += t0.elapsed().as_secs_f64();
        cpu += thread_cpu() - c0;
        fences.push_back(ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0));
    }
    ctx.finish();
    let n = (frames * draws) as f64;
    println!(
        "{} frames x {} draws: {:.2} us/draw wall, {:.2} us/draw thread CPU, {:.1} allocations/draw",
        frames,
        draws,
        wall * 1e6 / n,
        cpu * 1e6 / n,
        allocations as f64 / n
    );
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    for s in fences {
        ctx.delete_sync(s);
    }
    h.finish();
}

const POS_VS: &str = "#version 300 es
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }";

const COLOR_FS: &str = "#version 300 es
precision mediump float;
uniform vec4 color;
out vec4 o;
void main() { o = color; }";

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];

/// A program drawing the uniform `color`, current, and its location.
fn solid(ctx: &mut Context) -> (u32, i32) {
    let p = glsl_program(ctx, POS_VS, COLOR_FS, &["pos"]);
    let l = ctx.get_uniform_location(p, "color");
    (p, l)
}

fn set_color(ctx: &mut Context, loc: i32, c: [u8; 4]) {
    let f = c.map(|v| v as f32 / 255.0);
    ctx.uniform_4f(loc, f[0], f[1], f[2], f[3]);
}

/// Triangle-strip quad corners for the rectangle `x0..x1` by `y0..y1` in
/// clip space.
fn rect(x0: f32, x1: f32, y0: f32, y1: f32) -> [f32; 8] {
    [x0, y0, x1, y0, x0, y1, x1, y1]
}

/// A buffer holding the left-half and the right-half quad, bound to
/// `ARRAY_BUFFER`, with location 0 reading the left one.
fn halves(ctx: &mut Context) -> u32 {
    let mut data = rect(-1.0, 0.0, -1.0, 1.0).to_vec();
    data.extend(rect(0.0, 1.0, -1.0, 1.0));
    let b = array_buffer(ctx, &data);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    b
}

fn clear(ctx: &mut Context) {
    ctx.clear_color(0.0, 0.0, 0.0, 1.0);
    ctx.clear_depthf(1.0);
    ctx.clear_stencil(0);
    ctx.clear(gl::COLOR_BUFFER_BIT | gl::DEPTH_BUFFER_BIT | gl::STENCIL_BUFFER_BIT);
}

#[track_caller]
fn assert_halves(ctx: &mut Context, left: [u8; 4], right: [u8; 4]) {
    assert_px(ctx, 1, 4, left, 1);
    assert_px(ctx, 6, 4, right, 1);
}

/// Two draws in one render pass with only the program changed.
#[test]
fn program_changes_between_draws() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    let (a, la) = solid(ctx);
    set_color(ctx, la, RED);
    let fs = "#version 300 es
precision mediump float;
out vec4 o;
void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }";
    let b = glsl_program(ctx, POS_VS, fs, &["pos"]);
    halves(ctx);
    clear(ctx);
    ctx.use_program(a);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.use_program(b);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 4, 4);
    assert_halves(ctx, RED, GREEN);
    // Back to the first program, same vertices as the second draw.
    ctx.use_program(a);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 4, 4);
    assert_halves(ctx, RED, RED);
    h.finish();
}

/// Attribute pointer offset, stride, type and divisor changes, and vertex
/// array switches, between draws of one pass.
#[test]
fn vertex_layout_changes_between_draws() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    let (_, l) = solid(ctx);
    let b = halves(ctx);
    clear(ctx);
    set_color(ctx, l, RED);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 32);
    set_color(ctx, l, GREEN);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_halves(ctx, RED, GREEN);

    // Same quads as interleaved position and padding: a new stride.
    clear(ctx);
    let mut wide = Vec::new();
    for v in rect(-1.0, 0.0, -1.0, 1.0).chunks(2).chain(rect(0.0, 1.0, -1.0, 1.0).chunks(2)) {
        wide.extend([v[0], v[1], 9.0, 9.0]);
    }
    array_buffer(ctx, &wide);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 16, 0);
    set_color(ctx, l, BLUE);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 4, 4);
    assert_halves(ctx, BLACK, BLUE);

    // Bytes instead of floats: converted on the CPU, then direct again.
    clear(ctx);
    let mut bytes = [0u8; 16];
    for (d, v) in bytes.iter_mut().zip(rect(-1.0, 0.0, -1.0, 1.0).iter().chain(&rect(0.0, 1.0, -1.0, 1.0))) {
        *d = *v as i8 as u8;
    }
    let mut bb = [0];
    ctx.gen_buffers(1, &mut bb);
    ctx.bind_buffer(gl::ARRAY_BUFFER, bb[0]);
    ctx.buffer_data(gl::ARRAY_BUFFER, 16, Some(&bytes), gl::STATIC_DRAW);
    ctx.vertex_attrib_pointer(0, 2, gl::BYTE, false, 2, 0);
    set_color(ctx, l, RED);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.bind_buffer(gl::ARRAY_BUFFER, b);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 32);
    set_color(ctx, l, GREEN);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_halves(ctx, RED, GREEN);

    // A second vertex array with its own buffer, then the first again.
    clear(ctx);
    let mut vaos = [0; 2];
    ctx.gen_vertex_arrays(2, &mut vaos);
    ctx.bind_vertex_array(vaos[0]);
    array_buffer(ctx, &rect(-1.0, 0.0, -1.0, 1.0));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.bind_vertex_array(vaos[1]);
    array_buffer(ctx, &rect(0.0, 1.0, -1.0, 1.0));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    set_color(ctx, l, BLUE);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.bind_vertex_array(vaos[0]);
    set_color(ctx, l, RED);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_halves(ctx, RED, BLUE);
    h.finish();
}

/// An instanced draw, then the same attribute per vertex: the divisor is
/// part of the vertex layout.
#[test]
fn divisor_changes_between_draws() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    let vs = "#version 300 es
in vec2 pos;
in vec4 col;
out vec4 v;
void main() { v = col; gl_Position = vec4(pos, 0.0, 1.0); }";
    let fs = "#version 300 es
precision mediump float;
in vec4 v;
out vec4 o;
void main() { o = v; }";
    glsl_program(ctx, vs, fs, &["pos", "col"]);
    halves(ctx);
    // Instance 0 reads the first colour (green); vertices 4 to 7 read the
    // last four (red).
    let mut cols = [0.0, 1.0, 0.0, 1.0].repeat(4);
    cols.extend([1.0, 0.0, 0.0, 1.0].repeat(4));
    array_buffer(ctx, &cols);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 4, gl::FLOAT, false, 16, 0);
    ctx.vertex_attrib_divisor(1, 1);
    clear(ctx);
    ctx.draw_arrays_instanced(gl::TRIANGLE_STRIP, 0, 4, 1);
    ctx.vertex_attrib_divisor(1, 0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 4, 4);
    assert_halves(ctx, GREEN, RED);
    h.finish();
}

/// Each fixed-function state that is part of the pipeline or of the
/// pass's dynamic state, changed between two draws that are otherwise the
/// same.
#[test]
fn raster_state_changes_between_draws() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    let (_, l) = solid(ctx);
    halves(ctx);
    let full = |ctx: &mut Context, c: [u8; 4]| {
        set_color(ctx, l, c);
        ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
        ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
        ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 32);
        ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    };

    // Blending on, function and equation changes.
    clear(ctx);
    full(ctx, RED);
    ctx.enable(gl::BLEND);
    ctx.blend_func(gl::ONE, gl::ONE);
    full(ctx, GREEN);
    assert_halves(ctx, [255, 255, 0, 255], [255, 255, 0, 255]);
    ctx.blend_func(gl::ZERO, gl::ONE);
    full(ctx, BLUE);
    assert_halves(ctx, [255, 255, 0, 255], [255, 255, 0, 255]);
    ctx.blend_func(gl::ONE, gl::ONE);
    ctx.blend_equation(gl::FUNC_REVERSE_SUBTRACT);
    full(ctx, [255, 0, 0, 0]);
    assert_halves(ctx, [0, 255, 0, 255], [0, 255, 0, 255]);
    ctx.blend_equation(gl::FUNC_ADD);
    ctx.disable(gl::BLEND);

    // Blend constant, a dynamic state, in one pass.
    clear(ctx);
    ctx.enable(gl::BLEND);
    ctx.blend_func(gl::CONSTANT_COLOR, gl::ZERO);
    set_color(ctx, l, [255, 255, 255, 255]);
    ctx.blend_color(1.0, 0.0, 0.0, 1.0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.blend_color(0.0, 0.0, 1.0, 1.0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 32);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_halves(ctx, RED, BLUE);
    ctx.disable(gl::BLEND);

    // Colour mask.
    clear(ctx);
    full(ctx, [255, 255, 255, 255]);
    ctx.color_mask(false, true, false, true);
    full(ctx, BLACK);
    assert_halves(ctx, [255, 0, 255, 255], [255, 0, 255, 255]);
    ctx.color_mask(true, true, true, true);

    // Depth test, function and mask.
    clear(ctx);
    ctx.enable(gl::DEPTH_TEST);
    ctx.depth_func(gl::LESS);
    full(ctx, RED);
    full(ctx, GREEN);
    assert_halves(ctx, RED, RED);
    ctx.depth_func(gl::LEQUAL);
    full(ctx, GREEN);
    assert_halves(ctx, GREEN, GREEN);
    ctx.depth_mask(false);
    ctx.depth_func(gl::ALWAYS);
    full(ctx, BLUE);
    ctx.depth_func(gl::LESS);
    full(ctx, RED);
    assert_halves(ctx, BLUE, BLUE);
    ctx.depth_mask(true);
    ctx.disable(gl::DEPTH_TEST);

    // Stencil: write 1 in the left half, then the reference (dynamic
    // state) and the function change between draws of one pass.
    clear(ctx);
    ctx.enable(gl::STENCIL_TEST);
    ctx.stencil_func(gl::ALWAYS, 1, 0xff);
    ctx.stencil_op(gl::KEEP, gl::KEEP, gl::REPLACE);
    set_color(ctx, l, RED);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.stencil_op(gl::KEEP, gl::KEEP, gl::KEEP);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 32);
    ctx.stencil_func(gl::EQUAL, 1, 0xff);
    set_color(ctx, l, GREEN);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.stencil_func(gl::EQUAL, 0, 0xff);
    set_color(ctx, l, BLUE);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_halves(ctx, RED, BLUE);
    ctx.stencil_func(gl::NOTEQUAL, 0, 0xff);
    full(ctx, GREEN);
    assert_halves(ctx, GREEN, BLUE);
    ctx.disable(gl::STENCIL_TEST);

    // Culling and winding. The quads are counter-clockwise.
    clear(ctx);
    ctx.enable(gl::CULL_FACE);
    ctx.cull_face(gl::BACK);
    full(ctx, RED);
    ctx.cull_face(gl::FRONT);
    full(ctx, GREEN);
    assert_halves(ctx, RED, RED);
    ctx.front_face(gl::CW);
    full(ctx, BLUE);
    assert_halves(ctx, BLUE, BLUE);
    ctx.front_face(gl::CCW);
    ctx.disable(gl::CULL_FACE);
    h.finish();
}

/// Viewport and scissor rectangles, dynamic pass state, changed between
/// draws of one pass and back.
#[test]
fn viewport_and_scissor_change_between_draws() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    let (_, l) = solid(ctx);
    array_buffer(ctx, &rect(-1.0, 1.0, -1.0, 1.0));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    clear(ctx);
    ctx.viewport(0, 0, 4, 8);
    set_color(ctx, l, RED);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.viewport(4, 0, 4, 8);
    set_color(ctx, l, GREEN);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_halves(ctx, RED, GREEN);
    ctx.viewport(0, 0, 8, 8);
    ctx.enable(gl::SCISSOR_TEST);
    ctx.scissor(0, 0, 4, 8);
    set_color(ctx, l, BLUE);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.scissor(4, 0, 4, 8);
    set_color(ctx, l, RED);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_halves(ctx, BLUE, RED);
    // A partial clear in the same pass sets its own viewport, scissor and
    // pipeline; the next draw must set them again.
    ctx.scissor(0, 0, 8, 8);
    ctx.scissor(0, 0, 4, 8);
    ctx.clear_color(1.0, 1.0, 1.0, 1.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.scissor(4, 0, 4, 8);
    set_color(ctx, l, GREEN);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_halves(ctx, [255, 255, 255, 255], GREEN);
    h.finish();
}

fn color_texture(ctx: &mut Context, w: i32, h: i32, c: [u8; 4]) -> u32 {
    let mut t = [0];
    ctx.gen_textures(1, &mut t);
    ctx.bind_texture(gl::TEXTURE_2D, t[0]);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA8 as i32, w, h, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&c.repeat((w * h) as usize)));
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
    t[0]
}

fn framebuffer_for(ctx: &mut Context, texture: u32) -> u32 {
    let mut fb = [0];
    ctx.gen_framebuffers(1, &mut fb);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, fb[0]);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, texture, 0);
    fb[0]
}

/// Attachment changes, re-specification of an attached texture (new
/// storage), and attachments that make the framebuffer incomplete and
/// complete again, between draws.
#[test]
fn framebuffer_changes_between_draws() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    let (_, l) = solid(ctx);
    array_buffer(ctx, &rect(-1.0, 1.0, -1.0, 1.0));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let a = color_texture(ctx, 8, 8, BLACK);
    let b = color_texture(ctx, 8, 8, BLACK);
    framebuffer_for(ctx, a);
    set_color(ctx, l, RED);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, b, 0);
    set_color(ctx, l, GREEN);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 3, 3, GREEN, 0);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, a, 0);
    assert_px(ctx, 3, 3, RED, 0);

    // The attached texture gets new storage of another size.
    ctx.bind_texture(gl::TEXTURE_2D, a);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA8 as i32, 4, 4, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&BLACK.repeat(16)));
    ctx.viewport(0, 0, 4, 4);
    set_color(ctx, l, BLUE);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 3, 3, BLUE, 0);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);

    // Not colour-renderable: the draw fails, then succeeds once fixed.
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::LUMINANCE as i32, 4, 4, 0, gl::LUMINANCE, gl::UNSIGNED_BYTE, Some(&[0; 16]));
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_eq!(ctx.get_error(), gl::INVALID_FRAMEBUFFER_OPERATION);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA8 as i32, 4, 4, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&BLACK.repeat(16)));
    set_color(ctx, l, GREEN);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    assert_px(ctx, 2, 2, GREEN, 0);

    // A depth renderbuffer of another size makes it incomplete; resizing
    // the renderbuffer makes it complete.
    let mut rb = [0];
    ctx.gen_renderbuffers(1, &mut rb);
    ctx.bind_renderbuffer(gl::RENDERBUFFER, rb[0]);
    ctx.renderbuffer_storage(gl::RENDERBUFFER, gl::DEPTH_COMPONENT16, 8, 8);
    ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::DEPTH_ATTACHMENT, gl::RENDERBUFFER, rb[0]);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_eq!(ctx.get_error(), gl::INVALID_FRAMEBUFFER_OPERATION);
    ctx.renderbuffer_storage(gl::RENDERBUFFER, gl::DEPTH_COMPONENT16, 4, 4);
    set_color(ctx, l, RED);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    assert_px(ctx, 2, 2, RED, 0);

    // Deleting the attached texture detaches it.
    ctx.delete_textures(1, &[a]);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_eq!(ctx.get_error(), gl::NO_ERROR, "a depth-only framebuffer is complete");
    ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::DEPTH_ATTACHMENT, gl::RENDERBUFFER, 0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_eq!(ctx.get_error(), gl::INVALID_FRAMEBUFFER_OPERATION);

    // The default framebuffer again.
    ctx.bind_framebuffer(gl::FRAMEBUFFER, 0);
    ctx.viewport(0, 0, 8, 8);
    clear(ctx);
    set_color(ctx, l, BLUE);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 5, 5, BLUE, 0);
    h.finish();
}

const TEX_VS: &str = "#version 300 es
in vec2 pos;
out vec2 uv;
void main() { uv = pos + 1.0; gl_Position = vec4(pos, 0.0, 1.0); }";

const TEX_FS: &str = "#version 300 es
precision mediump float;
uniform sampler2D tex;
in vec2 uv;
out vec4 o;
void main() { o = texture(tex, uv); }";

/// Texture bindings and sampler objects changed between draws of one pass.
#[test]
fn texture_and_sampler_changes_between_draws() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    glsl_program(ctx, TEX_VS, TEX_FS, &["pos"]);
    halves(ctx);
    let red = color_texture(ctx, 1, 1, RED);
    let green = color_texture(ctx, 1, 1, GREEN);
    clear(ctx);
    ctx.bind_texture(gl::TEXTURE_2D, red);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.bind_texture(gl::TEXTURE_2D, green);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 32);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_halves(ctx, RED, GREEN);

    // uv runs from 0 to 2 across the target: with REPEAT the right half
    // samples texel 0 of a 2x1 texture again, with CLAMP_TO_EDGE texel 1.
    let mut t = [0];
    ctx.gen_textures(1, &mut t);
    ctx.bind_texture(gl::TEXTURE_2D, t[0]);
    let texels = [RED, GREEN].concat();
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA8 as i32, 2, 1, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&texels));
    let mut samplers = [0; 2];
    ctx.gen_samplers(2, &mut samplers);
    for (s, wrap) in samplers.iter().zip([gl::REPEAT, gl::CLAMP_TO_EDGE]) {
        ctx.sampler_parameteri(*s, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
        ctx.sampler_parameteri(*s, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
        ctx.sampler_parameteri(*s, gl::TEXTURE_WRAP_S, wrap as i32);
    }
    clear(ctx);
    ctx.bind_sampler(0, samplers[0]);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 5, 4, RED, 0);
    ctx.bind_sampler(0, samplers[1]);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 5, 4, GREEN, 0);
    ctx.bind_sampler(0, 0);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 5, 4, RED, 0);
    h.finish();
}

const FLAT_VS: &str = "#version 300 es
in vec2 pos;
in vec4 col;
flat out vec4 v;
void main() { v = col; gl_Position = vec4(pos, 0.0, 1.0); }";

const FLAT_FS: &str = "#version 300 es
precision mediump float;
flat in vec4 v;
out vec4 o;
void main() { o = v; }";

/// Element buffer contents re-specified, updated, mapped and rebound between
/// indexed draws, with programs with and without flat varyings, 8-bit
/// indices, and primitive restart switched on and off.
#[test]
fn index_buffer_changes_between_draws() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    let (solid_program, l) = solid(ctx);
    let flat_program = glsl_program(ctx, FLAT_VS, FLAT_FS, &["pos", "col"]);
    halves(ctx);
    // Vertex colours: all green except the provoking (last) vertex of the
    // right quad's second triangle, so flat shading shows which vertex
    // provokes.
    let mut cols = [0.0f32; 32];
    for v in cols.chunks_mut(4) {
        v.copy_from_slice(&[0.0, 1.0, 0.0, 1.0]);
    }
    array_buffer(ctx, &cols);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 4, gl::FLOAT, false, 0, 0);
    let mut eb = [0];
    ctx.gen_buffers(1, &mut eb);
    ctx.bind_buffer(gl::ELEMENT_ARRAY_BUFFER, eb[0]);
    let u16s = |v: &[u16]| v.iter().flat_map(|i| i.to_ne_bytes()).collect::<Vec<u8>>();
    let left = u16s(&[0, 1, 2, 2, 1, 3]);
    let right = u16s(&[4, 5, 6, 6, 5, 7]);
    ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 12, Some(&left), gl::STATIC_DRAW);
    for program in [solid_program, flat_program] {
        ctx.use_program(program);
        if program == solid_program {
            set_color(ctx, l, RED);
        }
        clear(ctx);
        ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_SHORT, 0);
        let c = if program == solid_program { RED } else { GREEN };
        assert_halves(ctx, c, BLACK);
        ctx.buffer_sub_data(gl::ELEMENT_ARRAY_BUFFER, 0, 12, &right);
        clear(ctx);
        ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_SHORT, 0);
        assert_halves(ctx, BLACK, c);
        ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 12, Some(&left), gl::STATIC_DRAW);
        ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_SHORT, 0);
        assert_halves(ctx, c, c);
        // Mapped and written.
        clear(ctx);
        let p = ctx.map_buffer_range(gl::ELEMENT_ARRAY_BUFFER, 0, 12, gl::MAP_WRITE_BIT);
        assert!(!p.is_null());
        unsafe { std::ptr::copy_nonoverlapping(right.as_ptr(), p, 12) };
        assert!(ctx.unmap_buffer(gl::ELEMENT_ARRAY_BUFFER));
        ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_SHORT, 0);
        assert_halves(ctx, BLACK, c);
        ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 12, Some(&left), gl::STATIC_DRAW);
    }

    // The flat program with only the provoking vertex of the second
    // triangle red, drawn from one index list, then the solid program
    // and the flat one again from the same cached list.
    cols[7 * 4..8 * 4].copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
    array_buffer(ctx, &cols);
    ctx.vertex_attrib_pointer(1, 4, gl::FLOAT, false, 0, 0);
    ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 12, Some(&right), gl::STATIC_DRAW);
    clear(ctx);
    ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_SHORT, 0);
    // Pixel (7, 7) is in the second triangle (6, 5, 7), (4, 0) in the first.
    assert_px(ctx, 7, 7, RED, 1);
    assert_px(ctx, 4, 0, GREEN, 1);
    ctx.use_program(solid_program);
    set_color(ctx, l, BLUE);
    ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_SHORT, 0);
    assert_px(ctx, 7, 7, BLUE, 1);
    ctx.use_program(flat_program);
    ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_SHORT, 0);
    assert_px(ctx, 7, 7, RED, 1);

    // Another offset and count in the same buffer, and 8-bit indices.
    let both = u16s(&[0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7]);
    ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 24, Some(&both), gl::STATIC_DRAW);
    ctx.use_program(solid_program);
    clear(ctx);
    set_color(ctx, l, RED);
    ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_SHORT, 12);
    assert_halves(ctx, BLACK, RED);
    ctx.draw_elements(gl::TRIANGLES, 12, gl::UNSIGNED_SHORT, 0);
    assert_halves(ctx, RED, RED);
    clear(ctx);
    ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 6, Some(&[4, 5, 6, 6, 5, 7]), gl::STATIC_DRAW);
    ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_BYTE, 0);
    assert_halves(ctx, BLACK, RED);
    ctx.buffer_sub_data(gl::ELEMENT_ARRAY_BUFFER, 0, 6, &[0, 1, 2, 2, 1, 3]);
    ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_BYTE, 0);
    assert_halves(ctx, RED, RED);

    // Primitive restart: a strip of the left quad, the restart index and
    // the right quad. Without restart 0xFFFF is an out-of-range vertex.
    clear(ctx);
    let strip = u16s(&[0, 1, 2, 3, 0xffff, 4, 5, 6, 7]);
    ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 18, Some(&strip), gl::STATIC_DRAW);
    ctx.enable(gl::PRIMITIVE_RESTART_FIXED_INDEX);
    ctx.draw_elements(gl::TRIANGLE_STRIP, 9, gl::UNSIGNED_SHORT, 0);
    assert_halves(ctx, RED, RED);
    ctx.disable(gl::PRIMITIVE_RESTART_FIXED_INDEX);
    clear(ctx);
    ctx.draw_elements(gl::TRIANGLE_STRIP, 4, gl::UNSIGNED_SHORT, 0);
    assert_halves(ctx, RED, BLACK);
    h.finish();
}

/// Objects deleted and their names used again for new objects of other
/// contents between draws.
#[test]
fn deleted_names_reused_between_draws() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    for round in 0..3u8 {
        let c = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]][round as usize];
        let p = glsl_program(ctx, TEX_VS, TEX_FS, &["pos"]);
        ctx.bind_buffer(gl::ARRAY_BUFFER, 40);
        let x0 = if round % 2 == 0 { -1.0 } else { 0.0 };
        let bytes = f32_bytes(&rect(x0, x0 + 1.0, -1.0, 1.0));
        ctx.buffer_data(gl::ARRAY_BUFFER, bytes.len() as isize, Some(&bytes), gl::STATIC_DRAW);
        ctx.enable_vertex_attrib_array(0);
        ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
        ctx.bind_buffer(gl::ELEMENT_ARRAY_BUFFER, 41);
        let idx: Vec<u8> = [0u16, 1, 2, 2, 1, 3].iter().flat_map(|i| i.to_ne_bytes()).collect();
        ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 12, Some(&idx), gl::STATIC_DRAW);
        ctx.bind_texture(gl::TEXTURE_2D, 42);
        ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA8 as i32, 1, 1, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&c));
        ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
        ctx.bind_texture(gl::TEXTURE_2D, 43);
        ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA8 as i32, 8, 8, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&BLACK.repeat(64)));
        ctx.bind_framebuffer(gl::FRAMEBUFFER, 44);
        ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, 43, 0);
        ctx.bind_texture(gl::TEXTURE_2D, 42);
        ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_SHORT, 0);
        let (on, off) = if round % 2 == 0 { (1, 6) } else { (6, 1) };
        assert_px(ctx, on, 4, c, 0);
        assert_px(ctx, off, 4, [0, 0, 0, 255], 0);
        ctx.bind_framebuffer(gl::FRAMEBUFFER, 0);
        ctx.delete_framebuffers(1, &[44]);
        ctx.delete_textures(2, &[42, 43]);
        ctx.delete_buffers(2, &[40, 41]);
        ctx.use_program(0);
        ctx.delete_program(p);
    }
    h.finish();
}
