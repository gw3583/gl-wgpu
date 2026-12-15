//! `glTexSubImage2D` and `glTexImage2D` data reaching textures under odd
//! unpack state, from client memory and from pixel unpack buffers, read back
//! through a framebuffer. `tex_sub_image_bench` (ignored) measures the cost.

mod common;

use common::*;
use gl_wgpu_core::{gl, Context};

/// One upload case: texture internal format, client format and type, bytes
/// per client pixel, and the RGBA8 readback of one client pixel.
struct Case {
    name: &'static str,
    internal: u32,
    format: u32,
    ty: u32,
    bpp: usize,
    expect: fn(&[u8]) -> [u8; 4],
}

const CASES: &[Case] = &[
    Case { name: "rgba8", internal: gl::RGBA8, format: gl::RGBA, ty: gl::UNSIGNED_BYTE, bpp: 4, expect: |p| [p[0], p[1], p[2], p[3]] },
    Case { name: "rgba", internal: gl::RGBA, format: gl::RGBA, ty: gl::UNSIGNED_BYTE, bpp: 4, expect: |p| [p[0], p[1], p[2], p[3]] },
    Case { name: "bgra8", internal: gl::BGRA_EXT, format: gl::BGRA_EXT, ty: gl::UNSIGNED_BYTE, bpp: 4, expect: |p| [p[2], p[1], p[0], p[3]] },
    Case { name: "rgb8", internal: gl::RGB8, format: gl::RGB, ty: gl::UNSIGNED_BYTE, bpp: 3, expect: |p| [p[0], p[1], p[2], 255] },
    Case { name: "rgb", internal: gl::RGB, format: gl::RGB, ty: gl::UNSIGNED_BYTE, bpp: 3, expect: |p| [p[0], p[1], p[2], 255] },
    Case { name: "r8", internal: gl::R8, format: gl::RED, ty: gl::UNSIGNED_BYTE, bpp: 1, expect: |p| [p[0], 0, 0, 255] },
    Case { name: "rg8", internal: gl::RG8, format: gl::RG, ty: gl::UNSIGNED_BYTE, bpp: 2, expect: |p| [p[0], p[1], 0, 255] },
];

fn pattern(n: usize, seed: usize) -> Vec<u8> {
    (0..n).map(|i| ((i * 37 + seed * 11) % 251) as u8).collect()
}

struct Unpack {
    align: i32,
    row_length: i32,
    skip_rows: i32,
    skip_pixels: i32,
}

/// Uploads a `w` x `h` region at (1, 2) of a 16x16 texture of `c` cleared
/// to zero, from client memory or (with `pbo`) an unpack buffer, and checks
/// every texel of the texture.
fn check_case(ctx: &mut Context, c: &Case, w: usize, h: usize, u: &Unpack, pbo: bool) {
    let (tw, th) = (16usize, 16usize);
    let mut t = [0];
    ctx.gen_textures(1, &mut t);
    ctx.bind_texture(gl::TEXTURE_2D, t[0]);
    ctx.pixel_storei(gl::UNPACK_ALIGNMENT, 1);
    ctx.pixel_storei(gl::UNPACK_ROW_LENGTH, 0);
    ctx.pixel_storei(gl::UNPACK_SKIP_ROWS, 0);
    ctx.pixel_storei(gl::UNPACK_SKIP_PIXELS, 0);
    let zero = vec![0u8; tw * th * c.bpp];
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, c.internal as i32, tw as i32, th as i32, 0, c.format, c.ty, Some(&zero));
    let row_pixels = if u.row_length > 0 { u.row_length as usize } else { w };
    let a = u.align as usize;
    let pitch = (row_pixels * c.bpp).div_ceil(a) * a;
    let start = u.skip_rows as usize * pitch + u.skip_pixels as usize * c.bpp;
    let end = start + (h - 1) * pitch + w * c.bpp;
    let src = pattern(end, w * 3 + h);
    ctx.pixel_storei(gl::UNPACK_ALIGNMENT, u.align);
    ctx.pixel_storei(gl::UNPACK_ROW_LENGTH, u.row_length);
    ctx.pixel_storei(gl::UNPACK_SKIP_ROWS, u.skip_rows);
    ctx.pixel_storei(gl::UNPACK_SKIP_PIXELS, u.skip_pixels);
    let (x0, y0) = (1usize, 2usize);
    if pbo {
        let mut b = [0];
        ctx.gen_buffers(1, &mut b);
        ctx.bind_buffer(gl::PIXEL_UNPACK_BUFFER, b[0]);
        let mut data = vec![0xeeu8; 8];
        data.extend_from_slice(&src);
        ctx.buffer_data(gl::PIXEL_UNPACK_BUFFER, data.len() as isize, Some(&data), gl::STREAM_DRAW);
        ctx.tex_sub_image_2d_at(gl::TEXTURE_2D, 0, x0 as i32, y0 as i32, w as i32, h as i32, c.format, c.ty, 8);
        ctx.bind_buffer(gl::PIXEL_UNPACK_BUFFER, 0);
        ctx.delete_buffers(1, &b);
    } else {
        ctx.tex_sub_image_2d(gl::TEXTURE_2D, 0, x0 as i32, y0 as i32, w as i32, h as i32, c.format, c.ty, &src);
    }
    assert_eq!(ctx.get_error(), gl::NO_ERROR, "{}", c.name);
    let mut fb = [0];
    ctx.gen_framebuffers(1, &mut fb);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, fb[0]);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, t[0], 0);
    ctx.pixel_storei(gl::PACK_ALIGNMENT, 4);
    let got = read_all(ctx, tw as i32, th as i32);
    for y in 0..th {
        for x in 0..tw {
            let inside = (x0..x0 + w).contains(&x) && (y0..y0 + h).contains(&y);
            let expected = if inside {
                let o = start + (y - y0) * pitch + (x - x0) * c.bpp;
                (c.expect)(&src[o..o + c.bpp])
            } else {
                (c.expect)(&zero[..c.bpp])
            };
            let i = (y * tw + x) * 4;
            assert_eq!(
                &got[i..i + 4],
                &expected,
                "{} {w}x{h} align {} row_length {} skip {},{} pbo {pbo} at ({x}, {y})",
                c.name,
                u.align,
                u.row_length,
                u.skip_pixels,
                u.skip_rows
            );
        }
    }
    ctx.bind_framebuffer(gl::FRAMEBUFFER, 0);
    ctx.delete_framebuffers(1, &fb);
    ctx.delete_textures(1, &t);
}

#[test]
fn sub_image_unpack_state() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    for c in CASES {
        for (w, hh) in [(1, 1), (3, 5), (7, 2), (13, 13)] {
            for align in [1, 2, 4, 8] {
                for (row_length, skip_pixels, skip_rows) in [(0, 0, 0), (15, 1, 2), (w as i32, 0, 1), (2, 0, 0)] {
                    let u = Unpack { align, row_length, skip_rows, skip_pixels };
                    for pbo in [false, true] {
                        check_case(ctx, c, w, hh, &u, pbo);
                    }
                }
            }
        }
    }
    h.finish();
}

/// `cargo test --release -p gl-wgpu-core --test texture_upload -- --ignored --nocapture`
/// Times `glTexSubImage2D` of whole textures from client memory and from a
/// pixel unpack buffer. `BENCH_BYTES` (default 64 MiB) is the data uploaded
/// per case; the GPU is waited for every 16 MiB, outside the timed calls.
#[test]
#[ignore]
fn tex_sub_image_bench() {
    let total: usize = std::env::var("BENCH_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(64 << 20);
    let mut harness = Harness::es3(4, 4);
    let ctx = &mut harness.ctx;
    println!("adapter {}", ctx.adapter_info());
    println!("{:<6} {:>9} {:<6} {:>10} {:>10}", "format", "size", "source", "us/upload", "MB/s");
    let formats = [
        ("RGBA8", gl::RGBA8, gl::RGBA, 4),
        ("BGRA8", gl::BGRA_EXT, gl::BGRA_EXT, 4),
        ("R8", gl::R8, gl::RED, 1),
        ("RGB8", gl::RGB8, gl::RGB, 3),
    ];
    for (name, internal, format, bpp) in formats {
        for size in [16usize, 256, 1024] {
            for pbo in [false, true] {
                let bytes = size * size * bpp;
                let src = pattern(bytes, size);
                let mut t = [0];
                ctx.gen_textures(1, &mut t);
                ctx.bind_texture(gl::TEXTURE_2D, t[0]);
                ctx.pixel_storei(gl::UNPACK_ALIGNMENT, 4);
                ctx.tex_image_2d(gl::TEXTURE_2D, 0, internal as i32, size as i32, size as i32, 0, format, gl::UNSIGNED_BYTE, None);
                let mut b = [0];
                if pbo {
                    ctx.gen_buffers(1, &mut b);
                    ctx.bind_buffer(gl::PIXEL_UNPACK_BUFFER, b[0]);
                    ctx.buffer_data(gl::PIXEL_UNPACK_BUFFER, bytes as isize, Some(&src), gl::STREAM_DRAW);
                }
                let iters = (total / bytes).clamp(20, 20000);
                let per_wait = ((16 << 20) / bytes).max(1);
                let mut wall = 0.0;
                for i in 0..iters + 5 {
                    if i % per_wait == 0 {
                        ctx.finish();
                    }
                    let t0 = std::time::Instant::now();
                    if pbo {
                        ctx.tex_sub_image_2d_at(gl::TEXTURE_2D, 0, 0, 0, size as i32, size as i32, format, gl::UNSIGNED_BYTE, 0);
                    } else {
                        ctx.tex_sub_image_2d(gl::TEXTURE_2D, 0, 0, 0, size as i32, size as i32, format, gl::UNSIGNED_BYTE, &src);
                    }
                    if i >= 5 {
                        wall += t0.elapsed().as_secs_f64();
                    }
                }
                ctx.finish();
                assert_eq!(ctx.get_error(), gl::NO_ERROR);
                let mb = (bytes * iters) as f64 / 1e6;
                println!(
                    "{:<6} {:>9} {:<6} {:>10.2} {:>10.0}",
                    name,
                    format!("{size}x{size}"),
                    if pbo { "pbo" } else { "client" },
                    wall / iters as f64 * 1e6,
                    mb / wall
                );
                if pbo {
                    ctx.bind_buffer(gl::PIXEL_UNPACK_BUFFER, 0);
                    ctx.delete_buffers(1, &b);
                }
                ctx.delete_textures(1, &t);
            }
        }
    }
    harness.finish();
}
