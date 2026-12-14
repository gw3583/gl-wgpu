//! Primitive rewriting, index widening, vertex format conversion, client
//! arrays and constant attributes.

mod common;

use common::*;
use gl_wgpu_core::{gl, ClientMemory, Context};
use gl_wgpu_glsl::GlType;

const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLACK: [u8; 4] = [0, 0, 0, 0];

fn green(ctx: &mut Context) {
    solid_program(ctx);
    ctx.uniform_4f(0, 0.0, 1.0, 0.0, 1.0);
}

fn all_green(ctx: &mut Context, w: i32, h: i32) -> bool {
    read_all(ctx, w, h).chunks(4).all(|p| p == GREEN)
}

#[test]
fn triangle_fan_arrays_and_elements() {
    let mut h = Harness::new(8, 8);
    let ctx = &mut h.ctx;
    green(ctx);
    array_buffer(ctx, &[-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0]);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLE_FAN, 0, 4);
    assert!(all_green(ctx, 8, 8));
    ctx.clear(gl::COLOR_BUFFER_BIT);
    let mut b = [0];
    ctx.gen_buffers(1, &mut b);
    ctx.bind_buffer(gl::ELEMENT_ARRAY_BUFFER, b[0]);
    let idx: [u8; 5] = [9, 0, 1, 2, 3];
    ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 5, Some(&idx), gl::STATIC_DRAW);
    ctx.draw_elements(gl::TRIANGLE_FAN, 4, gl::UNSIGNED_BYTE, 1);
    assert!(all_green(ctx, 8, 8));
    h.finish();
}

#[test]
fn line_loop_closes() {
    let mut h = Harness::new(8, 8);
    let ctx = &mut h.ctx;
    green(ctx);
    let c = 0.875;
    array_buffer(ctx, &[-c, -c, c, -c, c, c]);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::LINE_STRIP, 0, 3);
    assert_px(ctx, 7, 0, GREEN, 0);
    assert_px(ctx, 2, 2, BLACK, 0);
    ctx.draw_arrays(gl::LINE_LOOP, 0, 3);
    assert_px(ctx, 2, 2, GREEN, 0);
    // An indexed strip using vertex 0xFFFF: no primitive restart in ES 2.0.
    let mut v = vec![0.0f32; 2 * 0x10000];
    v[0..4].copy_from_slice(&[-1.0, -1.0, 1.0, -1.0]);
    v[2 * 0xffff..].copy_from_slice(&[-1.0, 1.0]);
    v.extend_from_slice(&[1.0, 1.0]);
    array_buffer(ctx, &v);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let mut b = [0];
    ctx.gen_buffers(1, &mut b);
    ctx.bind_buffer(gl::ELEMENT_ARRAY_BUFFER, b[0]);
    let idx: Vec<u8> = [0u16, 1, 0xffff].iter().flat_map(|i| i.to_ne_bytes()).collect();
    ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 6, Some(&idx), gl::STATIC_DRAW);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.draw_elements(gl::TRIANGLE_STRIP, 3, gl::UNSIGNED_SHORT, 0);
    assert_px(ctx, 1, 1, GREEN, 0);
    h.finish();
}

#[test]
fn ubyte_and_ushort_indices() {
    let mut h = Harness::new(8, 8);
    let ctx = &mut h.ctx;
    green(ctx);
    array_buffer(ctx, &[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let mut b = [0];
    ctx.gen_buffers(1, &mut b);
    ctx.bind_buffer(gl::ELEMENT_ARRAY_BUFFER, b[0]);
    ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 6, Some(&[0, 1, 2, 2, 1, 3]), gl::STATIC_DRAW);
    ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_BYTE, 0);
    assert!(all_green(ctx, 8, 8));
    ctx.clear(gl::COLOR_BUFFER_BIT);
    let idx: Vec<u8> = [7u16, 0, 1, 2, 2, 1, 3].iter().flat_map(|i| i.to_ne_bytes()).collect();
    ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, idx.len() as isize, Some(&idx), gl::STATIC_DRAW);
    ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_SHORT, 2);
    assert!(all_green(ctx, 8, 8));
    // Out-of-range index data: undefined in GL, must not reach wgpu.
    ctx.draw_elements(gl::TRIANGLES, 600, gl::UNSIGNED_SHORT, 0);
    ctx.buffer_data(gl::ELEMENT_ARRAY_BUFFER, 6, Some(&[0, 1, 2, 200, 201, 202]), gl::STATIC_DRAW);
    ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_BYTE, 0);
    h.finish();
}

#[test]
fn converted_vertex_formats() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    green(ctx);
    // Unnormalized unsigned bytes, size 3, odd stride: a fan in 0..1 scaled
    // by the viewport trick below.
    let bytes: [u8; 16] = [0, 0, 9, 0, 1, 0, 9, 0, 1, 1, 9, 0, 0, 1, 9, 0];
    let mut b = [0];
    ctx.gen_buffers(1, &mut b);
    ctx.bind_buffer(gl::ARRAY_BUFFER, b[0]);
    ctx.buffer_data(gl::ARRAY_BUFFER, 16, Some(&bytes), gl::STATIC_DRAW);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::UNSIGNED_BYTE, false, 4, 0);
    // Positions 0..1 cover the upper-right quadrant of clip space.
    ctx.draw_arrays(gl::TRIANGLE_FAN, 0, 4);
    assert_px(ctx, 3, 3, GREEN, 0);
    assert_px(ctx, 0, 0, BLACK, 0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    // GL_FIXED 16.16, at an unaligned offset and stride.
    let fixed: Vec<u8> = [-1.0f32, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0]
        .iter()
        .flat_map(|f| ((f * 65536.0) as i32).to_ne_bytes())
        .collect();
    let mut padded = vec![0xaau8; 3];
    for chunk in fixed.chunks(8) {
        padded.extend_from_slice(chunk);
        padded.push(0xaa);
    }
    ctx.buffer_data(gl::ARRAY_BUFFER, padded.len() as isize, Some(&padded), gl::STATIC_DRAW);
    ctx.vertex_attrib_pointer(0, 2, gl::FIXED, false, 9, 3);
    ctx.draw_arrays(gl::TRIANGLE_FAN, 0, 4);
    assert!(all_green(ctx, 4, 4));
    ctx.clear(gl::COLOR_BUFFER_BIT);
    // Normalized shorts with size 3.
    let shorts: Vec<u8> = [-32767i16, -32767, 0, 32767, -32767, 0, 32767, 32767, 0, -32767, 32767, 0]
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    ctx.buffer_data(gl::ARRAY_BUFFER, shorts.len() as isize, Some(&shorts), gl::STATIC_DRAW);
    ctx.vertex_attrib_pointer(0, 3, gl::SHORT, true, 0, 0);
    ctx.draw_arrays(gl::TRIANGLE_FAN, 0, 4);
    assert!(all_green(ctx, 4, 4));
    h.finish();
}

struct FakeMemory(Vec<(usize, Vec<u8>)>);

impl ClientMemory for FakeMemory {
    fn read(&self, address: usize, len: usize) -> Option<&[u8]> {
        self.0.iter().find_map(|(base, data)| {
            let off = address.checked_sub(*base)?;
            data.get(off..off + len)
        })
    }
}

#[test]
fn client_arrays_and_indices() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    color_program(ctx);
    let positions = f32_bytes(&[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]);
    let colors = [0u8, 255, 0, 255].repeat(4);
    let indices: Vec<u8> = [0u16, 1, 2, 2, 1, 3].iter().flat_map(|i| i.to_ne_bytes()).collect();
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0x1000);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 4, gl::UNSIGNED_BYTE, true, 0, 0x2000);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    ctx.set_client_memory(Some(Box::new(FakeMemory(vec![
        (0x1000, positions),
        (0x2000, colors),
        (0x3000, indices),
    ]))));
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert!(all_green(ctx, 4, 4));
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_SHORT, 0x3000);
    assert!(all_green(ctx, 4, 4));
    assert_eq!(ctx.get_vertex_attrib_pointerv(1, gl::VERTEX_ATTRIB_ARRAY_POINTER), Some(0x2000));
    h.finish();
}

#[test]
fn constant_attribute() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    color_program(ctx);
    array_buffer(ctx, &[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, [0, 0, 0, 255], 0);
    ctx.vertex_attrib_3f(1, 0.0, 1.0, 0.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert!(all_green(ctx, 4, 4));
    assert_eq!(ctx.get_vertex_attribfv(1, gl::CURRENT_VERTEX_ATTRIB), vec![0.0, 1.0, 0.0, 1.0]);
    h.finish();
}

/// More attribute arrays than wgpu vertex buffer slots.
#[test]
fn many_attributes() {
    let mut h = Harness::new(2, 2);
    let ctx = &mut h.ctx;
    let n = 10;
    let params: Vec<String> = (1..n).map(|i| format!("@location({i}) a{i}: vec4<f32>")).collect();
    let sum: Vec<String> = (1..n).map(|i| format!("a{i}")).collect();
    let src = format!(
        "{FIXUP}
struct V {{ @builtin(position) pos: vec4<f32>, @location(0) c: vec4<f32> }}
@vertex fn vs(@location(0) pos: vec4<f32>, {}) -> V {{ return V(fixup(pos), {}); }}
@fragment fn fs(v: V) -> @location(0) vec4<f32> {{ return v.c; }}
",
        params.join(", "),
        sum.join(" + ")
    );
    let mut attrs = vec![attribute("a_position", GlType::FloatVec4, 0)];
    for i in 1..n {
        attrs.push(attribute(&format!("a{i}"), GlType::FloatVec4, i));
    }
    install(ctx, linked(&src, attrs, Vec::new(), 0));
    let mut data = vec![-1.0f32, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
    for _ in 1..n {
        data.extend_from_slice(&[0.0, 0.1, 0.0, 0.1].repeat(4));
    }
    array_buffer(ctx, &data);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    for i in 1..n {
        ctx.enable_vertex_attrib_array(i);
        ctx.vertex_attrib_pointer(i, 4, gl::FLOAT, false, 0, 32 + (i as usize - 1) * 64);
    }
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 0, 0, [0, 230, 0, 230], 1);
    h.finish();
}
