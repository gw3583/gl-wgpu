//! Texture, framebuffer-object and present tests on hand-built programs.

mod common;

use common::*;
use gl_wgpu_core::{gl, Context};
use gl_wgpu_glsl::GlType;

fn texture(ctx: &mut Context, target: u32) -> u32 {
    let mut t = [0];
    ctx.gen_textures(1, &mut t);
    ctx.bind_texture(target, t[0]);
    ctx.tex_parameteri(target, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    ctx.tex_parameteri(target, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
    ctx.tex_parameteri(target, gl::TEXTURE_WRAP_S, gl::CLAMP_TO_EDGE as i32);
    ctx.tex_parameteri(target, gl::TEXTURE_WRAP_T, gl::CLAMP_TO_EDGE as i32);
    t[0]
}

/// Uploads a 2x2 image and draws it over a 2x2 framebuffer; returns the four
/// pixels in GL order (bottom row first).
fn upload_and_sample(format: u32, ty: u32, data: &[u8], align: i32) -> [[u8; 4]; 4] {
    let mut h = Harness::new(2, 2);
    let ctx = &mut h.ctx;
    texture_program(ctx);
    texture(ctx, gl::TEXTURE_2D);
    ctx.pixel_storei(gl::UNPACK_ALIGNMENT, align);
    assert!(data.len() >= ctx.client_image_size(2, 2, format, ty, false));
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, format as i32, 2, 2, 0, format, ty, Some(data));
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    draw_quad(ctx);
    let out = [pixel(ctx, 0, 0), pixel(ctx, 1, 0), pixel(ctx, 0, 1), pixel(ctx, 1, 1)];
    h.finish();
    out
}

#[test]
fn texture_formats() {
    let rgba: Vec<u8> = (0..16).map(|i| i * 16).collect();
    assert_eq!(
        upload_and_sample(gl::RGBA, gl::UNSIGNED_BYTE, &rgba, 4),
        [[0, 16, 32, 48], [64, 80, 96, 112], [128, 144, 160, 176], [192, 208, 224, 240]]
    );
    // RGB rows of 6 bytes padded to 8 by UNPACK_ALIGNMENT 4.
    let rgb = [10, 20, 30, 40, 50, 60, 0, 0, 70, 80, 90, 100, 110, 120];
    assert_eq!(
        upload_and_sample(gl::RGB, gl::UNSIGNED_BYTE, &rgb, 4),
        [[10, 20, 30, 255], [40, 50, 60, 255], [70, 80, 90, 255], [100, 110, 120, 255]]
    );
    let rgb1 = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    assert_eq!(upload_and_sample(gl::RGB, gl::UNSIGNED_BYTE, &rgb1, 1)[2], [70, 80, 90, 255]);
    let l = [1, 2, 0, 0, 3, 4];
    assert_eq!(
        upload_and_sample(gl::LUMINANCE, gl::UNSIGNED_BYTE, &l, 4),
        [[1, 1, 1, 255], [2, 2, 2, 255], [3, 3, 3, 255], [4, 4, 4, 255]]
    );
    let a = [9, 8, 7, 6];
    assert_eq!(
        upload_and_sample(gl::ALPHA, gl::UNSIGNED_BYTE, &a, 2),
        [[0, 0, 0, 9], [0, 0, 0, 8], [0, 0, 0, 7], [0, 0, 0, 6]]
    );
    let la = [1, 2, 3, 4, 5, 6, 7, 8];
    assert_eq!(upload_and_sample(gl::LUMINANCE_ALPHA, gl::UNSIGNED_BYTE, &la, 4)[3], [7, 7, 7, 8]);
    let p565: Vec<u8> = [0xf800u16, 0x07e0, 0x001f, 0xffff].iter().flat_map(|v| v.to_ne_bytes()).collect();
    assert_eq!(
        upload_and_sample(gl::RGB, gl::UNSIGNED_SHORT_5_6_5, &p565, 4),
        [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 255, 255]]
    );
    let p4444: Vec<u8> = [0xf00fu16, 0x0f0f, 0x00f0, 0x8888].iter().flat_map(|v| v.to_ne_bytes()).collect();
    assert_eq!(
        upload_and_sample(gl::RGBA, gl::UNSIGNED_SHORT_4_4_4_4, &p4444, 4),
        [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 0], [136, 136, 136, 136]]
    );
    let p5551: Vec<u8> = [0xf801u16, 0x07c0, 0x003e, 0x0001].iter().flat_map(|v| v.to_ne_bytes()).collect();
    assert_eq!(
        upload_and_sample(gl::RGBA, gl::UNSIGNED_SHORT_5_5_5_1, &p5551, 4),
        [[255, 0, 0, 255], [0, 255, 0, 0], [0, 0, 255, 0], [0, 0, 0, 255]]
    );
}

#[test]
fn incomplete_texture_samples_black() {
    let mut h = Harness::new(2, 2);
    let ctx = &mut h.ctx;
    texture_program(ctx);
    let mut t = [0];
    ctx.gen_textures(1, &mut t);
    ctx.bind_texture(gl::TEXTURE_2D, t[0]);
    let white = [255u8; 16];
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, 2, 2, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&white));
    // Default min filter needs mipmaps, which are missing.
    ctx.clear_color(0.5, 0.5, 0.5, 0.5);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    draw_quad(ctx);
    assert_px(ctx, 0, 0, [0, 0, 0, 255], 0);
    // Adding level 1 completes it.
    ctx.tex_image_2d(gl::TEXTURE_2D, 1, gl::RGBA as i32, 1, 1, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&white));
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 0, 0, [255, 255, 255, 255], 0);
    // ES 2.0: NPOT with REPEAT is incomplete.
    let npot = [255u8; 3 * 4];
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, 3, 1, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&npot));
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::LINEAR as i32);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 0, 0, [0, 0, 0, 255], 0);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_S, gl::CLAMP_TO_EDGE as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_T, gl::CLAMP_TO_EDGE as i32);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 0, 0, [255, 255, 255, 255], 0);
    h.finish();
}

/// Levels defined out of order and redefined keep their contents.
#[test]
fn level_redefinition_keeps_other_levels() {
    let mut h = Harness::new(1, 1);
    let ctx = &mut h.ctx;
    texture_program(ctx);
    texture(ctx, gl::TEXTURE_2D);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST_MIPMAP_NEAREST as i32);
    let red = [255, 0, 0, 255];
    let green = [0, 255, 0, 255];
    ctx.tex_image_2d(gl::TEXTURE_2D, 1, gl::RGBA as i32, 1, 1, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&green));
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, 4, 4, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&red.repeat(16)));
    // Level 0 is 4x4 so level 1 must be 2x2: incomplete.
    draw_quad(ctx);
    assert_px(ctx, 0, 0, [0, 0, 0, 255], 0);
    // Redefine level 0 as 2x2: now complete, the 1x1 frame samples level 1.
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, 2, 2, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&red.repeat(4)));
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 0, 0, green, 0);
    h.finish();
}

#[test]
fn generate_mipmap_averages() {
    let mut h = Harness::new(1, 1);
    let ctx = &mut h.ctx;
    texture_program(ctx);
    texture(ctx, gl::TEXTURE_2D);
    let data = [
        255, 0, 0, 255, 0, 255, 0, 255, //
        0, 0, 255, 255, 255, 255, 255, 255,
    ];
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, 2, 2, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&data));
    ctx.generate_mipmap(gl::TEXTURE_2D);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST_MIPMAP_NEAREST as i32);
    draw_quad(ctx);
    assert_px(ctx, 0, 0, [128, 128, 128, 255], 1);
    h.finish();
}

/// Render to a texture through an FBO, then sample it: GL row 0 of the FBO
/// is texel row 0 (t = 0).
#[test]
fn render_to_texture_then_sample() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    let tex = texture(ctx, gl::TEXTURE_2D);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, 4, 4, 0, gl::RGBA, gl::UNSIGNED_BYTE, None);
    let mut fb = [0];
    ctx.gen_framebuffers(1, &mut fb);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, fb[0]);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, tex, 0);
    assert_eq!(ctx.check_framebuffer_status(gl::FRAMEBUFFER), gl::FRAMEBUFFER_COMPLETE);
    ctx.viewport(0, 0, 4, 4);
    ctx.clear_color(0.0, 0.0, 1.0, 1.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    solid_program(ctx);
    ctx.uniform_4f(0, 1.0, 0.0, 0.0, 1.0);
    let bottom = [-1.0, -1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 0.0];
    array_buffer(ctx, &bottom);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 0, 0, [255, 0, 0, 255], 0);
    assert_px(ctx, 0, 3, [0, 0, 255, 255], 0);

    ctx.bind_framebuffer(gl::FRAMEBUFFER, 0);
    texture_program(ctx);
    ctx.bind_texture(gl::TEXTURE_2D, tex);
    draw_quad(ctx);
    assert_px(ctx, 0, 0, [255, 0, 0, 255], 0);
    assert_px(ctx, 3, 3, [0, 0, 255, 255], 0);
    h.finish();
}

#[test]
fn renderbuffer_depth_fbo_and_status() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    let mut fb = [0];
    ctx.gen_framebuffers(1, &mut fb);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, fb[0]);
    assert_eq!(
        ctx.check_framebuffer_status(gl::FRAMEBUFFER),
        gl::FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT
    );
    let mut rb = [0; 3];
    ctx.gen_renderbuffers(3, &mut rb);
    ctx.bind_renderbuffer(gl::RENDERBUFFER, rb[0]);
    ctx.renderbuffer_storage(gl::RENDERBUFFER, gl::RGB565, 4, 4);
    ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::RENDERBUFFER, rb[0]);
    ctx.bind_renderbuffer(gl::RENDERBUFFER, rb[1]);
    ctx.renderbuffer_storage(gl::RENDERBUFFER, gl::DEPTH_COMPONENT16, 4, 2);
    ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::DEPTH_ATTACHMENT, gl::RENDERBUFFER, rb[1]);
    assert_eq!(
        ctx.check_framebuffer_status(gl::FRAMEBUFFER),
        gl::FRAMEBUFFER_INCOMPLETE_DIMENSIONS
    );
    ctx.clear(gl::COLOR_BUFFER_BIT);
    assert_eq!(ctx.get_error(), gl::INVALID_FRAMEBUFFER_OPERATION);
    ctx.renderbuffer_storage(gl::RENDERBUFFER, gl::DEPTH_COMPONENT16, 4, 4);
    assert_eq!(ctx.check_framebuffer_status(gl::FRAMEBUFFER), gl::FRAMEBUFFER_COMPLETE);
    assert_eq!(ctx.get_integerv(gl::DEPTH_BITS), vec![16]);
    assert_eq!(ctx.get_integerv(gl::GREEN_BITS), vec![6]);
    ctx.bind_renderbuffer(gl::RENDERBUFFER, rb[2]);
    ctx.renderbuffer_storage(gl::RENDERBUFFER, gl::STENCIL_INDEX8, 4, 4);
    ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::STENCIL_ATTACHMENT, gl::RENDERBUFFER, rb[2]);
    assert_eq!(ctx.check_framebuffer_status(gl::FRAMEBUFFER), gl::FRAMEBUFFER_UNSUPPORTED);
    ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::STENCIL_ATTACHMENT, gl::RENDERBUFFER, 0);

    // Depth works in the FBO, and the RGB565 colour reads back alpha 1.
    solid_program(ctx);
    ctx.enable(gl::DEPTH_TEST);
    ctx.clear_color(0.0, 0.0, 0.0, 0.0);
    ctx.clear(gl::COLOR_BUFFER_BIT | gl::DEPTH_BUFFER_BIT);
    let quads = [
        -1.0, -1.0, -0.5, 1.0, 1.0, -1.0, -0.5, 1.0, -1.0, 1.0, -0.5, 1.0, 1.0, 1.0, -0.5, 1.0, //
        -1.0, -1.0, 0.5, 1.0, 1.0, -1.0, 0.5, 1.0, -1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 0.5, 1.0,
    ];
    array_buffer(ctx, &quads);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 4, gl::FLOAT, false, 0, 0);
    ctx.uniform_4f(0, 1.0, 0.0, 0.0, 0.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.uniform_4f(0, 0.0, 1.0, 0.0, 0.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 4, 4);
    assert_px(ctx, 1, 1, [255, 0, 0, 255], 0);
    h.finish();
}

#[test]
fn copy_tex_image_from_framebuffer() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    ctx.enable(gl::SCISSOR_TEST);
    ctx.clear_color(1.0, 0.0, 0.0, 0.5);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.scissor(0, 2, 4, 2);
    ctx.clear_color(0.0, 1.0, 0.0, 0.5);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.disable(gl::SCISSOR_TEST);
    let tex = texture(ctx, gl::TEXTURE_2D);
    // Rows 1 and 2 of the framebuffer: red below green.
    ctx.copy_tex_image_2d(gl::TEXTURE_2D, 0, gl::RGB, 1, 1, 2, 2, 0);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    ctx.copy_tex_image_2d(gl::TEXTURE_2D, 0, gl::LUMINANCE_ALPHA, 0, 0, 2, 2, 0);
    ctx.copy_tex_image_2d(gl::TEXTURE_2D, 0, gl::RGB, 1, 1, 2, 2, 0);
    ctx.copy_tex_sub_image_2d(gl::TEXTURE_2D, 0, 1, 1, 0, 0, 1, 1);
    ctx.clear_color(0.0, 0.0, 0.0, 0.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    texture_program(ctx);
    ctx.bind_texture(gl::TEXTURE_2D, tex);
    ctx.viewport(0, 0, 2, 2);
    draw_quad(ctx);
    assert_px(ctx, 0, 0, [255, 0, 0, 255], 0);
    assert_px(ctx, 0, 1, [0, 255, 0, 255], 0);
    assert_px(ctx, 1, 1, [255, 0, 0, 255], 0);
    h.finish();
}

#[test]
fn cube_map_faces() {
    let mut h = Harness::new(2, 1);
    let ctx = &mut h.ctx;
    let src = format!(
        "{FIXUP}
struct V {{ @builtin(position) pos: vec4<f32>, @location(0) dir: vec3<f32> }}
@group(0) @binding(1) var t: texture_cube<f32>;
@group(0) @binding(2) var s: sampler;
@vertex fn vs(@location(0) pos: vec4<f32>, @location(1) dir: vec3<f32>) -> V {{ return V(fixup(pos), dir); }}
@fragment fn fs(v: V) -> @location(0) vec4<f32> {{ return textureSample(t, s, v.dir); }}
"
    );
    install(
        ctx,
        linked(
            &src,
            vec![attribute("a_position", GlType::FloatVec4, 0), attribute("a_dir", GlType::FloatVec3, 1)],
            vec![sampler("u_tex", GlType::SamplerCube, 0, 1, 2)],
            0,
        ),
    );
    texture(ctx, gl::TEXTURE_CUBE_MAP);
    for face in 0..6u8 {
        let c = [face * 40, 255 - face * 40, 7, 255];
        ctx.tex_image_2d(
            gl::TEXTURE_CUBE_MAP_POSITIVE_X + face as u32,
            0,
            gl::RGBA as i32,
            1,
            1,
            0,
            gl::RGBA,
            gl::UNSIGNED_BYTE,
            Some(&c),
        );
    }
    // Left half looks down -Y (face 3), right half down +Z (face 4).
    let mut v: Vec<f32> = Vec::new();
    for (x0, dir) in [(-1.0f32, [0.0f32, -1.0, 0.0]), (0.0, [0.0, 0.0, 1.0])] {
        for (x, y) in [(x0, -1.0f32), (x0 + 1.0, -1.0), (x0, 1.0), (x0 + 1.0, 1.0)] {
            v.extend_from_slice(&[x, y]);
            v.extend_from_slice(&dir);
        }
    }
    array_buffer(ctx, &v);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 20, 0);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 3, gl::FLOAT, false, 20, 8);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 4, 4);
    assert_px(ctx, 0, 0, [120, 135, 7, 255], 0);
    assert_px(ctx, 1, 0, [160, 95, 7, 255], 0);
    h.finish();
}

#[test]
fn swap_buffers_flips_to_top_down() {
    let mut h = Harness::new(2, 2);
    let ctx = &mut h.ctx;
    ctx.enable(gl::SCISSOR_TEST);
    ctx.scissor(0, 0, 2, 1);
    ctx.clear_color(1.0, 0.0, 0.0, 1.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    ctx.scissor(0, 1, 2, 1);
    ctx.clear_color(0.0, 0.0, 1.0, 1.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    let back = ctx.read_default_framebuffer();
    assert_eq!(&back[0..4], &[255, 0, 0, 255]);
    ctx.swap_buffers();
    let front = ctx.read_front_buffer();
    assert_eq!(&front[0..4], &[0, 0, 255, 255]);
    assert_eq!(&front[8..12], &[255, 0, 0, 255]);
    h.finish();
}

#[test]
fn default_texture_object() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    texture_program(ctx);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, 1, 1, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&[0, 255, 0, 255]));
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    assert_eq!(ctx.get_integerv(gl::TEXTURE_BINDING_2D), vec![0]);
    draw_quad(ctx);
    assert_px(ctx, 1, 1, [0, 255, 0, 255], 0);

    let mut t = [0];
    ctx.gen_textures(1, &mut t);
    ctx.bind_texture(gl::TEXTURE_2D, t[0]);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, 1, 1, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&[255, 0, 0, 255]));
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, [255, 0, 0, 255], 0);
    ctx.delete_textures(1, &t);
    assert_eq!(ctx.get_integerv(gl::TEXTURE_BINDING_2D), vec![0]);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, [0, 255, 0, 255], 0);
    h.finish();
}

#[test]
fn deleted_attachment_keeps_name_and_rgb8_renderbuffer() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    let mut fbo = [0];
    let mut rb = [0];
    ctx.gen_framebuffers(1, &mut fbo);
    ctx.gen_renderbuffers(1, &mut rb);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, fbo[0]);
    ctx.bind_renderbuffer(gl::RENDERBUFFER, rb[0]);
    ctx.renderbuffer_storage(gl::RENDERBUFFER, gl::RGB8_OES, 4, 4);
    ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::RENDERBUFFER, rb[0]);
    assert_eq!(ctx.check_framebuffer_status(gl::FRAMEBUFFER), gl::FRAMEBUFFER_COMPLETE);
    ctx.clear_color(1.0, 0.0, 0.0, 0.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    assert_px(ctx, 1, 1, [255, 0, 0, 255], 0);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, 0);
    ctx.delete_renderbuffers(1, &rb);
    assert!(!ctx.is_renderbuffer(rb[0]));
    ctx.bind_framebuffer(gl::FRAMEBUFFER, fbo[0]);
    let name = ctx.get_framebuffer_attachment_parameteriv(
        gl::FRAMEBUFFER,
        gl::COLOR_ATTACHMENT0,
        gl::FRAMEBUFFER_ATTACHMENT_OBJECT_NAME,
    );
    assert_eq!(name, Some(rb[0] as i32));
    assert_px(ctx, 1, 1, [255, 0, 0, 255], 0);
    h.finish();
}

#[test]
fn bgra_texture_upload() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    texture_program(ctx);
    texture(ctx, gl::TEXTURE_2D);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::BGRA_EXT as i32, 1, 1, 0, gl::BGRA_EXT, gl::UNSIGNED_BYTE, Some(&[255, 128, 0, 255]));
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    draw_quad(ctx);
    assert_px(ctx, 1, 1, [0, 128, 255, 255], 0);
    h.finish();
}
