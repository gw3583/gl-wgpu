//! Tests that need the real GLSL frontend: shaders go through
//! `shader_source`, `compile_shader` and `link_program`.

mod common;

use common::*;
use gl_wgpu_core::gl;

const VS: &str = "
attribute vec4 a_position;
attribute vec2 a_uv;
varying vec2 v_uv;
void main() { v_uv = a_uv; gl_Position = a_position; }
";

#[test]
fn uniform_color_and_orientation() {
    let mut h = Harness::new(16, 16);
    let ctx = &mut h.ctx;
    let p = glsl_program(
        ctx,
        VS,
        "precision mediump float;
         uniform vec4 u_top;
         uniform vec4 u_bottom;
         varying vec2 v_uv;
         void main() { gl_FragColor = v_uv.y > 0.5 ? u_top : u_bottom; }",
        &["a_position", "a_uv"],
    );
    let top = ctx.get_uniform_location(p, "u_top");
    let bottom = ctx.get_uniform_location(p, "u_bottom");
    assert!(top >= 0 && bottom >= 0 && top != bottom);
    ctx.uniform_4f(top, 1.0, 0.0, 0.0, 1.0);
    ctx.uniform_4f(bottom, 0.0, 0.0, 1.0, 1.0);
    draw_quad(ctx);
    assert_px(ctx, 8, 15, [255, 0, 0, 255], 0);
    assert_px(ctx, 8, 0, [0, 0, 255, 255], 0);
    h.finish();
}

#[test]
fn frag_coord_and_front_facing() {
    let mut h = Harness::new(16, 16);
    let ctx = &mut h.ctx;
    glsl_program(
        ctx,
        VS,
        "precision mediump float;
         void main() {
             float low = gl_FragCoord.y < 8.0 ? 1.0 : 0.0;
             float front = gl_FrontFacing ? 1.0 : 0.0;
             gl_FragColor = vec4(low, front, gl_FragCoord.x < 8.0 ? 1.0 : 0.0, 1.0);
         }",
        &["a_position", "a_uv"],
    );
    draw_quad(ctx);
    assert_px(ctx, 0, 0, [255, 255, 255, 255], 0);
    assert_px(ctx, 15, 15, [0, 255, 0, 255], 0);
    ctx.front_face(gl::CW);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 15, 0, [255, 0, 0, 255], 0);
    h.finish();
}

#[test]
fn texture_sampling_and_uniform_arrays() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    let p = glsl_program(
        ctx,
        VS,
        "precision mediump float;
         uniform sampler2D u_tex;
         uniform vec4 u_scale[2];
         uniform mat2 u_m;
         varying vec2 v_uv;
         void main() {
             vec2 uv = u_m * v_uv;
             gl_FragColor = texture2D(u_tex, uv) * u_scale[0] + u_scale[1];
         }",
        &["a_position", "a_uv"],
    );
    let texels: [u8; 16] = [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255];
    let mut t = [0];
    ctx.gen_textures(1, &mut t);
    ctx.active_texture(gl::TEXTURE0 + 3);
    ctx.bind_texture(gl::TEXTURE_2D, t[0]);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, 2, 2, 0, gl::RGBA, gl::UNSIGNED_BYTE, Some(&texels));
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
    let tex = ctx.get_uniform_location(p, "u_tex");
    let bias = ctx.get_uniform_location(p, "u_scale[1]");
    let m = ctx.get_uniform_location(p, "u_m");
    ctx.uniform_1i(tex, 3);
    let scale = ctx.get_uniform_location(p, "u_scale");
    assert_eq!(ctx.get_uniform_location(p, "u_scale[0]"), scale);
    ctx.uniform_4fv(scale, 2, &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    ctx.uniform_4f(bias, 0.0, 0.0, 0.0, 0.0);
    ctx.uniform_matrix_2fv(m, 1, false, &[1.0, 0.0, 0.0, 1.0]);
    draw_quad(ctx);
    assert_px(ctx, 0, 0, [255, 0, 0, 255], 0);
    assert_px(ctx, 3, 0, [0, 255, 0, 255], 0);
    assert_px(ctx, 0, 3, [0, 0, 255, 255], 0);
    // Swap u and v through the matrix and add a bias through the array.
    ctx.uniform_matrix_2fv(m, 1, false, &[0.0, 1.0, 1.0, 0.0]);
    ctx.uniform_4f(bias, 0.0, 0.0, 0.0, -1.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 3, 0, [0, 0, 255, 0], 0);
    assert_px(ctx, 0, 3, [0, 255, 0, 0], 0);
    h.finish();
}

#[test]
fn depth_from_gl_position() {
    let mut h = Harness::with_config(gl_wgpu_core::FramebufferConfig {
        depth_bits: 24,
        ..gl_wgpu_core::FramebufferConfig::rgba8(4, 4)
    });
    let ctx = &mut h.ctx;
    let p = glsl_program(
        ctx,
        "attribute vec4 a_position;
         uniform float u_z;
         void main() { gl_Position = vec4(a_position.xy, u_z, 1.0); }",
        "precision mediump float;
         uniform vec4 u_color;
         void main() { gl_FragColor = u_color; }",
        &["a_position"],
    );
    ctx.enable(gl::DEPTH_TEST);
    ctx.clear(gl::COLOR_BUFFER_BIT | gl::DEPTH_BUFFER_BIT);
    let z = ctx.get_uniform_location(p, "u_z");
    let color = ctx.get_uniform_location(p, "u_color");
    array_buffer(ctx, &QUAD);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 16, 0);
    // Near plane is z = -1 in GL clip space.
    ctx.uniform_1f(z, -0.5);
    ctx.uniform_4f(color, 1.0, 0.0, 0.0, 1.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.uniform_1f(z, 0.5);
    ctx.uniform_4f(color, 0.0, 1.0, 0.0, 1.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, [255, 0, 0, 255], 0);
    ctx.uniform_1f(z, -0.9);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, [0, 255, 0, 255], 0);
    h.finish();
}

#[test]
fn compile_and_link_failures() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    let s = ctx.create_shader(gl::FRAGMENT_SHADER);
    ctx.shader_source(s, 1, &[b"void main() { gl_FragColor = undefined_thing; }"]);
    ctx.compile_shader(s);
    assert_eq!(ctx.get_shaderiv(s, gl::COMPILE_STATUS), Some(0));
    assert!(!ctx.get_shader_info_log(s).unwrap_or_default().is_empty());

    let vs = ctx.create_shader(gl::VERTEX_SHADER);
    ctx.shader_source(vs, 1, &[b"varying vec4 v; void main() { gl_Position = vec4(0.0); }"]);
    ctx.compile_shader(vs);
    let fs = ctx.create_shader(gl::FRAGMENT_SHADER);
    ctx.shader_source(fs, 1, &[b"precision mediump float; varying vec3 v; void main() { gl_FragColor = vec4(v, 1.0); }"]);
    ctx.compile_shader(fs);
    assert_eq!(ctx.get_shaderiv(vs, gl::COMPILE_STATUS), Some(1));
    assert_eq!(ctx.get_shaderiv(fs, gl::COMPILE_STATUS), Some(1));
    let p = ctx.create_program();
    ctx.attach_shader(p, vs);
    ctx.attach_shader(p, fs);
    ctx.link_program(p);
    assert_eq!(ctx.get_programiv(p, gl::LINK_STATUS), Some(0));
    ctx.use_program(p);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    h.finish();
}

fn depth_harness() -> Harness {
    Harness::with_config(gl_wgpu_core::FramebufferConfig {
        depth_bits: 24,
        ..gl_wgpu_core::FramebufferConfig::rgba8(4, 4)
    })
}

const Z_VS: &str = "attribute vec4 a_position;
uniform float u_z;
void main() { gl_Position = vec4(a_position.xy, u_z, 1.0); }";

const COLOR_FS: &str = "precision mediump float;
uniform vec4 u_color;
void main() { gl_FragColor = u_color; }";

fn draw_at(ctx: &mut gl_wgpu_core::Context, p: u32, z: f32, color: [f32; 4]) {
    let zl = ctx.get_uniform_location(p, "u_z");
    let cl = ctx.get_uniform_location(p, "u_color");
    ctx.uniform_1f(zl, z);
    ctx.uniform_4f(cl, color[0], color[1], color[2], color[3]);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
}

#[test]
fn reversed_depth_range() {
    let mut h = depth_harness();
    let ctx = &mut h.ctx;
    let p = glsl_program(ctx, Z_VS, COLOR_FS, &["a_position"]);
    array_buffer(ctx, &QUAD);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 16, 0);
    ctx.enable(gl::DEPTH_TEST);
    ctx.depth_rangef(1.0, 0.0);
    ctx.clear(gl::COLOR_BUFFER_BIT | gl::DEPTH_BUFFER_BIT);
    // Window depth is 1 - (z + 1) / 2: larger clip z is nearer.
    draw_at(ctx, p, -0.5, [1.0, 0.0, 0.0, 1.0]);
    draw_at(ctx, p, 0.5, [0.0, 1.0, 0.0, 1.0]);
    draw_at(ctx, p, -0.9, [0.0, 0.0, 1.0, 1.0]);
    assert_px(ctx, 1, 1, [0, 255, 0, 255], 0);
    // Polygon offset still moves window depth in the same direction.
    ctx.enable(gl::POLYGON_OFFSET_FILL);
    ctx.polygon_offset(0.0, 100.0);
    draw_at(ctx, p, 0.5, [1.0, 0.0, 0.0, 1.0]);
    assert_px(ctx, 1, 1, [0, 255, 0, 255], 0);
    ctx.polygon_offset(0.0, -100.0);
    draw_at(ctx, p, 0.5, [0.0, 0.0, 1.0, 1.0]);
    assert_px(ctx, 1, 1, [0, 0, 255, 255], 0);
    h.finish();
}

#[test]
fn gl_depth_range_uniform() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    glsl_program(
        ctx,
        VS,
        "precision mediump float;
         void main() { gl_FragColor = vec4(gl_DepthRange.near, gl_DepthRange.far, gl_DepthRange.diff, 1.0); }",
        &["a_position", "a_uv"],
    );
    ctx.depth_rangef(0.25, 0.75);
    draw_quad(ctx);
    assert_px(ctx, 1, 1, [64, 191, 128, 255], 1);
    ctx.depth_rangef(1.0, 0.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, [255, 0, 0, 255], 1);
    h.finish();
}

#[test]
fn aliased_attributes() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    let p = ctx.create_program();
    let src = [
        (gl::VERTEX_SHADER, "attribute vec4 a_position;
            attribute vec4 a_one;
            attribute vec4 a_two;
            uniform bool u_first;
            varying vec4 v_color;
            void main() { gl_Position = a_position; if (u_first) v_color = a_one; else v_color = a_two; }"),
        (gl::FRAGMENT_SHADER, "precision mediump float; varying vec4 v_color; void main() { gl_FragColor = v_color; }"),
    ];
    for (ty, s) in src {
        let sh = ctx.create_shader(ty);
        ctx.shader_source(sh, 1, &[s.as_bytes()]);
        ctx.compile_shader(sh);
        ctx.attach_shader(p, sh);
    }
    ctx.bind_attrib_location(p, 1, "a_position");
    ctx.bind_attrib_location(p, 0, "a_one");
    ctx.bind_attrib_location(p, 0, "a_two");
    ctx.link_program(p);
    assert_eq!(ctx.get_programiv(p, gl::LINK_STATUS), Some(1), "{:?}", ctx.get_program_info_log(p));
    assert_eq!(ctx.get_programiv(p, gl::ACTIVE_ATTRIBUTES), Some(3));
    assert_eq!(ctx.get_attrib_location(p, "a_one"), 0);
    assert_eq!(ctx.get_attrib_location(p, "a_two"), 0);
    ctx.use_program(p);
    array_buffer(ctx, &QUAD);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 2, gl::FLOAT, false, 16, 0);
    ctx.vertex_attrib_4f(0, 0.0, 1.0, 0.0, 1.0);
    let first = ctx.get_uniform_location(p, "u_first");
    ctx.uniform_1i(first, 1);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, [0, 255, 0, 255], 0);
    ctx.uniform_1i(first, 0);
    ctx.vertex_attrib_4f(0, 0.0, 0.0, 1.0, 1.0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, [0, 0, 255, 255], 0);
    h.finish();
}

#[test]
fn polygon_offset_one_unit_depth16() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    let mut fbo = [0];
    let mut rbs = [0; 2];
    ctx.gen_framebuffers(1, &mut fbo);
    ctx.gen_renderbuffers(2, &mut rbs);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, fbo[0]);
    ctx.bind_renderbuffer(gl::RENDERBUFFER, rbs[0]);
    ctx.renderbuffer_storage(gl::RENDERBUFFER, gl::RGBA4, 16, 16);
    ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::RENDERBUFFER, rbs[0]);
    ctx.bind_renderbuffer(gl::RENDERBUFFER, rbs[1]);
    ctx.renderbuffer_storage(gl::RENDERBUFFER, gl::DEPTH_COMPONENT16, 16, 16);
    ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::DEPTH_ATTACHMENT, gl::RENDERBUFFER, rbs[1]);
    assert_eq!(ctx.check_framebuffer_status(gl::FRAMEBUFFER), gl::FRAMEBUFFER_COMPLETE);
    ctx.viewport(0, 0, 16, 16);
    let p = glsl_program(ctx, Z_VS, COLOR_FS, &["a_position"]);
    array_buffer(ctx, &QUAD);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 16, 0);
    ctx.clear(gl::COLOR_BUFFER_BIT | gl::DEPTH_BUFFER_BIT);
    ctx.enable(gl::DEPTH_TEST);
    ctx.enable(gl::POLYGON_OFFSET_FILL);
    draw_at(ctx, p, 0.0, [1.0, 1.0, 1.0, 1.0]);
    ctx.polygon_offset(0.0, -1.0);
    draw_at(ctx, p, 0.0, [0.0, 1.0, 0.0, 1.0]);
    assert_px(ctx, 8, 8, [0, 255, 0, 255], 0);
    ctx.clear(gl::COLOR_BUFFER_BIT | gl::DEPTH_BUFFER_BIT);
    ctx.polygon_offset(0.0, 1.0);
    draw_at(ctx, p, 0.0, [1.0, 1.0, 1.0, 1.0]);
    ctx.polygon_offset(0.0, 0.0);
    draw_at(ctx, p, 0.0, [1.0, 1.0, 0.0, 1.0]);
    assert_px(ctx, 8, 8, [255, 255, 0, 255], 0);
    h.finish();
}
