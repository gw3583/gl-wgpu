//! GL error semantics, and a fuzz test that drives random entry points with
//! random arguments and checks that nothing panics or reaches wgpu
//! unvalidated.

mod common;

use common::*;
use gl_wgpu_core::{gl, Context};

#[track_caller]
fn expect(ctx: &mut Context, err: u32) {
    assert_eq!(ctx.get_error(), err, "expected {err:#x}");
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
}

#[test]
fn first_error_wins() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    ctx.enable(0x1234);
    ctx.line_width(-1.0);
    expect(ctx, gl::INVALID_ENUM);
    h.finish();
}

#[test]
fn object_errors() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    ctx.gen_buffers(-1, &mut []);
    expect(ctx, gl::INVALID_VALUE);
    ctx.bind_buffer(gl::TEXTURE_2D, 1);
    expect(ctx, gl::INVALID_ENUM);
    ctx.buffer_data(gl::ARRAY_BUFFER, 4, None, gl::STATIC_DRAW);
    expect(ctx, gl::INVALID_OPERATION);
    ctx.buffer_sub_data(gl::ARRAY_BUFFER, 0, 4, &[]);
    expect(ctx, gl::INVALID_OPERATION);
    let mut b = [0];
    ctx.gen_buffers(1, &mut b);
    assert!(!ctx.is_buffer(b[0]));
    ctx.bind_buffer(gl::ARRAY_BUFFER, b[0]);
    assert!(ctx.is_buffer(b[0]));
    ctx.buffer_data(gl::ARRAY_BUFFER, -1, None, gl::STATIC_DRAW);
    expect(ctx, gl::INVALID_VALUE);
    ctx.buffer_data(gl::ARRAY_BUFFER, 4, None, 0);
    expect(ctx, gl::INVALID_ENUM);
    ctx.buffer_data(gl::ARRAY_BUFFER, 8, None, gl::DYNAMIC_DRAW);
    ctx.buffer_sub_data(gl::ARRAY_BUFFER, 6, 4, &[0; 4]);
    expect(ctx, gl::INVALID_VALUE);
    assert_eq!(ctx.get_buffer_parameteriv(gl::ARRAY_BUFFER, gl::BUFFER_SIZE), Some(8));
    assert_eq!(ctx.get_buffer_parameteriv(gl::ARRAY_BUFFER, gl::BUFFER_USAGE), Some(gl::DYNAMIC_DRAW as i32));
    ctx.delete_buffers(1, &b);
    assert_eq!(ctx.get_integerv(gl::ARRAY_BUFFER_BINDING), vec![0]);

    let mut t = [0];
    ctx.gen_textures(1, &mut t);
    ctx.bind_texture(gl::TEXTURE_2D, t[0]);
    ctx.bind_texture(gl::TEXTURE_CUBE_MAP, t[0]);
    expect(ctx, gl::INVALID_OPERATION);
    ctx.tex_image_2d(0x806F, 0, gl::RGBA as i32, 1, 1, 0, gl::RGBA, gl::UNSIGNED_BYTE, None);
    expect(ctx, gl::INVALID_ENUM);
    ctx.tex_image_2d(gl::TEXTURE_2D, -1, gl::RGBA as i32, 1, 1, 0, gl::RGBA, gl::UNSIGNED_BYTE, None);
    expect(ctx, gl::INVALID_VALUE);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, 1, 1, 1, gl::RGBA, gl::UNSIGNED_BYTE, None);
    expect(ctx, gl::INVALID_VALUE);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGB as i32, 1, 1, 0, gl::RGBA, gl::UNSIGNED_BYTE, None);
    expect(ctx, gl::INVALID_OPERATION);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGB as i32, 1, 1, 0, gl::RGB, gl::UNSIGNED_SHORT_4_4_4_4, None);
    expect(ctx, gl::INVALID_OPERATION);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, 0x1234, 1, 1, 0, gl::RGB, gl::UNSIGNED_BYTE, None);
    expect(ctx, gl::INVALID_VALUE);
    ctx.tex_sub_image_2d(gl::TEXTURE_2D, 0, 0, 0, 1, 1, gl::RGBA, gl::UNSIGNED_BYTE, &[0; 4]);
    expect(ctx, gl::INVALID_OPERATION);
    let mut c = [0];
    ctx.gen_textures(1, &mut c);
    ctx.bind_texture(gl::TEXTURE_CUBE_MAP, c[0]);
    ctx.tex_image_2d(gl::TEXTURE_CUBE_MAP_POSITIVE_X, 0, gl::RGBA as i32, 2, 1, 0, gl::RGBA, gl::UNSIGNED_BYTE, None);
    expect(ctx, gl::INVALID_VALUE);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::LINEAR_MIPMAP_LINEAR as i32);
    expect(ctx, gl::INVALID_ENUM);
    ctx.generate_mipmap(gl::TEXTURE_2D);
    expect(ctx, gl::INVALID_OPERATION);

    let mut fb = [0];
    ctx.gen_framebuffers(1, &mut fb);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, t[0], 0);
    expect(ctx, gl::INVALID_OPERATION);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, fb[0]);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, t[0], 1);
    expect(ctx, gl::INVALID_VALUE);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, t[0], 0);
    assert_eq!(
        ctx.check_framebuffer_status(gl::FRAMEBUFFER),
        gl::FRAMEBUFFER_INCOMPLETE_ATTACHMENT
    );
    assert_eq!(
        ctx.get_framebuffer_attachment_parameteriv(
            gl::FRAMEBUFFER,
            gl::COLOR_ATTACHMENT0,
            gl::FRAMEBUFFER_ATTACHMENT_OBJECT_NAME
        ),
        Some(t[0] as i32)
    );
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    expect(ctx, gl::INVALID_FRAMEBUFFER_OPERATION);
    let mut px = [0u8; 4];
    ctx.read_pixels(0, 0, 1, 1, gl::RGBA, gl::UNSIGNED_BYTE, &mut px);
    expect(ctx, gl::INVALID_FRAMEBUFFER_OPERATION);
    ctx.delete_textures(1, &t);
    assert_eq!(
        ctx.get_framebuffer_attachment_parameteriv(
            gl::FRAMEBUFFER,
            gl::COLOR_ATTACHMENT0,
            gl::FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE
        ),
        Some(gl::NONE as i32)
    );
    ctx.bind_framebuffer(gl::FRAMEBUFFER, 0);
    ctx.read_pixels(0, 0, 1, 1, gl::RGB, gl::UNSIGNED_BYTE, &mut px);
    expect(ctx, gl::INVALID_OPERATION);
    ctx.read_pixels(0, 0, 1, 1, 0x1234, gl::UNSIGNED_BYTE, &mut px);
    expect(ctx, gl::INVALID_ENUM);
    h.finish();
}

#[test]
fn program_and_uniform_errors() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    ctx.uniform_1f(0, 1.0);
    expect(ctx, gl::INVALID_OPERATION);
    let s = ctx.create_shader(gl::VERTEX_SHADER);
    let p = ctx.create_program();
    ctx.use_program(p);
    expect(ctx, gl::INVALID_OPERATION);
    ctx.attach_shader(s, p);
    expect(ctx, gl::INVALID_OPERATION);
    ctx.attach_shader(p, s);
    ctx.attach_shader(p, s);
    expect(ctx, gl::INVALID_OPERATION);
    ctx.get_programiv(12345, gl::LINK_STATUS);
    expect(ctx, gl::INVALID_VALUE);
    ctx.link_program(p);
    assert_eq!(ctx.get_programiv(p, gl::LINK_STATUS), Some(0));
    assert!(ctx.get_programiv(p, gl::INFO_LOG_LENGTH).unwrap() > 0);
    ctx.delete_shader(s);
    assert!(ctx.is_shader(s));
    assert_eq!(ctx.get_shaderiv(s, gl::DELETE_STATUS), Some(1));
    ctx.detach_shader(p, s);
    assert!(!ctx.is_shader(s));
    ctx.get_uniform_location(p, "x");
    expect(ctx, gl::INVALID_OPERATION);

    let p = solid_program(ctx);
    assert_eq!(ctx.get_uniform_location(p, "u_color"), 0);
    assert_eq!(ctx.get_uniform_location(p, "nope"), -1);
    assert_eq!(ctx.get_attrib_location(p, "a_position"), 0);
    ctx.uniform_1f(-1, 1.0);
    expect(ctx, gl::NO_ERROR);
    ctx.uniform_1f(0, 1.0);
    expect(ctx, gl::INVALID_OPERATION);
    ctx.uniform_4i(0, 1, 1, 1, 1);
    expect(ctx, gl::INVALID_OPERATION);
    ctx.uniform_4fv(0, 2, &[0.0; 8]);
    expect(ctx, gl::INVALID_OPERATION);
    ctx.uniform_4fv(0, 1, &[0.0; 2]);
    expect(ctx, gl::INVALID_VALUE);
    ctx.uniform_4f(7, 1.0, 1.0, 1.0, 1.0);
    expect(ctx, gl::INVALID_OPERATION);
    let info = ctx.get_active_uniform(p, 0).unwrap();
    assert_eq!((info.name.as_str(), info.size, info.ty), ("u_color", 1, gl::FLOAT_VEC4));
    ctx.get_active_uniform(p, 1);
    expect(ctx, gl::INVALID_VALUE);

    let t = texture_program(ctx);
    ctx.uniform_1i(0, 99);
    expect(ctx, gl::INVALID_VALUE);
    ctx.uniform_1f(0, 1.0);
    expect(ctx, gl::INVALID_OPERATION);
    ctx.uniform_1i(0, 3);
    assert_eq!(ctx.get_uniformiv(t, 0), vec![3]);
    ctx.uniform_matrix_2fv(0, 1, true, &[0.0; 4]);
    expect(ctx, gl::INVALID_VALUE);
    ctx.draw_arrays(0x77, 0, 3);
    expect(ctx, gl::INVALID_ENUM);
    ctx.draw_arrays(gl::TRIANGLES, 0, -1);
    expect(ctx, gl::INVALID_VALUE);
    ctx.draw_elements(gl::TRIANGLES, 3, gl::UNSIGNED_INT, 0);
    expect(ctx, gl::INVALID_ENUM);
    h.finish();
}

#[test]
fn state_queries() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    assert_eq!(ctx.get_integerv(gl::VIEWPORT), vec![0, 0, 4, 4]);
    assert_eq!(ctx.get_integerv(gl::STENCIL_WRITEMASK), vec![-1]);
    assert_eq!(ctx.get_booleanv(gl::COLOR_WRITEMASK), vec![true; 4]);
    ctx.clear_color(1.0, 0.0, 0.5, 0.0);
    assert_eq!(ctx.get_floatv(gl::COLOR_CLEAR_VALUE), vec![1.0, 0.0, 0.5, 0.0]);
    assert_eq!(ctx.get_integerv(gl::COLOR_CLEAR_VALUE)[0], i32::MAX);
    assert_eq!(ctx.get_integerv(gl::DEPTH_BITS), vec![24]);
    assert_eq!(ctx.get_integerv(gl::STENCIL_BITS), vec![8]);
    assert!(ctx.get_string(gl::VERSION).unwrap().starts_with("OpenGL ES 2.0"));
    let ext = ctx.get_string(gl::EXTENSIONS).unwrap();
    for e in ["GL_OES_rgb8_rgba8", "GL_EXT_texture_format_BGRA8888", "GL_EXT_debug_marker"] {
        assert!(ext.split(' ').any(|x| x == e), "{e} missing from {ext}");
    }
    ctx.push_group_marker_ext("group");
    ctx.insert_event_marker_ext("event");
    ctx.pop_group_marker_ext();
    expect(ctx, gl::NO_ERROR);
    assert!(ctx.get_integerv(gl::MAX_TEXTURE_SIZE)[0] >= 2048);
    assert!(ctx.get_integerv(gl::MAX_VERTEX_ATTRIBS)[0] >= 8);
    assert!(ctx.get_integerv(gl::MAX_COMBINED_TEXTURE_IMAGE_UNITS)[0] >= 8);
    ctx.get_integerv(0xffff);
    expect(ctx, gl::INVALID_ENUM);
    ctx.pixel_storei(gl::UNPACK_ALIGNMENT, 3);
    expect(ctx, gl::INVALID_VALUE);
    ctx.active_texture(gl::TEXTURE0 + 1000);
    expect(ctx, gl::INVALID_ENUM);
    let p = ctx.get_shader_precision_format(gl::FRAGMENT_SHADER, gl::HIGH_FLOAT).unwrap();
    assert_eq!(p.precision, 23);
    h.finish();
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }

    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.next() as usize % v.len()]
    }

    fn int(&mut self) -> i32 {
        self.pick(&[-1, 0, 1, 2, 3, 4, 7, 64, 100000, i32::MIN, i32::MAX])
    }

    fn enm(&mut self) -> u32 {
        self.pick(&[
            0,
            gl::TEXTURE_2D,
            gl::TEXTURE_CUBE_MAP,
            gl::TEXTURE_CUBE_MAP_NEGATIVE_Z,
            gl::RGBA,
            gl::RGB,
            gl::ALPHA,
            gl::LUMINANCE,
            gl::UNSIGNED_BYTE,
            gl::UNSIGNED_SHORT,
            gl::UNSIGNED_SHORT_5_6_5,
            gl::FLOAT,
            gl::FIXED,
            gl::TRIANGLES,
            gl::TRIANGLE_FAN,
            gl::LINE_LOOP,
            gl::POINTS,
            gl::FRAMEBUFFER,
            gl::RENDERBUFFER,
            gl::COLOR_ATTACHMENT0,
            gl::DEPTH_ATTACHMENT,
            gl::STENCIL_ATTACHMENT,
            gl::DEPTH_COMPONENT16,
            gl::STENCIL_INDEX8,
            gl::RGBA4,
            gl::RGB565,
            gl::DEPTH24_STENCIL8,
            gl::ARRAY_BUFFER,
            gl::ELEMENT_ARRAY_BUFFER,
            gl::LINEAR,
            gl::NEAREST_MIPMAP_LINEAR,
            gl::TEXTURE_MIN_FILTER,
            gl::BLEND,
            gl::DEPTH_TEST,
            gl::STENCIL_TEST,
            gl::SCISSOR_TEST,
            gl::CULL_FACE,
            gl::POLYGON_OFFSET_FILL,
            gl::FRONT_AND_BACK,
            gl::CONSTANT_ALPHA,
            gl::SRC_ALPHA_SATURATE,
            gl::INCR_WRAP,
            0xffff_ffff,
        ])
    }
}

/// Random entry points with random, mostly invalid, arguments against a
/// context with a real program bound.
#[test]
fn fuzz_entry_points() {
    let mut h = Harness::new(8, 8);
    let ctx = &mut h.ctx;
    let mut r = Rng(0x9e3779b97f4a7c15);
    let progs = [solid_program(ctx), texture_program(ctx), color_program(ctx)];
    let data = vec![0x3fu8; 4096];
    let mut out = vec![0u8; 1 << 16];
    for _ in 0..20000 {
        let name = r.pick(&[0u32, 1, 2, 3, 4, 5]);
        let (a, b, c, d) = (r.int(), r.int(), r.int(), r.int());
        let slice = &data[..(r.next() as usize % data.len())];
        match r.next() % 40 {
            0 => ctx.bind_texture(r.enm(), name),
            1 => ctx.tex_image_2d(r.enm(), a.clamp(-1, 3), r.enm() as i32, b.clamp(-1, 9), c.clamp(-1, 9), 0, r.enm(), r.enm(), Some(slice)),
            2 => ctx.tex_sub_image_2d(r.enm(), a.clamp(-1, 3), b, c, d.clamp(-1, 9), 2, r.enm(), r.enm(), slice),
            3 => ctx.tex_parameteri(r.enm(), r.enm(), r.enm() as i32),
            4 => ctx.generate_mipmap(r.enm()),
            5 => ctx.bind_buffer(r.enm(), name),
            6 => ctx.buffer_data(r.enm(), a as isize, Some(slice).filter(|s| s.len() >= a.max(0) as usize), r.pick(&[gl::STATIC_DRAW, 0])),
            7 => ctx.buffer_sub_data(r.enm(), a as isize, b as isize, slice),
            8 => ctx.vertex_attrib_pointer(r.next() % 3, a, r.enm(), r.next() % 2 == 0, b, r.next() as usize % 64),
            9 => ctx.enable_vertex_attrib_array(r.next() % 3),
            10 => ctx.disable_vertex_attrib_array(r.next() % 3),
            11 | 12 | 13 => ctx.draw_arrays(r.enm() % 8, a.clamp(-1, 50), b.clamp(-1, 50)),
            14 | 15 => ctx.draw_elements(r.enm() % 8, a.clamp(-1, 50), r.enm(), r.next() as usize % 64),
            16 => ctx.bind_framebuffer(r.enm(), name),
            17 => ctx.framebuffer_texture_2d(r.enm(), r.enm(), r.enm(), name, a.clamp(-1, 1)),
            18 => ctx.framebuffer_renderbuffer(r.enm(), r.enm(), r.enm(), name),
            19 => ctx.bind_renderbuffer(r.enm(), name),
            20 => ctx.renderbuffer_storage(r.enm(), r.enm(), a.clamp(-1, 9), b.clamp(-1, 9)),
            21 => ctx.clear(r.pick(&[gl::COLOR_BUFFER_BIT, gl::DEPTH_BUFFER_BIT | gl::STENCIL_BUFFER_BIT, 0x4500, 1])),
            22 => ctx.enable(r.enm()),
            23 => ctx.disable(r.enm()),
            24 => ctx.blend_func(r.enm(), r.enm()),
            25 => ctx.stencil_op(r.enm(), r.enm(), r.enm()),
            26 => ctx.viewport(a, b, c, d),
            27 => ctx.scissor(a, b, c, d),
            28 => ctx.depth_rangef(a as f32 / 3.0, b as f32 / 3.0),
            29 => ctx.polygon_offset(a as f32, b as f32),
            30 => ctx.use_program(r.pick(&progs)),
            31 => ctx.uniform_4f(a.clamp(-1, 2), 0.5, 0.25, 1.0, 0.5),
            32 => ctx.uniform_1i(a.clamp(-1, 2), b),
            33 => {
                let n = ctx.client_image_size(a.clamp(-1, 9), b.clamp(-1, 9), r.enm(), r.enm(), true);
                ctx.read_pixels(c, d, a.clamp(-1, 9), b.clamp(-1, 9), gl::RGBA, gl::UNSIGNED_BYTE, &mut out[..n]);
            }
            34 => ctx.copy_tex_image_2d(r.enm(), 0, r.enm(), a, b, c.clamp(-1, 9), d.clamp(-1, 9), 0),
            35 => ctx.copy_tex_sub_image_2d(r.enm(), 0, a, b, c, d, 2, 2),
            36 => ctx.delete_textures(1, &[name]),
            37 => ctx.delete_buffers(1, &[name]),
            38 => ctx.delete_renderbuffers(1, &[name]),
            _ => ctx.cull_face(r.enm()),
        }
    }
    while ctx.get_error() != gl::NO_ERROR {}
    h.finish();
}
