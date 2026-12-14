mod common;

use common::*;
use gl_wgpu_core::gl;

#[test]
fn version_strings_and_extension_queries() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    assert_eq!(ctx.get_string(gl::VERSION).unwrap(), "OpenGL ES 3.0 gl-wgpu");
    assert!(ctx.get_string(gl::SHADING_LANGUAGE_VERSION).unwrap().starts_with("OpenGL ES GLSL ES 3.00"));
    assert_eq!(ctx.get_integerv(gl::MAJOR_VERSION), vec![3]);
    assert_eq!(ctx.get_integerv(gl::MINOR_VERSION), vec![0]);
    let n = ctx.get_integerv(gl::NUM_EXTENSIONS)[0];
    let all = ctx.get_string(gl::EXTENSIONS).unwrap();
    let listed: Vec<String> = (0..n as u32).map(|i| ctx.get_stringi(gl::EXTENSIONS, i).unwrap()).collect();
    assert_eq!(listed.join(" "), all);
    // Unsized depth textures are accepted in ES 3.0, so the extension is listed.
    assert!(listed.iter().any(|e| e == "GL_OES_depth_texture"));
    assert_eq!(ctx.get_stringi(gl::EXTENSIONS, n as u32), None);
    assert_eq!(ctx.get_error(), gl::INVALID_VALUE);
    assert!(ctx.get_integer64v(gl::MAX_UNIFORM_BLOCK_SIZE)[0] >= 16384);
    assert!(ctx.get_integerv(gl::MAX_DRAW_BUFFERS)[0] >= 4);
    h.finish();

    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    assert_eq!(ctx.get_string(gl::VERSION).unwrap(), "OpenGL ES 2.0 gl-wgpu");
    assert!(ctx.get_integerv(gl::MAJOR_VERSION).is_empty());
    assert_eq!(ctx.get_error(), gl::INVALID_ENUM);
    h.finish();
}

const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLACK: [u8; 4] = [0, 0, 0, 0];

const POS_VS: &str = "#version 300 es
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }";
const GREEN_FS: &str = "#version 300 es
precision mediump float;
out vec4 color;
void main() { color = vec4(0.0, 1.0, 0.0, 1.0); }";

fn buffer(ctx: &mut gl_wgpu_core::Context, target: u32, bytes: &[u8]) -> u32 {
    let mut b = [0];
    ctx.gen_buffers(1, &mut b);
    ctx.bind_buffer(target, b[0]);
    ctx.buffer_data(target, bytes.len() as isize, Some(bytes), gl::STATIC_DRAW);
    b[0]
}

#[test]
fn vertex_array_objects_keep_their_bindings() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    glsl_program(ctx, POS_VS, GREEN_FS, &["pos"]);
    let mut vaos = [0; 2];
    ctx.gen_vertex_arrays(2, &mut vaos);
    assert!(!ctx.is_vertex_array(vaos[0]));
    ctx.bind_vertex_array(vaos[0]);
    assert!(ctx.is_vertex_array(vaos[0]));
    // Left half quad, indexed.
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 0.0, -1.0, 0.0, 1.0, -1.0, 1.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let idx = buffer(ctx, gl::ELEMENT_ARRAY_BUFFER, &[0u8, 1, 2, 0, 2, 3]);
    ctx.bind_vertex_array(vaos[1]);
    assert_eq!(ctx.get_integerv(gl::ELEMENT_ARRAY_BUFFER_BINDING), vec![0]);
    // Client pointers are not allowed with a vertex array object bound.
    ctx.bind_buffer(gl::ARRAY_BUFFER, 0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 16);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    ctx.bind_vertex_array(vaos[0]);
    assert_eq!(ctx.get_integerv(gl::ELEMENT_ARRAY_BUFFER_BINDING), vec![idx as i32]);
    ctx.bind_vertex_array(vaos[1]);
    // The element buffer survives deletion while a non-current VAO uses it.
    ctx.delete_buffers(1, &[idx]);
    ctx.bind_vertex_array(vaos[0]);
    ctx.draw_elements(gl::TRIANGLES, 6, gl::UNSIGNED_BYTE, 0);
    assert_px(ctx, 1, 4, GREEN, 0);
    assert_px(ctx, 6, 4, BLACK, 0);
    ctx.bind_vertex_array(12345);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    ctx.delete_vertex_arrays(2, &vaos);
    assert_eq!(ctx.get_integerv(gl::VERTEX_ARRAY_BINDING), vec![0]);
    h.finish();
}

#[test]
fn instanced_integer_and_divisor_attributes() {
    let mut h = Harness::es3(8, 2);
    let ctx = &mut h.ctx;
    let vs = "#version 300 es
in vec2 pos;
in float offset;
in uvec2 code;
flat out uvec2 v_code;
void main() { v_code = code; gl_Position = vec4(pos.x + offset, pos.y, 0.0, 1.0); }";
    let fs = "#version 300 es
precision mediump float;
flat in uvec2 v_code;
out vec4 color;
void main() { color = vec4(float(v_code.x) / 255.0, float(v_code.y) / 255.0, 0.0, 1.0); }";
    glsl_program(ctx, vs, fs, &["pos", "offset", "code"]);
    let mut vao = [0];
    ctx.gen_vertex_arrays(1, &mut vao);
    ctx.bind_vertex_array(vao[0]);
    // A quad covering x in [-1, -0.5]: two pixels of eight.
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, -0.5, -1.0, -1.0, 1.0, -0.5, 1.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[0.0, 0.5, 1.0, 1.5]));
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 1, gl::FLOAT, false, 0, 0);
    ctx.vertex_attrib_divisor(1, 1);
    // Unsigned bytes, three components (no direct wgpu format), divisor 2.
    buffer(ctx, gl::ARRAY_BUFFER, &[10, 20, 0, 30, 40, 0]);
    ctx.enable_vertex_attrib_array(2);
    ctx.vertex_attrib_i_pointer(2, 3, gl::UNSIGNED_BYTE, 0, 0);
    ctx.vertex_attrib_divisor(2, 2);
    assert_eq!(ctx.get_vertex_attrib_iiv(2, gl::VERTEX_ATTRIB_ARRAY_INTEGER), Some(vec![1]));
    ctx.draw_arrays_instanced(gl::TRIANGLE_STRIP, 0, 4, 4);
    let expect = [[10, 20, 0, 255], [10, 20, 0, 255], [30, 40, 0, 255], [30, 40, 0, 255]];
    for (i, e) in expect.iter().enumerate() {
        assert_px(ctx, i as i32 * 2, 0, *e, 1);
        assert_px(ctx, i as i32 * 2 + 1, 1, *e, 1);
    }
    // A constant integer attribute.
    ctx.disable_vertex_attrib_array(2);
    ctx.vertex_attrib_i4ui(2, 200, 100, 0, 0);
    assert_eq!(ctx.get_vertex_attrib_iuiv(2, gl::CURRENT_VERTEX_ATTRIB), Some(vec![200, 100, 0, 0]));
    ctx.draw_arrays_instanced(gl::TRIANGLE_STRIP, 0, 4, 1);
    assert_px(ctx, 0, 0, [200, 100, 0, 255], 1);
    h.finish();
}

#[test]
fn half_float_and_packed_attributes() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    let vs = "#version 300 es
in vec2 pos;
in vec4 col;
out vec4 v_col;
void main() { v_col = col; gl_Position = vec4(pos, 0.0, 1.0); }";
    let fs = "#version 300 es
precision mediump float;
in vec4 v_col;
out vec4 color;
void main() { color = v_col; }";
    glsl_program(ctx, vs, fs, &["pos", "col"]);
    // Half floats: -1.0 = 0xBC00, 1.0 = 0x3C00, 3 components (converted).
    let h1: u16 = 0x3c00;
    let hm: u16 = 0xbc00;
    let pos: Vec<u8> = [hm, hm, 0, h1, hm, 0, hm, h1, 0, h1, h1, 0]
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    buffer(ctx, gl::ARRAY_BUFFER, &pos);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 3, gl::HALF_FLOAT, false, 0, 0);
    // UNSIGNED_INT_2_10_10_10_REV normalized: r = 1023, g = 0, b = 512, a = 3.
    let packed: u32 = 1023 | (512 << 20) | (3 << 30);
    let cols: Vec<u8> = (0..4).flat_map(|_| packed.to_ne_bytes()).collect();
    buffer(ctx, gl::ARRAY_BUFFER, &cols);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 3, gl::UNSIGNED_INT_2_10_10_10_REV, true, 0, 0);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    ctx.vertex_attrib_pointer(1, 4, gl::UNSIGNED_INT_2_10_10_10_REV, true, 0, 0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 2, 2, [255, 0, 128, 255], 1);
    h.finish();
}

#[test]
fn primitive_restart_fixed_index() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    glsl_program(ctx, POS_VS, GREEN_FS, &["pos"]);
    // Left half and right half quads; a restart between them.
    buffer(
        ctx,
        gl::ARRAY_BUFFER,
        &f32_bytes(&[-1.0, -1.0, 0.0, -1.0, -1.0, 1.0, 0.0, 1.0, 0.0, -1.0, 1.0, -1.0, 0.0, 1.0, 1.0, 1.0]),
    );
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.enable(gl::PRIMITIVE_RESTART_FIXED_INDEX);
    assert!(ctx.is_enabled(gl::PRIMITIVE_RESTART_FIXED_INDEX));
    let strip: Vec<u8> = [0u16, 1, 2, 3, 0xffff, 4, 5, 6, 7].iter().flat_map(|v| v.to_ne_bytes()).collect();
    buffer(ctx, gl::ELEMENT_ARRAY_BUFFER, &strip);
    ctx.draw_elements(gl::TRIANGLE_STRIP, 9, gl::UNSIGNED_SHORT, 0);
    assert!(read_all(ctx, 8, 8).chunks(4).all(|p| p == GREEN));
    // Triangles with an 8-bit restart: the incomplete triangle before it is
    // dropped and counting starts again after it.
    ctx.clear(gl::COLOR_BUFFER_BIT);
    buffer(ctx, gl::ELEMENT_ARRAY_BUFFER, &[0u8, 1, 0xff, 4, 5, 6, 5, 7, 6]);
    ctx.draw_elements(gl::TRIANGLES, 9, gl::UNSIGNED_BYTE, 0);
    assert_px(ctx, 1, 1, BLACK, 0);
    assert!(read_all(ctx, 8, 8).chunks(4).skip(4).take(4).all(|p| p == GREEN));
    h.finish();
}

#[test]
fn rasterizer_discard_skips_draws_and_clears() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    glsl_program(ctx, POS_VS, GREEN_FS, &["pos"]);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.enable(gl::RASTERIZER_DISCARD);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.clear_color(1.0, 0.0, 0.0, 1.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    assert_px(ctx, 1, 1, BLACK, 0);
    ctx.disable(gl::RASTERIZER_DISCARD);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, GREEN, 0);
    h.finish();
}

#[test]
fn transform_feedback_varyings_are_linked() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    let p = ctx.create_program();
    for (ty, src) in [(gl::VERTEX_SHADER, POS_VS), (gl::FRAGMENT_SHADER, GREEN_FS)] {
        let s = ctx.create_shader(ty);
        ctx.shader_source(s, 1, &[src.as_bytes()]);
        ctx.compile_shader(s);
        ctx.attach_shader(p, s);
    }
    ctx.transform_feedback_varyings(p, 1, &["gl_Position"], gl::INTERLEAVED_ATTRIBS);
    ctx.transform_feedback_varyings(p, 1, &["gl_Position"], gl::TRIANGLES);
    assert_eq!(ctx.get_error(), gl::INVALID_ENUM);
    ctx.link_program(p);
    assert_eq!(ctx.get_programiv(p, gl::LINK_STATUS), Some(1), "{:?}", ctx.get_program_info_log(p));
    assert_eq!(ctx.get_programiv(p, gl::TRANSFORM_FEEDBACK_VARYINGS), Some(1));
    assert_eq!(ctx.get_programiv(p, gl::TRANSFORM_FEEDBACK_VARYING_MAX_LENGTH), Some(12));
    let v = ctx.get_transform_feedback_varying(p, 0).unwrap();
    assert_eq!((v.name.as_str(), v.size, v.ty), ("gl_Position", 1, gl::FLOAT_VEC4));
    ctx.transform_feedback_varyings(p, 1, &["missing"], gl::SEPARATE_ATTRIBS);
    ctx.link_program(p);
    assert_eq!(ctx.get_programiv(p, gl::LINK_STATUS), Some(0));
    h.finish();
}

#[test]
fn default_object_state_accepts_reset_calls() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    for target in [gl::TEXTURE_2D, gl::TEXTURE_3D, gl::TEXTURE_2D_ARRAY, gl::TEXTURE_CUBE_MAP] {
        ctx.bind_texture(target, 0);
        ctx.tex_parameteri(target, gl::TEXTURE_SWIZZLE_R, gl::RED as i32);
        ctx.tex_parameteri(target, gl::TEXTURE_BASE_LEVEL, 0);
        ctx.tex_parameteri(target, gl::TEXTURE_MAX_LEVEL, 1000);
        ctx.tex_parameterf(target, gl::TEXTURE_MIN_LOD, -1000.0);
        ctx.tex_parameteri(target, gl::TEXTURE_COMPARE_MODE, gl::NONE as i32);
        ctx.tex_parameteri(target, gl::TEXTURE_COMPARE_FUNC, gl::LEQUAL as i32);
    }
    ctx.tex_parameterf(gl::TEXTURE_2D, gl::TEXTURE_MIN_LOD, -2.5);
    assert_eq!(ctx.get_tex_parameterfv(gl::TEXTURE_2D, gl::TEXTURE_MIN_LOD), Some(-2.5));
    ctx.tex_image_3d(gl::TEXTURE_3D, 0, gl::RGBA as i32, 0, 0, 0, 0, gl::RGBA, gl::UNSIGNED_BYTE, 0);
    for p in [gl::UNPACK_ROW_LENGTH, gl::UNPACK_SKIP_IMAGES, gl::PACK_SKIP_PIXELS] {
        ctx.pixel_storei(p, 0);
    }
    ctx.bind_sampler(0, 0);
    let mut s = [0];
    ctx.gen_samplers(1, &mut s);
    assert!(ctx.is_sampler(s[0]));
    ctx.sampler_parameteri(s[0], gl::TEXTURE_WRAP_R, gl::CLAMP_TO_EDGE as i32);
    assert_eq!(ctx.get_sampler_parameteriv(s[0], gl::TEXTURE_WRAP_R), Some(vec![gl::CLAMP_TO_EDGE as i32]));
    ctx.bind_transform_feedback(gl::TRANSFORM_FEEDBACK, 0);
    assert_eq!(ctx.get_booleanv(gl::TRANSFORM_FEEDBACK_ACTIVE), vec![false]);
    assert_eq!(ctx.get_queryiv(gl::ANY_SAMPLES_PASSED, gl::CURRENT_QUERY), Some(0));
    ctx.draw_buffers(1, &[gl::BACK]);
    ctx.read_buffer(gl::BACK);
    assert_eq!(ctx.get_integerv(gl::DRAW_BUFFER0), vec![gl::BACK as i32]);
    let mut q = [0];
    ctx.gen_queries(1, &mut q);
    ctx.begin_query(gl::ANY_SAMPLES_PASSED, q[0]);
    ctx.begin_query(gl::ANY_SAMPLES_PASSED_CONSERVATIVE, q[0]);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    ctx.end_query(gl::ANY_SAMPLES_PASSED);
    assert_eq!(ctx.get_query_objectuiv(q[0], gl::QUERY_RESULT_AVAILABLE), Some(1));
    h.finish();
}

#[test]
fn uniform_blocks_and_mapped_buffers() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    let fs = "#version 300 es
precision mediump float;
layout(std140) uniform Colors { vec4 a; vec4 b; };
out vec4 color;
void main() { color = a + b; }";
    let p = glsl_program(ctx, POS_VS, fs, &["pos"]);
    let block = ctx.get_uniform_block_index(p, "Colors");
    assert_eq!(block, 0);
    assert_eq!(ctx.get_active_uniform_blockiv(p, block, gl::UNIFORM_BLOCK_DATA_SIZE), Some(vec![32]));
    let idx = ctx.get_uniform_indices(p, &["b", "nope"]).unwrap();
    assert_eq!(idx[1], gl::INVALID_INDEX);
    assert_eq!(ctx.get_active_uniformsiv(p, &idx[..1], gl::UNIFORM_OFFSET), Some(vec![16]));
    ctx.uniform_block_binding(p, block, 3);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let ubo = buffer(ctx, gl::UNIFORM_BUFFER, &[0u8; 512]);
    let align = ctx.get_integerv(gl::UNIFORM_BUFFER_OFFSET_ALIGNMENT)[0] as isize;
    ctx.bind_buffer_range(gl::UNIFORM_BUFFER, 3, ubo, align, 32);
    assert_eq!(ctx.get_integeri_v(gl::UNIFORM_BUFFER_START, 3), vec![align as i32]);
    let ptr = ctx.map_buffer_range(gl::UNIFORM_BUFFER, align, 32, gl::MAP_WRITE_BIT);
    assert!(!ptr.is_null());
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_eq!(ctx.get_error(), gl::NO_ERROR, "UBO mapping does not block draws");
    let values = f32_bytes(&[0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5]);
    // SAFETY: the mapping covers 32 bytes and stays valid until unmap.
    unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), ptr, 32) };
    assert!(ctx.unmap_buffer(gl::UNIFORM_BUFFER));
    assert!(!ctx.unmap_buffer(gl::UNIFORM_BUFFER));
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, [0, 255, 0, 255], 1);
    // Drawing from a mapped vertex buffer is an error.
    ctx.map_buffer_range(gl::ARRAY_BUFFER, 0, 4, gl::MAP_READ_BIT);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    ctx.unmap_buffer(gl::ARRAY_BUFFER);
    // copy_buffer_sub_data
    let src = buffer(ctx, gl::COPY_READ_BUFFER, &[1, 2, 3, 4]);
    let dst = buffer(ctx, gl::COPY_WRITE_BUFFER, &[0; 4]);
    let _ = (src, dst);
    ctx.copy_buffer_sub_data(gl::COPY_READ_BUFFER, gl::COPY_WRITE_BUFFER, 1, 0, 3);
    let p = ctx.map_buffer_range(gl::COPY_WRITE_BUFFER, 0, 4, gl::MAP_READ_BIT);
    // SAFETY: four mapped bytes.
    assert_eq!(unsafe { std::slice::from_raw_parts(p, 4) }, &[2, 3, 4, 0]);
    ctx.unmap_buffer(gl::COPY_WRITE_BUFFER);
    h.finish();
}

#[test]
fn flat_varyings_use_the_last_vertex() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    let vs = "#version 300 es
in vec2 pos;
in vec4 col;
flat out vec4 v_col;
void main() { v_col = col; gl_Position = vec4(pos, 0.0, 1.0); }";
    let fs = "#version 300 es
precision mediump float;
flat in vec4 v_col;
out vec4 color;
void main() { color = v_col; }";
    glsl_program(ctx, vs, fs, &["pos", "col"]);
    // Strip of two triangles: (0,1,2) provoked by vertex 2, (1,2,3) by vertex 3.
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    buffer(ctx, gl::ARRAY_BUFFER, &[255, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255]);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 4, gl::UNSIGNED_BYTE, true, 0, 0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 0, 0, [0, 255, 0, 255], 0);
    assert_px(ctx, 3, 3, [0, 0, 255, 255], 0);
    h.finish();
}

#[test]
fn transform_feedback_objects_own_their_indexed_buffers() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    let mut tfs = [0; 2];
    ctx.gen_transform_feedbacks(2, &mut tfs);
    let mut bufs = [0; 2];
    ctx.gen_buffers(2, &mut bufs);
    for i in 0..2 {
        ctx.bind_transform_feedback(gl::TRANSFORM_FEEDBACK, tfs[i]);
        assert_eq!(ctx.get_integeri_v(gl::TRANSFORM_FEEDBACK_BUFFER_BINDING, 0), vec![0]);
        ctx.bind_buffer_base(gl::TRANSFORM_FEEDBACK_BUFFER, 0, bufs[i]);
    }
    ctx.bind_transform_feedback(gl::TRANSFORM_FEEDBACK, tfs[0]);
    assert_eq!(ctx.get_integeri_v(gl::TRANSFORM_FEEDBACK_BUFFER_BINDING, 0), vec![bufs[0] as i32]);
    assert_eq!(ctx.get_integerv(gl::TRANSFORM_FEEDBACK_BUFFER_BINDING), vec![bufs[1] as i32]);
    // Deleting buffers unbinds them from the bound object only; the other
    // object keeps its (now nameless) buffer alive.
    ctx.delete_buffers(2, &bufs);
    assert_eq!(ctx.get_integeri_v(gl::TRANSFORM_FEEDBACK_BUFFER_BINDING, 0), vec![0]);
    ctx.bind_transform_feedback(gl::TRANSFORM_FEEDBACK, tfs[1]);
    assert_eq!(ctx.get_integeri_v(gl::TRANSFORM_FEEDBACK_BUFFER_BINDING, 0), vec![bufs[1] as i32]);
    ctx.bind_transform_feedback(gl::TRANSFORM_FEEDBACK, 0);
    ctx.delete_transform_feedbacks(2, &tfs);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    h.finish();
}

fn texture(ctx: &mut gl_wgpu_core::Context, target: u32) -> u32 {
    let mut t = [0];
    ctx.gen_textures(1, &mut t);
    ctx.bind_texture(target, t[0]);
    t[0]
}

fn framebuffer(ctx: &mut gl_wgpu_core::Context, target: u32) -> u32 {
    let mut f = [0];
    ctx.gen_framebuffers(1, &mut f);
    ctx.bind_framebuffer(target, f[0]);
    f[0]
}

#[test]
fn array_texture_layers_upload_clear_and_read() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    texture(ctx, gl::TEXTURE_2D_ARRAY);
    ctx.tex_storage_3d(gl::TEXTURE_2D_ARRAY, 1, gl::RGBA8, 2, 2, 3);
    let green: Vec<u8> = GREEN.repeat(4);
    // A pixel unpack buffer holding layer 1's data at an offset.
    let mut pbo_data = vec![0u8; 4];
    pbo_data.extend_from_slice(&green);
    buffer(ctx, gl::PIXEL_UNPACK_BUFFER, &pbo_data);
    ctx.tex_sub_image_3d(gl::TEXTURE_2D_ARRAY, 0, 0, 0, 1, 2, 2, 1, gl::RGBA, gl::UNSIGNED_BYTE, 4);
    ctx.bind_buffer(gl::PIXEL_UNPACK_BUFFER, 0);
    let t = ctx.get_integerv(gl::TEXTURE_BINDING_2D_ARRAY)[0] as u32;
    framebuffer(ctx, gl::FRAMEBUFFER);
    ctx.framebuffer_texture_layer(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, t, 0, 1);
    assert_eq!(ctx.check_framebuffer_status(gl::FRAMEBUFFER), gl::FRAMEBUFFER_COMPLETE);
    assert_px(ctx, 1, 1, GREEN, 0);
    ctx.framebuffer_texture_layer(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, t, 0, 2);
    ctx.clear_bufferfv(gl::COLOR, 0, &[1.0, 0.0, 0.0, 1.0]);
    assert_px(ctx, 0, 0, [255, 0, 0, 255], 0);
    ctx.framebuffer_texture_layer(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, t, 0, 1);
    assert_px(ctx, 0, 0, GREEN, 0);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    h.finish();
}

#[test]
fn integer_draw_buffers_read_and_blit() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    let color = texture(ctx, gl::TEXTURE_2D);
    ctx.tex_storage_2d(gl::TEXTURE_2D, 1, gl::RGBA8, 4, 4);
    let uint = texture(ctx, gl::TEXTURE_2D);
    ctx.tex_storage_2d(gl::TEXTURE_2D, 1, gl::RGBA32UI, 4, 4);
    // ES 3.0 still creates framebuffers and renderbuffers on first bind.
    ctx.bind_renderbuffer(gl::RENDERBUFFER, 777);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, 778);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    let fb = framebuffer(ctx, gl::FRAMEBUFFER);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, color, 0);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT1, gl::TEXTURE_2D, uint, 0);
    ctx.draw_buffers(2, &[gl::COLOR_ATTACHMENT0, gl::COLOR_ATTACHMENT1]);
    ctx.clear_bufferfv(gl::COLOR, 0, &[0.0, 1.0, 0.0, 1.0]);
    ctx.clear_bufferuiv(gl::COLOR, 1, &[7, 8, 9, 10]);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    ctx.read_buffer(gl::COLOR_ATTACHMENT1);
    assert_eq!(ctx.get_integerv(gl::IMPLEMENTATION_COLOR_READ_FORMAT), vec![gl::RGBA_INTEGER as i32]);
    assert_eq!(ctx.get_integerv(gl::IMPLEMENTATION_COLOR_READ_TYPE), vec![gl::UNSIGNED_INT as i32]);
    let mut px = [0u8; 16];
    ctx.read_pixels(2, 2, 1, 1, gl::RGBA_INTEGER, gl::UNSIGNED_INT, &mut px);
    let v: Vec<u32> = px.chunks(4).map(|c| u32::from_ne_bytes(c.try_into().unwrap())).collect();
    assert_eq!(v, [7, 8, 9, 10]);
    ctx.read_pixels(2, 2, 1, 1, gl::RGBA, gl::UNSIGNED_BYTE, &mut px);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    // Blit attachment 0 into the default framebuffer.
    ctx.read_buffer(gl::COLOR_ATTACHMENT0);
    ctx.bind_framebuffer(gl::DRAW_FRAMEBUFFER, 0);
    assert_eq!(ctx.get_integerv(gl::READ_FRAMEBUFFER_BINDING), vec![fb as i32]);
    assert_eq!(ctx.get_integerv(gl::DRAW_FRAMEBUFFER_BINDING), vec![0]);
    ctx.blit_framebuffer(0, 0, 4, 4, 0, 0, 2, 2, gl::COLOR_BUFFER_BIT, gl::NEAREST);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, 0);
    assert_px(ctx, 1, 1, GREEN, 0);
    assert_px(ctx, 3, 3, BLACK, 0);
    h.finish();
}

#[test]
fn fence_syncs_signal_and_compressed_formats_are_listed() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    let sync = ctx.fence_sync(gl::SYNC_GPU_COMMANDS_COMPLETE, 0);
    assert!(ctx.is_sync(sync));
    let r = ctx.client_wait_sync(sync, gl::SYNC_FLUSH_COMMANDS_BIT, 1_000_000_000);
    assert!(matches!(r, gl::ALREADY_SIGNALED | gl::CONDITION_SATISFIED), "{r:#x}");
    assert_eq!(ctx.get_synciv(sync, gl::SYNC_STATUS), Some(vec![gl::SIGNALED as i32]));
    ctx.delete_sync(sync);
    assert!(!ctx.is_sync(sync));
    assert_eq!(ctx.get_integerv(gl::NUM_COMPRESSED_TEXTURE_FORMATS), vec![10]);
    assert_eq!(ctx.get_integerv(gl::COMPRESSED_TEXTURE_FORMATS).len(), 10);
    h.finish();
}

#[test]
fn occlusion_queries_count_samples_on_the_gpu() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    glsl_program(ctx, POS_VS, GREEN_FS, &["pos"]);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let mut q = [0; 3];
    ctx.gen_queries(3, &mut q);
    ctx.begin_query(gl::ANY_SAMPLES_PASSED, q[0]);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.end_query(gl::ANY_SAMPLES_PASSED);
    ctx.enable(gl::DEPTH_TEST);
    ctx.depth_func(gl::NEVER);
    ctx.begin_query(gl::ANY_SAMPLES_PASSED_CONSERVATIVE, q[1]);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    ctx.end_query(gl::ANY_SAMPLES_PASSED_CONSERVATIVE);
    ctx.begin_query(gl::ANY_SAMPLES_PASSED, q[2]);
    ctx.end_query(gl::ANY_SAMPLES_PASSED);
    assert_eq!(ctx.get_query_objectuiv(q[0], gl::QUERY_RESULT), Some(1));
    assert_eq!(ctx.get_query_objectuiv(q[1], gl::QUERY_RESULT), Some(0));
    assert_eq!(ctx.get_query_objectuiv(q[1], gl::QUERY_RESULT_AVAILABLE), Some(1));
    assert_eq!(ctx.get_query_objectuiv(q[2], gl::QUERY_RESULT), Some(0));
    h.finish();
}

#[test]
fn scalar_fragment_output_writes_red() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    let fs = "#version 300 es
precision mediump float;
out float color;
void main() { color = 1.0; }";
    glsl_program(ctx, POS_VS, fs, &["pos"]);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_eq!(pixel(ctx, 1, 1)[0], 255);
    h.finish();
}

#[test]
fn float_color_buffers_clear_and_read() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    if !ctx.get_string(gl::EXTENSIONS).unwrap().contains("GL_EXT_color_buffer_float") {
        return h.finish();
    }
    for internal in [gl::RGBA32F, gl::RGBA16F, gl::R11F_G11F_B10F, gl::RG32F] {
        let mut rb = [0];
        ctx.gen_renderbuffers(1, &mut rb);
        ctx.bind_renderbuffer(gl::RENDERBUFFER, rb[0]);
        ctx.renderbuffer_storage(gl::RENDERBUFFER, internal, 4, 4);
        framebuffer(ctx, gl::FRAMEBUFFER);
        ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::RENDERBUFFER, rb[0]);
        assert_eq!(ctx.check_framebuffer_status(gl::FRAMEBUFFER), gl::FRAMEBUFFER_COMPLETE, "{internal:#x}");
        ctx.clear_bufferfv(gl::COLOR, 0, &[2.5, 0.5, 0.25, 1.0]);
        let mut px = [0u8; 16];
        ctx.read_pixels(1, 1, 1, 1, gl::RGBA, gl::FLOAT, &mut px);
        let v: Vec<f32> = px.chunks(4).map(|c| f32::from_ne_bytes(c.try_into().unwrap())).collect();
        assert_eq!(v[0], 2.5, "{internal:#x}");
        assert_eq!(ctx.get_error(), gl::NO_ERROR, "{internal:#x}");
    }
    h.finish();
}

#[test]
fn wide_points_and_point_coord() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    let vs = "#version 300 es
in vec2 pos;
void main() { gl_PointSize = 4.0; gl_Position = vec4(pos, 0.0, 1.0); }";
    let fs = "#version 300 es
precision mediump float;
out vec4 color;
void main() { color = vec4(gl_PointCoord.x, 1.0, 0.0, 1.0); }";
    glsl_program(ctx, vs, fs, &["pos"]);
    assert_eq!(ctx.get_floatv(gl::ALIASED_POINT_SIZE_RANGE)[1], 256.0);
    // Pixel centres x = 2..5 of the point at the viewport centre.
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[0.0, 0.0, 0.0, 0.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::POINTS, 1, 1);
    assert_px(ctx, 1, 4, BLACK, 0);
    assert_px(ctx, 6, 4, BLACK, 0);
    let left = pixel(ctx, 2, 4);
    let right = pixel(ctx, 5, 4);
    assert_eq!((left[1], right[1]), (255, 255));
    assert!(left[0] < 64 && right[0] > 191, "{left:?} {right:?}");
    h.finish();
}

#[test]
fn transform_feedback_captures_positions() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    let vs = "#version 300 es
in vec2 pos;
out vec2 doubled;
void main() { doubled = pos * 2.0; gl_Position = vec4(pos, 0.0, 1.0); }";
    let fs = "#version 300 es
precision mediump float;
out vec4 color;
void main() { color = vec4(0.0, 1.0, 0.0, 1.0); }";
    let p = ctx.create_program();
    for (ty, src) in [(gl::VERTEX_SHADER, vs), (gl::FRAGMENT_SHADER, fs)] {
        let s = ctx.create_shader(ty);
        ctx.shader_source(s, 1, &[src.as_bytes()]);
        ctx.compile_shader(s);
        ctx.attach_shader(p, s);
    }
    ctx.bind_attrib_location(p, 0, "pos");
    ctx.transform_feedback_varyings(p, 2, &["doubled", "gl_Position"], gl::INTERLEAVED_ATTRIBS);
    ctx.link_program(p);
    assert_eq!(ctx.get_programiv(p, gl::LINK_STATUS), Some(1), "{:?}", ctx.get_program_info_log(p));
    ctx.use_program(p);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    // Room for one triangle (3 vertices of 6 floats) plus a little.
    let tfb = buffer(ctx, gl::TRANSFORM_FEEDBACK_BUFFER, &[0u8; 4 * 6 * 4]);
    ctx.bind_buffer_base(gl::TRANSFORM_FEEDBACK_BUFFER, 0, tfb);
    let mut q = [0];
    ctx.gen_queries(1, &mut q);
    ctx.begin_query(gl::TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, q[0]);
    ctx.enable(gl::RASTERIZER_DISCARD);
    ctx.begin_transform_feedback(gl::TRIANGLES);
    ctx.draw_arrays(gl::TRIANGLES, 1, 3);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    ctx.end_transform_feedback();
    ctx.disable(gl::RASTERIZER_DISCARD);
    ctx.end_query(gl::TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
    assert_eq!(ctx.get_query_objectuiv(q[0], gl::QUERY_RESULT), Some(1));
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    let ptr = ctx.map_buffer_range(gl::TRANSFORM_FEEDBACK_BUFFER, 0, 96, gl::MAP_READ_BIT);
    assert!(!ptr.is_null());
    // SAFETY: 96 mapped bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, 96) };
    let v: Vec<f32> = bytes.chunks(4).map(|c| f32::from_ne_bytes(c.try_into().unwrap())).collect();
    ctx.unmap_buffer(gl::TRANSFORM_FEEDBACK_BUFFER);
    // Vertex 1 = (1, -1): doubled (2, -2), position (1, -1, 0, 1).
    assert_eq!(&v[..6], &[2.0, -2.0, 1.0, -1.0, 0.0, 1.0]);
    assert_eq!(&v[12..14], &[2.0, 2.0]);
    // The second draw did not fit and wrote nothing.
    assert_eq!(&v[18..24], &[0.0; 6]);
    assert_px(ctx, 1, 1, BLACK, 0);
    h.finish();
}

#[test]
fn integer_textures_wrap_with_sampler_state() {
    let mut h = Harness::es3(2, 2);
    let ctx = &mut h.ctx;
    let fs = "#version 300 es
precision mediump float;
uniform highp usampler2D tex;
out vec4 color;
void main() { color = vec4(texture(tex, vec2(1.25, 0.5))) / 255.0; }";
    glsl_program(ctx, POS_VS, fs, &["pos"]);
    texture(ctx, gl::TEXTURE_2D);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA8UI as i32, 2, 1, 0, gl::RGBA_INTEGER, gl::UNSIGNED_BYTE, Some(&[10, 0, 0, 255, 20, 0, 0, 255]));
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 0, 0, [10, 0, 0, 255], 1);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_S, gl::CLAMP_TO_EDGE as i32);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 0, 0, [20, 0, 0, 255], 1);
    h.finish();
}

#[test]
fn multisampled_default_framebuffer() {
    let config = gl_wgpu_core::FramebufferConfig {
        samples: 4,
        alpha_bits: 0,
        depth_bits: 24,
        stencil_bits: 8,
        ..gl_wgpu_core::FramebufferConfig::rgba8(4, 4)
    };
    let mut h = Harness::with_version(config, gl_wgpu_core::ApiVersion::Es3);
    let ctx = &mut h.ctx;
    assert_eq!(ctx.get_integerv(gl::SAMPLES), vec![4]);
    assert_eq!(ctx.get_integerv(gl::SAMPLE_BUFFERS), vec![1]);
    assert_px(ctx, 0, 0, [0, 0, 0, 255], 0);
    glsl_program(ctx, POS_VS, GREEN_FS, &["pos"]);
    // A triangle covering the lower-left half: the diagonal pixels resolve
    // to partial coverage.
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    assert_px(ctx, 0, 0, GREEN, 0);
    assert_px(ctx, 3, 3, [0, 0, 0, 255], 0);
    let diag = pixel(ctx, 1, 2);
    assert!(diag[1] > 0 && diag[1] < 255, "{diag:?}");
    ctx.swap_buffers();
    assert_eq!(ctx.read_front_buffer().len(), 64);
    h.finish();
}

#[test]
fn deleted_texture_stays_attached_to_unbound_framebuffer() {
    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    let t = texture(ctx, gl::TEXTURE_2D);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, 4, 4, 0, gl::RGBA, gl::UNSIGNED_BYTE, None);
    let fb = framebuffer(ctx, gl::FRAMEBUFFER);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, t, 0);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, 0);
    ctx.delete_textures(1, &[t]);
    // The name now makes a new texture; the framebuffer keeps the old one.
    ctx.bind_texture(gl::TEXTURE_2D, t);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA as i32, 2, 2, 0, gl::RGBA, gl::UNSIGNED_BYTE, None);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, fb);
    assert_eq!(ctx.check_framebuffer_status(gl::FRAMEBUFFER), gl::FRAMEBUFFER_COMPLETE);
    ctx.clear_color(0.0, 1.0, 0.0, 1.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    assert_px(ctx, 3, 3, GREEN, 0);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    h.finish();
}

#[test]
fn wide_points_with_transform_feedback_capture_and_draw() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    let vs = "#version 300 es
in vec2 pos;
void main() { gl_PointSize = 4.0; gl_Position = vec4(pos, 0.0, 1.0); }";
    let p = ctx.create_program();
    for (ty, src) in [(gl::VERTEX_SHADER, vs), (gl::FRAGMENT_SHADER, GREEN_FS)] {
        let s = ctx.create_shader(ty);
        ctx.shader_source(s, 1, &[src.as_bytes()]);
        ctx.compile_shader(s);
        ctx.attach_shader(p, s);
    }
    ctx.bind_attrib_location(p, 0, "pos");
    ctx.transform_feedback_varyings(p, 1, &["gl_Position"], gl::INTERLEAVED_ATTRIBS);
    ctx.link_program(p);
    ctx.use_program(p);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[0.0, 0.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let tfb = buffer(ctx, gl::TRANSFORM_FEEDBACK_BUFFER, &[0u8; 16]);
    ctx.bind_buffer_base(gl::TRANSFORM_FEEDBACK_BUFFER, 0, tfb);
    ctx.begin_transform_feedback(gl::POINTS);
    ctx.draw_arrays(gl::POINTS, 0, 1);
    ctx.end_transform_feedback();
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    assert_px(ctx, 2, 2, GREEN, 0);
    let ptr = ctx.map_buffer_range(gl::TRANSFORM_FEEDBACK_BUFFER, 0, 16, gl::MAP_READ_BIT);
    // SAFETY: 16 mapped bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, 16) };
    let v: Vec<f32> = bytes.chunks(4).map(|c| f32::from_ne_bytes(c.try_into().unwrap())).collect();
    assert_eq!(v, [0.0, 0.0, 0.0, 1.0]);
    ctx.unmap_buffer(gl::TRANSFORM_FEEDBACK_BUFFER);
    h.finish();
}

#[test]
fn sample_coverage_masks_samples() {
    let config = gl_wgpu_core::FramebufferConfig {
        samples: 4,
        alpha_bits: 0,
        ..gl_wgpu_core::FramebufferConfig::rgba8(4, 4)
    };
    let mut h = Harness::with_version(config, gl_wgpu_core::ApiVersion::Es3);
    let ctx = &mut h.ctx;
    glsl_program(ctx, POS_VS, GREEN_FS, &["pos"]);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.enable(gl::SAMPLE_COVERAGE);
    ctx.sample_coverage(0.5, false);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    let half = pixel(ctx, 2, 2);
    assert!(half[1] > 100 && half[1] < 155, "{half:?}");
    ctx.sample_coverage(0.5, true);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    assert_px(ctx, 2, 2, GREEN, 1);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    h.finish();
}

#[test]
fn wide_points_are_clipped_to_the_viewport() {
    let mut h = Harness::es3(64, 64);
    let ctx = &mut h.ctx;
    let vs = "#version 300 es
in vec2 pos;
void main() { gl_PointSize = 16.0; gl_Position = vec4(pos, 0.0, 1.0); }";
    glsl_program(ctx, vs, GREEN_FS, &["pos"]);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[0.75, 0.75, 1.25, -0.75]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    // Centres (44, 44) and (52, 20), the second outside the viewport; both
    // contribute fragments inside it and none outside.
    ctx.viewport(16, 16, 32, 32);
    ctx.draw_arrays(gl::POINTS, 0, 2);
    for (x, y, c) in [(36, 36, GREEN), (47, 47, GREEN), (48, 44, BLACK), (44, 48, BLACK), (47, 20, GREEN), (48, 20, BLACK), (44, 15, BLACK)] {
        assert_px(ctx, x, y, c, 0);
    }
    h.finish();
}

#[test]
fn wide_float_draw_buffers_fit_or_are_unsupported() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    let fs = "#version 300 es
precision highp float;
layout(location = 0) out vec4 o[4];
void main() { for (int i = 0; i < 4; i++) o[i] = vec4(float(i), 1.0, 0.0, 1.0); }";
    glsl_program(ctx, POS_VS, fs, &["pos"]);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    framebuffer(ctx, gl::FRAMEBUFFER);
    let mut bufs = Vec::new();
    for i in 0..4 {
        let t = texture(ctx, gl::TEXTURE_2D);
        ctx.tex_storage_2d(gl::TEXTURE_2D, 1, gl::RGBA32F, 4, 4);
        ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0 + i, gl::TEXTURE_2D, t, 0);
        bufs.push(gl::COLOR_ATTACHMENT0 + i);
    }
    ctx.draw_buffers(4, &bufs);
    let status = ctx.check_framebuffer_status(gl::FRAMEBUFFER);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    if status == gl::FRAMEBUFFER_COMPLETE {
        assert_eq!(ctx.get_error(), gl::NO_ERROR);
        ctx.read_buffer(gl::COLOR_ATTACHMENT3);
        let mut px = [0u8; 16];
        ctx.read_pixels(1, 1, 1, 1, gl::RGBA, gl::FLOAT, &mut px);
        let v: Vec<f32> = px.chunks(4).map(|c| f32::from_ne_bytes(c.try_into().unwrap())).collect();
        assert_eq!(v, [3.0, 1.0, 0.0, 1.0]);
    } else {
        assert_eq!(status, gl::FRAMEBUFFER_UNSUPPORTED);
        assert_eq!(ctx.get_error(), gl::INVALID_FRAMEBUFFER_OPERATION);
    }
    h.finish();
}

#[test]
fn translated_depth_blit_to_default_framebuffer() {
    let config = gl_wgpu_core::FramebufferConfig {
        depth_bits: 24,
        stencil_bits: 8,
        ..gl_wgpu_core::FramebufferConfig::rgba8(4, 4)
    };
    let mut h = Harness::with_version(config, gl_wgpu_core::ApiVersion::Es3);
    let ctx = &mut h.ctx;
    ctx.clear(gl::DEPTH_BUFFER_BIT);
    let mut rb = 0;
    ctx.gen_renderbuffers(1, std::slice::from_mut(&mut rb));
    ctx.bind_renderbuffer(gl::RENDERBUFFER, rb);
    ctx.renderbuffer_storage(gl::RENDERBUFFER, gl::DEPTH24_STENCIL8, 4, 4);
    let fb = framebuffer(ctx, gl::READ_FRAMEBUFFER);
    ctx.framebuffer_renderbuffer(gl::READ_FRAMEBUFFER, gl::DEPTH_STENCIL_ATTACHMENT, gl::RENDERBUFFER, rb);
    ctx.bind_framebuffer(gl::DRAW_FRAMEBUFFER, fb);
    ctx.clear_depthf(0.25);
    ctx.clear(gl::DEPTH_BUFFER_BIT);
    ctx.bind_framebuffer(gl::DRAW_FRAMEBUFFER, 0);
    ctx.blit_framebuffer(0, 0, 2, 2, 2, 2, 4, 4, gl::DEPTH_BUFFER_BIT, gl::NEAREST);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, 0);
    glsl_program(ctx, POS_VS, GREEN_FS, &["pos"]);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    ctx.enable(gl::DEPTH_TEST);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    assert_px(ctx, 0, 0, GREEN, 0);
    assert_px(ctx, 1, 1, GREEN, 0);
    assert_px(ctx, 3, 3, BLACK, 0);
    h.finish();
}

#[test]
fn transform_feedback_captures_a_separate_matrix() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    assert!(ctx.get_integerv(gl::MAX_TRANSFORM_FEEDBACK_SEPARATE_COMPONENTS)[0] >= 16);
    let vs = "#version 300 es
in vec2 pos;
out mat4 m;
void main() { m = mat4(pos.x); gl_Position = vec4(pos, 0.0, 1.0); }";
    let fs = "#version 300 es
precision mediump float;
in mat4 m;
out vec4 color;
void main() { color = m[0]; }";
    let p = ctx.create_program();
    for (ty, src) in [(gl::VERTEX_SHADER, vs), (gl::FRAGMENT_SHADER, fs)] {
        let s = ctx.create_shader(ty);
        ctx.shader_source(s, 1, &[src.as_bytes()]);
        ctx.compile_shader(s);
        ctx.attach_shader(p, s);
    }
    ctx.bind_attrib_location(p, 0, "pos");
    ctx.transform_feedback_varyings(p, 1, &["m"], gl::SEPARATE_ATTRIBS);
    ctx.link_program(p);
    assert_eq!(ctx.get_programiv(p, gl::LINK_STATUS), Some(1), "{:?}", ctx.get_program_info_log(p));
    ctx.use_program(p);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[2.0, 0.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let tfb = buffer(ctx, gl::TRANSFORM_FEEDBACK_BUFFER, &[0u8; 64]);
    ctx.bind_buffer_base(gl::TRANSFORM_FEEDBACK_BUFFER, 0, tfb);
    ctx.enable(gl::RASTERIZER_DISCARD);
    ctx.begin_transform_feedback(gl::POINTS);
    ctx.draw_arrays(gl::POINTS, 0, 1);
    ctx.end_transform_feedback();
    ctx.disable(gl::RASTERIZER_DISCARD);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    let ptr = ctx.map_buffer_range(gl::TRANSFORM_FEEDBACK_BUFFER, 0, 64, gl::MAP_READ_BIT);
    assert!(!ptr.is_null());
    // SAFETY: 64 mapped bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, 64) };
    let v: Vec<f32> = bytes.chunks(4).map(|c| f32::from_ne_bytes(c.try_into().unwrap())).collect();
    ctx.unmap_buffer(gl::TRANSFORM_FEEDBACK_BUFFER);
    let expected: Vec<f32> = (0..16).map(|i| if i % 5 == 0 { 2.0 } else { 0.0 }).collect();
    assert_eq!(v, expected);
    h.finish();
}

#[test]
fn unresolvable_float_formats_report_no_samples() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    for f in [gl::R32F, gl::RGBA32F, gl::RGBA16F] {
        let counts = ctx.get_internalformativ(gl::RENDERBUFFER, f, gl::NUM_SAMPLE_COUNTS).unwrap()[0];
        let mut rb = 0;
        ctx.gen_renderbuffers(1, std::slice::from_mut(&mut rb));
        ctx.bind_renderbuffer(gl::RENDERBUFFER, rb);
        ctx.renderbuffer_storage_multisample(gl::RENDERBUFFER, 4, f, 4, 4);
        let err = ctx.get_error();
        if counts == 0 {
            assert_eq!(err, gl::INVALID_OPERATION, "{f:#x}");
            continue;
        }
        assert_eq!(err, gl::NO_ERROR, "{f:#x}");
        let ms = framebuffer(ctx, gl::READ_FRAMEBUFFER);
        ctx.framebuffer_renderbuffer(gl::READ_FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::RENDERBUFFER, rb);
        ctx.bind_framebuffer(gl::DRAW_FRAMEBUFFER, ms);
        ctx.clear_color(0.5, 0.0, 0.0, 1.0);
        ctx.clear(gl::COLOR_BUFFER_BIT);
        let t = texture(ctx, gl::TEXTURE_2D);
        ctx.tex_storage_2d(gl::TEXTURE_2D, 1, f, 4, 4);
        let single = framebuffer(ctx, gl::DRAW_FRAMEBUFFER);
        ctx.framebuffer_texture_2d(gl::DRAW_FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, t, 0);
        ctx.blit_framebuffer(0, 0, 4, 4, 0, 0, 4, 4, gl::COLOR_BUFFER_BIT, gl::NEAREST);
        ctx.bind_framebuffer(gl::READ_FRAMEBUFFER, single);
        let mut px = [0u8; 16];
        ctx.read_pixels(1, 1, 1, 1, gl::RGBA, gl::FLOAT, &mut px);
        assert_eq!(f32::from_ne_bytes(px[..4].try_into().unwrap()), 0.5);
        assert_eq!(ctx.get_error(), gl::NO_ERROR);
        ctx.bind_framebuffer(gl::FRAMEBUFFER, 0);
    }
    h.finish();
}

#[test]
fn blit_into_multisampled_framebuffer_is_invalid() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    let mut rb = [0; 2];
    ctx.gen_renderbuffers(2, &mut rb);
    let mut fb = [0; 2];
    ctx.gen_framebuffers(2, &mut fb);
    for (i, target) in [gl::READ_FRAMEBUFFER, gl::DRAW_FRAMEBUFFER].into_iter().enumerate() {
        ctx.bind_renderbuffer(gl::RENDERBUFFER, rb[i]);
        ctx.renderbuffer_storage_multisample(gl::RENDERBUFFER, 4, gl::RGBA8, 32, 32);
        ctx.bind_framebuffer(target, fb[i]);
        ctx.framebuffer_renderbuffer(target, gl::COLOR_ATTACHMENT0, gl::RENDERBUFFER, rb[i]);
    }
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    ctx.blit_framebuffer(0, 0, 16, 16, 0, 0, 16, 16, gl::COLOR_BUFFER_BIT, gl::NEAREST);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    // Resolving into a different format (RGBA4 is stored as RGBA8).
    ctx.bind_renderbuffer(gl::RENDERBUFFER, rb[1]);
    ctx.renderbuffer_storage(gl::RENDERBUFFER, gl::RGBA4, 32, 32);
    ctx.blit_framebuffer(0, 0, 16, 16, 0, 0, 16, 16, gl::COLOR_BUFFER_BIT, gl::NEAREST);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    // No program binary formats: even a linked program has no binary.
    let p = glsl_program(ctx, POS_VS, GREEN_FS, &["pos"]);
    assert_eq!(ctx.get_program_binary(p), None);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    h.finish();
}

fn depth_stencil_fbo(ctx: &mut gl_wgpu_core::Context, size: i32, samples: i32) -> u32 {
    let mut rb = [0; 2];
    ctx.gen_renderbuffers(2, &mut rb);
    let fb = framebuffer(ctx, gl::FRAMEBUFFER);
    ctx.bind_renderbuffer(gl::RENDERBUFFER, rb[0]);
    ctx.renderbuffer_storage_multisample(gl::RENDERBUFFER, samples, gl::RGBA8, size, size);
    ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::RENDERBUFFER, rb[0]);
    ctx.bind_renderbuffer(gl::RENDERBUFFER, rb[1]);
    ctx.renderbuffer_storage_multisample(gl::RENDERBUFFER, samples, gl::DEPTH24_STENCIL8, size, size);
    ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::DEPTH_STENCIL_ATTACHMENT, gl::RENDERBUFFER, rb[1]);
    assert_eq!(ctx.check_framebuffer_status(gl::FRAMEBUFFER), gl::FRAMEBUFFER_COMPLETE);
    fb
}

#[test]
fn scaled_and_multisampled_depth_stencil_blits() {
    let mut h = Harness::es3(8, 8);
    let ctx = &mut h.ctx;
    glsl_program(ctx, POS_VS, GREEN_FS, &["pos"]);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    for samples in [0, 4] {
        // Source: stencil 5 and depth 0.25 in the lower-left 2x2 of a 4x4.
        let src = depth_stencil_fbo(ctx, 4, samples);
        ctx.clear_bufferfi(gl::DEPTH_STENCIL, 0, 1.0, 0);
        ctx.enable(gl::SCISSOR_TEST);
        ctx.scissor(0, 0, 2, 2);
        ctx.clear_bufferfi(gl::DEPTH_STENCIL, 0, 0.25, 5);
        ctx.disable(gl::SCISSOR_TEST);
        let dst = depth_stencil_fbo(ctx, 8, 0);
        ctx.clear_bufferfi(gl::DEPTH_STENCIL, 0, 1.0, 9);
        ctx.clear_bufferfv(gl::COLOR, 0, &[0.0, 0.0, 0.0, 0.0]);
        ctx.bind_framebuffer(gl::READ_FRAMEBUFFER, src);
        let (d, s) = if samples == 0 { ([0, 0, 8, 8], gl::STENCIL_BUFFER_BIT) } else { ([0, 0, 4, 4], gl::DEPTH_BUFFER_BIT | gl::STENCIL_BUFFER_BIT) };
        ctx.blit_framebuffer(0, 0, 4, 4, d[0], d[1], d[2], d[3], s, gl::NEAREST);
        assert_eq!(ctx.get_error(), gl::NO_ERROR);
        ctx.bind_framebuffer(gl::FRAMEBUFFER, dst);
        ctx.enable(gl::STENCIL_TEST);
        ctx.stencil_func(gl::EQUAL, 5, 0xff);
        ctx.draw_arrays(gl::TRIANGLES, 0, 3);
        ctx.disable(gl::STENCIL_TEST);
        let inside = if samples == 0 { 3 } else { 1 };
        assert_px(ctx, inside, inside, GREEN, 0);
        assert_px(ctx, inside + 2, inside, BLACK, 0);
        if samples == 0 {
            // Stencil only: depth stays 1.0, so a draw at depth 0.5 passes LESS.
            ctx.clear_bufferfv(gl::COLOR, 0, &[0.0, 0.0, 0.0, 0.0]);
            ctx.enable(gl::DEPTH_TEST);
            ctx.draw_arrays(gl::TRIANGLES, 0, 3);
            ctx.disable(gl::DEPTH_TEST);
            assert_px(ctx, 1, 1, GREEN, 0);
        } else {
            ctx.clear_bufferfv(gl::COLOR, 0, &[0.0, 0.0, 0.0, 0.0]);
            ctx.enable(gl::DEPTH_TEST);
            ctx.draw_arrays(gl::TRIANGLES, 0, 3);
            ctx.disable(gl::DEPTH_TEST);
            assert_px(ctx, 1, 1, BLACK, 0);
            assert_px(ctx, 3, 3, GREEN, 0);
        }
    }
    h.finish();
}

#[test]
fn stencil_only_attachment_ignores_depth() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    let vs = "#version 300 es
in vec3 pos;
void main() { gl_Position = vec4(pos, 1.0); }";
    glsl_program(ctx, vs, GREEN_FS, &["pos"]);
    let mut rb = [0; 2];
    ctx.gen_renderbuffers(2, &mut rb);
    framebuffer(ctx, gl::FRAMEBUFFER);
    ctx.bind_renderbuffer(gl::RENDERBUFFER, rb[0]);
    ctx.renderbuffer_storage(gl::RENDERBUFFER, gl::RGBA8, 8, 8);
    ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::RENDERBUFFER, rb[0]);
    ctx.bind_renderbuffer(gl::RENDERBUFFER, rb[1]);
    ctx.renderbuffer_storage(gl::RENDERBUFFER, gl::DEPTH24_STENCIL8, 8, 8);
    // Only the stencil attachment point: the depth aspect is ignored, so
    // every draw passes the depth test.
    ctx.framebuffer_renderbuffer(gl::FRAMEBUFFER, gl::STENCIL_ATTACHMENT, gl::RENDERBUFFER, rb[1]);
    assert_eq!(ctx.check_framebuffer_status(gl::FRAMEBUFFER), gl::FRAMEBUFFER_COMPLETE);
    ctx.viewport(0, 0, 8, 8);
    ctx.clear_bufferfv(gl::COLOR, 0, &[0.0, 0.0, 0.0, 0.0]);
    ctx.clear_bufferfi(gl::DEPTH_STENCIL, 0, 1.0, 0);
    ctx.enable(gl::DEPTH_TEST);
    ctx.enable(gl::STENCIL_TEST);
    ctx.stencil_func(gl::ALWAYS, 0, 0xff);
    ctx.stencil_op(gl::KEEP, gl::KEEP, gl::INCR);
    let quad = |z0: f32, z1: f32| {
        let zm = (z0 + z1) / 2.0;
        f32_bytes(&[-1.0, -1.0, z0, 1.0, -1.0, zm, -1.0, 1.0, zm, -1.0, 1.0, zm, 1.0, -1.0, zm, 1.0, 1.0, z1])
    };
    buffer(ctx, gl::ARRAY_BUFFER, &quad(0.0, 0.0));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 3, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLES, 0, 6);
    buffer(ctx, gl::ARRAY_BUFFER, &quad(-1.0, 1.0));
    ctx.vertex_attrib_pointer(0, 3, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLES, 0, 6);
    ctx.disable(gl::DEPTH_TEST);
    ctx.clear_bufferfv(gl::COLOR, 0, &[0.0, 0.0, 0.0, 0.0]);
    ctx.stencil_func(gl::EQUAL, 2, 0xff);
    ctx.stencil_op(gl::KEEP, gl::KEEP, gl::KEEP);
    buffer(ctx, gl::ARRAY_BUFFER, &quad(0.0, 0.0));
    ctx.vertex_attrib_pointer(0, 3, gl::FLOAT, false, 0, 0);
    ctx.draw_arrays(gl::TRIANGLES, 0, 6);
    let mut rows = Vec::new();
    for y in 0..8 {
        rows.push((0..8).map(|x| if pixel(ctx, x, y)[1] > 0 { '#' } else { '.' }).collect::<String>());
    }
    assert!(rows.iter().all(|r| r == "########"), "{rows:#?}");
    h.finish();
}

#[test]
fn partial_depth_and_stencil_uploads() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    glsl_program(ctx, POS_VS, GREEN_FS, &["pos"]);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let color = texture(ctx, gl::TEXTURE_2D);
    ctx.tex_storage_2d(gl::TEXTURE_2D, 1, gl::RGBA8, 4, 4);
    for (internal, ty) in [(gl::DEPTH_COMPONENT16, gl::UNSIGNED_SHORT), (gl::DEPTH24_STENCIL8, gl::UNSIGNED_INT_24_8)] {
        let ds = texture(ctx, gl::TEXTURE_2D);
        ctx.tex_storage_2d(gl::TEXTURE_2D, 1, internal, 4, 4);
        let format = if internal == gl::DEPTH24_STENCIL8 { gl::DEPTH_STENCIL } else { gl::DEPTH_COMPONENT };
        let texel = |depth: u32, stencil: u8| -> Vec<u8> {
            if ty == gl::UNSIGNED_SHORT { (depth as u16).to_ne_bytes().to_vec() } else { ((depth << 8) | stencil as u32).to_ne_bytes().to_vec() }
        };
        let max = if ty == gl::UNSIGNED_SHORT { 0xffff } else { 0xff_ffff };
        ctx.tex_sub_image_2d(gl::TEXTURE_2D, 0, 0, 0, 4, 4, format, ty, &texel(max, 0).repeat(16));
        ctx.tex_sub_image_2d(gl::TEXTURE_2D, 0, 2, 2, 2, 2, format, ty, &texel(0, 7).repeat(4));
        assert_eq!(ctx.get_error(), gl::NO_ERROR);
        framebuffer(ctx, gl::FRAMEBUFFER);
        ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, color, 0);
        let point = if format == gl::DEPTH_STENCIL { gl::DEPTH_STENCIL_ATTACHMENT } else { gl::DEPTH_ATTACHMENT };
        ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, point, gl::TEXTURE_2D, ds, 0);
        ctx.clear_bufferfv(gl::COLOR, 0, &[0.0, 0.0, 0.0, 0.0]);
        ctx.enable(gl::DEPTH_TEST);
        ctx.draw_arrays(gl::TRIANGLES, 0, 3);
        ctx.disable(gl::DEPTH_TEST);
        assert_px(ctx, 1, 1, GREEN, 0);
        assert_px(ctx, 3, 3, BLACK, 0);
        if format == gl::DEPTH_STENCIL {
            ctx.clear_bufferfv(gl::COLOR, 0, &[0.0, 0.0, 0.0, 0.0]);
            ctx.enable(gl::STENCIL_TEST);
            ctx.stencil_func(gl::EQUAL, 7, 0xff);
            ctx.draw_arrays(gl::TRIANGLES, 0, 3);
            ctx.disable(gl::STENCIL_TEST);
            assert_px(ctx, 1, 1, BLACK, 0);
            assert_px(ctx, 3, 3, GREEN, 0);
        }
        ctx.bind_framebuffer(gl::FRAMEBUFFER, 0);
    }
    h.finish();
}

#[test]
#[ignore = "RADV: a multi-level depth texture written by draw samples as 0; passes with RADV_DEBUG=nohiz and on lavapipe (docs/limitations.md)"]
fn multi_level_depth24_texture_samples_uploaded_values() {
    let (w, hgt) = (64usize, 112usize);
    let mut h = Harness::es3(w as u32, hgt as u32);
    let ctx = &mut h.ctx;
    let vs = "#version 300 es
in vec2 pos;
out vec2 uv;
void main() { uv = pos * 0.5 + 0.5; gl_Position = vec4(pos, 0.0, 1.0); }";
    let fs = "#version 300 es
precision highp float;
in vec2 uv;
uniform highp sampler2D s;
out vec4 color;
void main() { color = vec4(texelFetch(s, ivec2(gl_FragCoord.xy), 0).r, 0.0, 0.0, 1.0); }";
    glsl_program(ctx, vs, fs, &["pos"]);
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    texture(ctx, gl::TEXTURE_2D);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
    let mut data = Vec::new();
    for _y in 0..hgt {
        for x in 0..w {
            let d = (x as f64 / (w - 1) as f64 * u32::MAX as f64) as u32;
            data.extend_from_slice(&d.to_ne_bytes());
        }
    }
    ctx.tex_storage_2d(gl::TEXTURE_2D, 7, gl::DEPTH_COMPONENT24, w as i32, hgt as i32);
    ctx.tex_sub_image_2d(gl::TEXTURE_2D, 0, 0, 0, w as i32, hgt as i32, gl::DEPTH_COMPONENT, gl::UNSIGNED_INT, &data);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    let mut bad = Vec::new();
    for y in 0..hgt {
        for x in 0..w {
            let expected = (x as f64 / (w - 1) as f64 * 255.0).round() as i32;
            let got = pixel(ctx, x as i32, y as i32)[0] as i32;
            if (got - expected).abs() > 2 {
                bad.push((x, y, got, expected));
            }
        }
    }
    assert!(bad.is_empty(), "{:?}", &bad[..bad.len().min(20)]);
    h.finish();
}



fn has_view_swizzle(ctx: &gl_wgpu_core::Context) -> bool {
    ctx.wgpu_device()
        .features()
        .contains(gl_wgpu_core::backend::wgpu::Features::TEXTURE_COMPONENT_SWIZZLE)
}

/// GL's texture swizzle applied to a texel, or the texel itself when the
/// device cannot swizzle views (state is kept but sampling ignores it).
fn swizzled(ctx: &gl_wgpu_core::Context, texel: [u8; 4], swizzle: [u32; 4]) -> [u8; 4] {
    if !has_view_swizzle(ctx) {
        return texel;
    }
    swizzle.map(|s| match s {
        gl::RED => texel[0],
        gl::GREEN => texel[1],
        gl::BLUE => texel[2],
        gl::ALPHA => texel[3],
        gl::ZERO => 0,
        _ => 255,
    })
}

fn set_swizzle(ctx: &mut gl_wgpu_core::Context, swizzle: [u32; 4]) {
    for (i, s) in swizzle.iter().enumerate() {
        ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_SWIZZLE_R + i as u32, *s as i32);
    }
}

fn fullscreen_quad(ctx: &mut gl_wgpu_core::Context) {
    buffer(ctx, gl::ARRAY_BUFFER, &f32_bytes(&[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]));
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
}

const SAMPLE_FS: &str = "#version 300 es
precision mediump float;
uniform sampler2D tex;
out vec4 color;
void main() { color = texture(tex, vec2(0.5)); }";

#[test]
fn texture_swizzle_composes_with_stored_formats() {
    let mut h = Harness::es3(2, 2);
    let ctx = &mut h.ctx;
    glsl_program(ctx, POS_VS, SAMPLE_FS, &["pos"]);
    fullscreen_quad(ctx);
    texture(ctx, gl::TEXTURE_2D);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
    let formats: [(u32, u32, &[u8], [u8; 4]); 6] = [
        (gl::RGBA, gl::RGBA, &[10, 20, 30, 40], [10, 20, 30, 40]),
        (gl::RGB, gl::RGB, &[10, 20, 30], [10, 20, 30, 255]),
        (gl::LUMINANCE, gl::LUMINANCE, &[50], [50, 50, 50, 255]),
        (gl::ALPHA, gl::ALPHA, &[60], [0, 0, 0, 60]),
        (gl::LUMINANCE_ALPHA, gl::LUMINANCE_ALPHA, &[50, 70], [50, 50, 50, 70]),
        (gl::R8, gl::RED, &[10], [10, 0, 0, 255]),
    ];
    let swizzles = [
        [gl::RED, gl::GREEN, gl::BLUE, gl::ALPHA],
        [gl::ALPHA, gl::BLUE, gl::GREEN, gl::RED],
        [gl::ONE, gl::ZERO, gl::RED, gl::ALPHA],
        [gl::GREEN, gl::ALPHA, gl::ONE, gl::ZERO],
    ];
    ctx.pixel_storei(gl::UNPACK_ALIGNMENT, 1);
    for (internal, format, data, texel) in formats {
        ctx.tex_image_2d(gl::TEXTURE_2D, 0, internal as i32, 1, 1, 0, format, gl::UNSIGNED_BYTE, Some(data));
        for swizzle in swizzles {
            set_swizzle(ctx, swizzle);
            ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
            let expected = swizzled(ctx, texel, swizzle);
            let got = pixel(ctx, 1, 1);
            assert!(close(got, expected, 1), "{internal:#x} {swizzle:x?}: {got:?} != {expected:?}");
        }
    }
    assert_eq!(ctx.get_tex_parameteriv(gl::TEXTURE_2D, gl::TEXTURE_SWIZZLE_G), Some(gl::ALPHA as i32));
    h.finish();
}

#[test]
fn swizzled_texture_is_still_renderable() {
    let mut h = Harness::es3(2, 2);
    let ctx = &mut h.ctx;
    let t = texture(ctx, gl::TEXTURE_2D);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::RGBA8 as i32, 2, 2, 0, gl::RGBA, gl::UNSIGNED_BYTE, None);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    let swizzle = [gl::BLUE, gl::ONE, gl::RED, gl::ZERO];
    set_swizzle(ctx, swizzle);
    let fb = framebuffer(ctx, gl::FRAMEBUFFER);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, t, 0);
    assert_eq!(ctx.check_framebuffer_status(gl::FRAMEBUFFER), gl::FRAMEBUFFER_COMPLETE);
    glsl_program(ctx, POS_VS, GREEN_FS, &["pos"]);
    fullscreen_quad(ctx);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_px(ctx, 1, 1, GREEN, 0);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, 0);
    glsl_program(ctx, POS_VS, SAMPLE_FS, &["pos"]);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    let expected = swizzled(ctx, GREEN, swizzle);
    assert_px(ctx, 1, 1, expected, 0);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, fb);
    ctx.clear_color(1.0, 0.0, 0.0, 1.0);
    ctx.clear(gl::COLOR_BUFFER_BIT);
    assert_px(ctx, 0, 0, [255, 0, 0, 255], 0);
    ctx.bind_framebuffer(gl::FRAMEBUFFER, 0);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    let expected = swizzled(ctx, [255, 0, 0, 255], swizzle);
    assert_px(ctx, 1, 1, expected, 0);
    h.finish();
}

#[test]
fn depth_texture_swizzle_one() {
    let mut h = Harness::es3(2, 2);
    let ctx = &mut h.ctx;
    glsl_program(ctx, POS_VS, SAMPLE_FS, &["pos"]);
    fullscreen_quad(ctx);
    texture(ctx, gl::TEXTURE_2D);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
    for internal in [gl::DEPTH_COMPONENT16, gl::DEPTH_COMPONENT24, gl::DEPTH_COMPONENT32F, gl::DEPTH24_STENCIL8] {
        let (format, ty, data): (u32, u32, Vec<u8>) = match internal {
            gl::DEPTH_COMPONENT32F => (gl::DEPTH_COMPONENT, gl::FLOAT, 0.5f32.to_ne_bytes().to_vec()),
            gl::DEPTH24_STENCIL8 => (gl::DEPTH_STENCIL, gl::UNSIGNED_INT_24_8, 0x8000_0000u32.to_ne_bytes().to_vec()),
            gl::DEPTH_COMPONENT16 => (gl::DEPTH_COMPONENT, gl::UNSIGNED_SHORT, 0x8000u16.to_ne_bytes().to_vec()),
            _ => (gl::DEPTH_COMPONENT, gl::UNSIGNED_INT, 0x8000_0000u32.to_ne_bytes().to_vec()),
        };
        ctx.tex_image_2d(gl::TEXTURE_2D, 0, internal as i32, 1, 1, 0, format, ty, Some(&data));
        for swizzle in [
            [gl::RED, gl::GREEN, gl::BLUE, gl::ALPHA],
            [gl::ONE, gl::ONE, gl::ONE, gl::ONE],
            [gl::ZERO, gl::RED, gl::ONE, gl::ALPHA],
            [gl::ALPHA, gl::ONE, gl::GREEN, gl::RED],
        ] {
            set_swizzle(ctx, swizzle);
            ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
            let expected = swizzled(ctx, [128, 0, 0, 255], swizzle);
            let got = pixel(ctx, 1, 1);
            assert!(close(got, expected, 1), "{internal:#x} {swizzle:x?}: {got:?} != {expected:?}");
        }
    }
    h.finish();
}

#[test]
fn integer_texture_swizzle() {
    let mut h = Harness::es3(2, 2);
    let ctx = &mut h.ctx;
    let fs = "#version 300 es
precision mediump float;
uniform highp usampler2D tex;
out vec4 color;
void main() { color = vec4(texture(tex, vec2(0.5))) / 255.0; }";
    glsl_program(ctx, POS_VS, fs, &["pos"]);
    fullscreen_quad(ctx);
    texture(ctx, gl::TEXTURE_2D);
    ctx.tex_image_2d(gl::TEXTURE_2D, 0, gl::R8UI as i32, 1, 1, 0, gl::RED_INTEGER, gl::UNSIGNED_BYTE, Some(&[7]));
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
    ctx.tex_parameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
    let swizzle = [gl::ONE, gl::RED, gl::ZERO, gl::ALPHA];
    set_swizzle(ctx, swizzle);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    let expected = if has_view_swizzle(ctx) { [1, 7, 0, 1] } else { [7, 0, 0, 1] };
    assert_px(ctx, 1, 1, expected, 0);
    h.finish();
}

#[test]
fn dual_source_blending() {
    let mut h = Harness::es3(4, 4);
    let ctx = &mut h.ctx;
    if !ctx.get_string(gl::EXTENSIONS).unwrap().contains("GL_EXT_blend_func_extended") {
        eprintln!("skipped: no DUAL_SOURCE_BLENDING");
        return;
    }
    assert_eq!(ctx.get_integerv(gl::MAX_DUAL_SOURCE_DRAW_BUFFERS_EXT), vec![1]);
    let quad: Vec<u8> = [-1.0f32, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    buffer(ctx, gl::ARRAY_BUFFER, &quad);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    let draw = |ctx: &mut gl_wgpu_core::Context| {
        ctx.clear_color(1.0, 1.0, 1.0, 1.0);
        ctx.clear(gl::COLOR_BUFFER_BIT);
        ctx.enable(gl::BLEND);
        ctx.blend_func(gl::ONE, gl::ONE_MINUS_SRC1_COLOR_EXT);
        ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
        ctx.disable(gl::BLEND);
    };
    let expected = [0, 255, 255, 255];

    let p = glsl_program(
        ctx,
        POS_VS,
        "#version 300 es
#extension GL_EXT_blend_func_extended : require
precision mediump float;
layout(location = 0, index = 0) out vec4 a;
layout(location = 0, index = 1) out vec4 b;
void main() { a = vec4(0.0, 0.5, 0.0, 0.0); b = vec4(1.0, 0.5, 0.0, 0.0); }",
        &["pos"],
    );
    assert_eq!(ctx.get_frag_data_index_ext(p, "b"), 1);
    assert_eq!(ctx.get_frag_data_index_ext(p, "a"), 0);
    assert_eq!(ctx.get_frag_data_location(p, "b"), 0);
    draw(ctx);
    assert_px(ctx, 1, 1, expected, 1);

    let p = ctx.create_program();
    for (ty, src) in [
        (gl::VERTEX_SHADER, POS_VS),
        (
            gl::FRAGMENT_SHADER,
            "#version 300 es
#extension GL_EXT_blend_func_extended : require
precision mediump float;
out vec4 a;
out vec4 b;
void main() { a = vec4(0.0, 0.5, 0.0, 0.0); b = vec4(1.0, 0.5, 0.0, 0.0); gl_FragDepth = 0.25; }",
        ),
    ] {
        let s = ctx.create_shader(ty);
        ctx.shader_source(s, 1, &[src.as_bytes()]);
        ctx.compile_shader(s);
        ctx.attach_shader(p, s);
    }
    ctx.bind_attrib_location(p, 0, "pos");
    ctx.bind_frag_data_location_indexed_ext(p, 0, 0, "a");
    ctx.bind_frag_data_location_indexed_ext(p, 0, 1, "b");
    ctx.bind_frag_data_location_indexed_ext(p, 1, 1, "b");
    assert_eq!(ctx.get_error(), gl::INVALID_VALUE);
    ctx.bind_frag_data_location_ext(p, 0, "gl_FragColor");
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    ctx.link_program(p);
    assert_eq!(ctx.get_programiv(p, gl::LINK_STATUS), Some(1), "{:?}", ctx.get_program_info_log(p));
    ctx.use_program(p);
    assert_eq!(ctx.get_frag_data_index_ext(p, "b"), 1);
    ctx.enable(gl::DEPTH_TEST);
    ctx.depth_func(gl::ALWAYS);
    draw(ctx);
    ctx.disable(gl::DEPTH_TEST);
    assert_px(ctx, 1, 1, expected, 1);

    // Without an index 1 output the result is undefined, but the draw must
    // not reach wgpu with an invalid pipeline.
    glsl_program(ctx, POS_VS, GREEN_FS, &["pos"]);
    draw(ctx);

    let color = texture(ctx, gl::TEXTURE_2D);
    ctx.tex_storage_2d(gl::TEXTURE_2D, 1, gl::RGBA8, 4, 4);
    let color1 = texture(ctx, gl::TEXTURE_2D);
    ctx.tex_storage_2d(gl::TEXTURE_2D, 1, gl::RGBA8, 4, 4);
    framebuffer(ctx, gl::FRAMEBUFFER);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, gl::TEXTURE_2D, color, 0);
    ctx.framebuffer_texture_2d(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT1, gl::TEXTURE_2D, color1, 0);
    ctx.draw_buffers(2, &[gl::COLOR_ATTACHMENT0, gl::COLOR_ATTACHMENT1]);
    ctx.enable(gl::BLEND);
    ctx.blend_func(gl::ONE, gl::SRC1_ALPHA_EXT);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_eq!(ctx.get_error(), gl::INVALID_OPERATION);
    ctx.draw_buffers(2, &[gl::COLOR_ATTACHMENT0, gl::NONE]);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
    assert_eq!(ctx.get_error(), gl::NO_ERROR);
    ctx.disable(gl::BLEND);
    h.finish();

    let mut h = Harness::new(4, 4);
    let ctx = &mut h.ctx;
    glsl_program(
        ctx,
        "attribute vec2 pos; void main() { gl_Position = vec4(pos, 0.0, 1.0); }",
        "#extension GL_EXT_blend_func_extended : require
precision mediump float;
void main() { gl_FragColor = vec4(0.0, 0.5, 0.0, 0.0); gl_SecondaryFragColorEXT = vec4(1.0, 0.5, 0.0, 0.0); }",
        &["pos"],
    );
    buffer(ctx, gl::ARRAY_BUFFER, &quad);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 0, 0);
    draw(ctx);
    assert_px(ctx, 1, 1, expected, 1);
    h.finish();
}
