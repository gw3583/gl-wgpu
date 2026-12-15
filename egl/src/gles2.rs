//! The OpenGL ES 2.0 entry points. Each one forwards to the
//! `gl_wgpu_core::Context` method of the same name; this is the only place
//! GL pointers are turned into slices.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use std::ffi::{c_void, CStr};

use gl_wgpu_core::ApiVersion;

use crate::current::{with_gl, GlState};
use crate::types::*;

pub(crate) unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(p, n)
    }
}

pub(crate) unsafe fn slice_mut<'a, T>(p: *mut T, n: usize) -> &'a mut [T] {
    if p.is_null() || n == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(p, n)
    }
}

pub(crate) fn count(n: GLsizei) -> usize {
    n.max(0) as usize
}

pub(crate) unsafe fn bytes<'a>(p: *const c_void, n: usize) -> &'a [u8] {
    slice(p as *const u8, n)
}

pub(crate) unsafe fn bytes_mut<'a>(p: *mut c_void, n: usize) -> &'a mut [u8] {
    slice_mut(p as *mut u8, n)
}

pub(crate) unsafe fn name(p: *const GLchar) -> String {
    if p.is_null() {
        String::new()
    } else {
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

/// `GL_EXT_debug_marker` text: `length` bytes, or NUL-terminated when 0.
unsafe fn marker_text(length: GLsizei, marker: *const GLchar) -> String {
    if length > 0 && !marker.is_null() {
        String::from_utf8_lossy(bytes(marker as *const c_void, length as usize)).into_owned()
    } else {
        name(marker)
    }
}

pub(crate) unsafe fn put<T>(p: *mut T, v: T) {
    if !p.is_null() {
        p.write(v);
    }
}

pub(crate) unsafe fn put_all<T: Copy>(p: *mut T, v: &[T]) {
    if !p.is_null() {
        std::ptr::copy_nonoverlapping(v.as_ptr(), p, v.len());
    }
}

/// Copies a string result into a client buffer of `buf_size` bytes, truncated
/// and NUL-terminated, and writes the copied length (without the NUL).
pub(crate) unsafe fn put_string(buf_size: GLsizei, length: *mut GLsizei, buf: *mut GLchar, s: &[u8]) {
    let n = if buf_size > 0 && !buf.is_null() {
        let n = s.len().min(buf_size as usize - 1);
        std::ptr::copy_nonoverlapping(s.as_ptr(), buf as *mut u8, n);
        *buf.add(n) = 0;
        n
    } else {
        0
    };
    put(length, n as GLsizei);
}

/// ES 3.0 pixel pointers may be offsets into a bound pixel buffer and their
/// extent depends on the ES 3.0 pixel-store state, so core resolves them.
fn es3(s: &GlState) -> bool {
    s.gl.api_version() == ApiVersion::Es3
}

/// `bufSize < 0` is `GL_INVALID_VALUE` in every query that takes one.
fn bad_buf_size(s: &mut GlState, buf_size: GLsizei) -> bool {
    if buf_size < 0 {
        s.error(GL_INVALID_VALUE);
        return true;
    }
    false
}

entry_points! {
    fn glActiveTexture(texture: GLenum) |s| { s.gl.active_texture(texture) }
    fn glAttachShader(program: GLuint, shader: GLuint) |s| { s.gl.attach_shader(program, shader) }
    fn glBindAttribLocation(program: GLuint, index: GLuint, n: *const GLchar) |s| {
        s.gl.bind_attrib_location(program, index, &name(n))
    }
    fn glBindBuffer(target: GLenum, buffer: GLuint) |s| { s.gl.bind_buffer(target, buffer) }
    fn glBindFragDataLocationEXT(program: GLuint, color: GLuint, n: *const GLchar) |s| {
        s.gl.bind_frag_data_location_ext(program, color, &name(n))
    }
    fn glBindFragDataLocationIndexedEXT(program: GLuint, color: GLuint, index: GLuint, n: *const GLchar) |s| {
        s.gl.bind_frag_data_location_indexed_ext(program, color, index, &name(n))
    }
    fn glBindFramebuffer(target: GLenum, framebuffer: GLuint) |s| { s.gl.bind_framebuffer(target, framebuffer) }
    fn glBindRenderbuffer(target: GLenum, renderbuffer: GLuint) |s| { s.gl.bind_renderbuffer(target, renderbuffer) }
    fn glBindTexture(target: GLenum, texture: GLuint) |s| { s.gl.bind_texture(target, texture) }
    fn glBlendColor(red: GLfloat, green: GLfloat, blue: GLfloat, alpha: GLfloat) |s| {
        s.gl.blend_color(red, green, blue, alpha)
    }
    fn glBlendEquation(mode: GLenum) |s| { s.gl.blend_equation(mode) }
    fn glBlendEquationSeparate(mode_rgb: GLenum, mode_alpha: GLenum) |s| {
        s.gl.blend_equation_separate(mode_rgb, mode_alpha)
    }
    fn glBlendFunc(sfactor: GLenum, dfactor: GLenum) |s| { s.gl.blend_func(sfactor, dfactor) }
    fn glBlendFuncSeparate(src_rgb: GLenum, dst_rgb: GLenum, src_alpha: GLenum, dst_alpha: GLenum) |s| {
        s.gl.blend_func_separate(src_rgb, dst_rgb, src_alpha, dst_alpha)
    }
    fn glBufferData(target: GLenum, size: GLsizeiptr, data: *const c_void, usage: GLenum) |s| {
        let data = (size >= 0 && !data.is_null()).then(|| bytes(data, size as usize));
        s.gl.buffer_data(target, size, data, usage)
    }
    fn glBufferSubData(target: GLenum, offset: GLintptr, size: GLsizeiptr, data: *const c_void) |s| {
        s.gl.buffer_sub_data(target, offset, size, bytes(data, size.max(0) as usize))
    }
    fn glCheckFramebufferStatus(target: GLenum) -> GLenum |s| { s.gl.check_framebuffer_status(target) }
    fn glClear(mask: GLbitfield) |s| { s.gl.clear(mask) }
    fn glClearColor(red: GLfloat, green: GLfloat, blue: GLfloat, alpha: GLfloat) |s| {
        s.gl.clear_color(red, green, blue, alpha)
    }
    fn glClearDepthf(d: GLfloat) |s| { s.gl.clear_depthf(d) }
    fn glClearStencil(v: GLint) |s| { s.gl.clear_stencil(v) }
    fn glColorMask(red: GLboolean, green: GLboolean, blue: GLboolean, alpha: GLboolean) |s| {
        s.gl.color_mask(red != 0, green != 0, blue != 0, alpha != 0)
    }
    fn glCompileShader(shader: GLuint) |s| { s.gl.compile_shader(shader) }
    fn glCompressedTexImage2D(target: GLenum, level: GLint, internalformat: GLenum, width: GLsizei,
        height: GLsizei, border: GLint, image_size: GLsizei, data: *const c_void) |s| {
        if es3(s) {
            return s.gl.compressed_tex_image_2d_at(target, level, internalformat, width, height, border, image_size,
                data as usize);
        }
        let data = bytes(data, count(image_size));
        s.gl.compressed_tex_image_2d(target, level, internalformat, width, height, border, image_size, data)
    }
    fn glCompressedTexSubImage2D(target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint,
        width: GLsizei, height: GLsizei, format: GLenum, image_size: GLsizei, data: *const c_void) |s| {
        if es3(s) {
            return s.gl.compressed_tex_sub_image_2d_at(target, level, xoffset, yoffset, width, height, format,
                image_size, data as usize);
        }
        let data = bytes(data, count(image_size));
        s.gl.compressed_tex_sub_image_2d(target, level, xoffset, yoffset, width, height, format, image_size, data)
    }
    fn glCopyTexImage2D(target: GLenum, level: GLint, internalformat: GLenum, x: GLint, y: GLint,
        width: GLsizei, height: GLsizei, border: GLint) |s| {
        s.gl.copy_tex_image_2d(target, level, internalformat, x, y, width, height, border)
    }
    fn glCopyTexSubImage2D(target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, x: GLint,
        y: GLint, width: GLsizei, height: GLsizei) |s| {
        s.gl.copy_tex_sub_image_2d(target, level, xoffset, yoffset, x, y, width, height)
    }
    fn glCreateProgram() -> GLuint |s| { s.gl.create_program() }
    fn glCreateShader(ty: GLenum) -> GLuint |s| { s.gl.create_shader(ty) }
    fn glCullFace(mode: GLenum) |s| { s.gl.cull_face(mode) }
    fn glDeleteBuffers(n: GLsizei, buffers: *const GLuint) |s| { s.gl.delete_buffers(n, slice(buffers, count(n))) }
    fn glDeleteFramebuffers(n: GLsizei, framebuffers: *const GLuint) |s| {
        s.gl.delete_framebuffers(n, slice(framebuffers, count(n)))
    }
    fn glDeleteProgram(program: GLuint) |s| { s.gl.delete_program(program) }
    fn glDeleteRenderbuffers(n: GLsizei, renderbuffers: *const GLuint) |s| {
        s.gl.delete_renderbuffers(n, slice(renderbuffers, count(n)))
    }
    fn glDeleteShader(shader: GLuint) |s| { s.gl.delete_shader(shader) }
    fn glDeleteTextures(n: GLsizei, textures: *const GLuint) |s| { s.gl.delete_textures(n, slice(textures, count(n))) }
    fn glDepthFunc(func: GLenum) |s| { s.gl.depth_func(func) }
    fn glDepthMask(flag: GLboolean) |s| { s.gl.depth_mask(flag != 0) }
    fn glDepthRangef(n: GLfloat, f: GLfloat) |s| { s.gl.depth_rangef(n, f) }
    fn glDetachShader(program: GLuint, shader: GLuint) |s| { s.gl.detach_shader(program, shader) }
    fn glDisable(cap: GLenum) |s| { s.gl.disable(cap) }
    fn glDisableVertexAttribArray(index: GLuint) |s| { s.gl.disable_vertex_attrib_array(index) }
    fn glDrawArrays(mode: GLenum, first: GLint, n: GLsizei) |s| { s.gl.draw_arrays(mode, first, n) }
    fn glDrawElements(mode: GLenum, n: GLsizei, ty: GLenum, indices: *const c_void) |s| {
        s.gl.draw_elements(mode, n, ty, indices as usize)
    }
    fn glEnable(cap: GLenum) |s| { s.gl.enable(cap) }
    fn glEnableVertexAttribArray(index: GLuint) |s| { s.gl.enable_vertex_attrib_array(index) }
    fn glFinish() |s| { s.gl.finish() }
    fn glGetFragDataIndexEXT(program: GLuint, n: *const GLchar) -> GLint |s| {
        s.gl.get_frag_data_index_ext(program, &name(n))
    }
    fn glInsertEventMarkerEXT(length: GLsizei, marker: *const GLchar) |s| {
        s.gl.insert_event_marker_ext(&marker_text(length, marker))
    }
    fn glPushGroupMarkerEXT(length: GLsizei, marker: *const GLchar) |s| {
        s.gl.push_group_marker_ext(&marker_text(length, marker))
    }
    fn glPopGroupMarkerEXT() |s| { s.gl.pop_group_marker_ext() }
    fn glGenQueriesEXT(n: GLsizei, ids: *mut GLuint) |s| { s.gl.gen_queries_ext(n, slice_mut(ids, count(n))) }
    fn glDeleteQueriesEXT(n: GLsizei, ids: *const GLuint) |s| { s.gl.delete_queries_ext(n, slice(ids, count(n))) }
    fn glIsQueryEXT(id: GLuint) -> GLboolean |s| { s.gl.is_query_ext(id).into() }
    fn glBeginQueryEXT(target: GLenum, id: GLuint) |s| { s.gl.begin_query_ext(target, id) }
    fn glEndQueryEXT(target: GLenum) |s| { s.gl.end_query_ext(target) }
    fn glQueryCounterEXT(id: GLuint, target: GLenum) |s| { s.gl.query_counter_ext(id, target) }
    fn glGetQueryivEXT(target: GLenum, pname: GLenum, params: *mut GLint) |s| {
        if let Some(v) = s.gl.get_queryiv_ext(target, pname) {
            put(params, v)
        }
    }
    fn glGetQueryObjectivEXT(id: GLuint, pname: GLenum, params: *mut GLint) |s| {
        if let Some(v) = s.gl.get_query_objectiv_ext(id, pname) {
            put(params, v)
        }
    }
    fn glGetQueryObjectuivEXT(id: GLuint, pname: GLenum, params: *mut GLuint) |s| {
        if let Some(v) = s.gl.get_query_objectuiv_ext(id, pname) {
            put(params, v)
        }
    }
    fn glGetQueryObjecti64vEXT(id: GLuint, pname: GLenum, params: *mut i64) |s| {
        if let Some(v) = s.gl.get_query_objecti64v_ext(id, pname) {
            put(params, v)
        }
    }
    fn glGetQueryObjectui64vEXT(id: GLuint, pname: GLenum, params: *mut u64) |s| {
        if let Some(v) = s.gl.get_query_objectui64v_ext(id, pname) {
            put(params, v)
        }
    }
    fn glGetInteger64vEXT(pname: GLenum, data: *mut i64) |s| { put_all(data, &s.gl.get_integer64v_ext(pname)) }
    fn glFlush() |s| { s.gl.flush() }
    fn glFramebufferRenderbuffer(target: GLenum, attachment: GLenum, renderbuffertarget: GLenum,
        renderbuffer: GLuint) |s| {
        s.gl.framebuffer_renderbuffer(target, attachment, renderbuffertarget, renderbuffer)
    }
    fn glFramebufferTexture2D(target: GLenum, attachment: GLenum, textarget: GLenum, texture: GLuint,
        level: GLint) |s| {
        s.gl.framebuffer_texture_2d(target, attachment, textarget, texture, level)
    }
    fn glFrontFace(mode: GLenum) |s| { s.gl.front_face(mode) }
    fn glGenBuffers(n: GLsizei, buffers: *mut GLuint) |s| { s.gl.gen_buffers(n, slice_mut(buffers, count(n))) }
    fn glGenerateMipmap(target: GLenum) |s| { s.gl.generate_mipmap(target) }
    fn glGenFramebuffers(n: GLsizei, framebuffers: *mut GLuint) |s| {
        s.gl.gen_framebuffers(n, slice_mut(framebuffers, count(n)))
    }
    fn glGenRenderbuffers(n: GLsizei, renderbuffers: *mut GLuint) |s| {
        s.gl.gen_renderbuffers(n, slice_mut(renderbuffers, count(n)))
    }
    fn glGenTextures(n: GLsizei, textures: *mut GLuint) |s| { s.gl.gen_textures(n, slice_mut(textures, count(n))) }
    fn glGetActiveAttrib(program: GLuint, index: GLuint, buf_size: GLsizei, length: *mut GLsizei,
        size: *mut GLint, ty: *mut GLenum, n: *mut GLchar) |s| {
        if bad_buf_size(s, buf_size) {
            return;
        }
        if let Some(info) = s.gl.get_active_attrib(program, index) {
            put(size, info.size);
            put(ty, info.ty);
            put_string(buf_size, length, n, info.name.as_bytes());
        }
    }
    fn glGetActiveUniform(program: GLuint, index: GLuint, buf_size: GLsizei, length: *mut GLsizei,
        size: *mut GLint, ty: *mut GLenum, n: *mut GLchar) |s| {
        if bad_buf_size(s, buf_size) {
            return;
        }
        if let Some(info) = s.gl.get_active_uniform(program, index) {
            put(size, info.size);
            put(ty, info.ty);
            put_string(buf_size, length, n, info.name.as_bytes());
        }
    }
    fn glGetAttachedShaders(program: GLuint, max_count: GLsizei, n: *mut GLsizei, shaders: *mut GLuint) |s| {
        if max_count < 0 {
            s.error(GL_INVALID_VALUE);
            return;
        }
        let list = s.gl.get_attached_shaders(program, max_count);
        let list = &list[..list.len().min(max_count as usize)];
        put_all(shaders, list);
        put(n, list.len() as GLsizei);
    }
    fn glGetAttribLocation(program: GLuint, n: *const GLchar) -> GLint |s| {
        s.gl.get_attrib_location(program, &name(n))
    }
    fn glGetBooleanv(pname: GLenum, data: *mut GLboolean) |s| {
        let v: Vec<GLboolean> = s.gl.get_booleanv(pname).into_iter().map(GLboolean::from).collect();
        put_all(data, &v)
    }
    fn glGetBufferParameteriv(target: GLenum, pname: GLenum, params: *mut GLint) |s| {
        if let Some(v) = s.gl.get_buffer_parameteriv(target, pname) {
            put(params, v)
        }
    }
    fn glGetError() -> GLenum |s| { s.get_error() }
    fn glGetFloatv(pname: GLenum, data: *mut GLfloat) |s| { put_all(data, &s.gl.get_floatv(pname)) }
    fn glGetFramebufferAttachmentParameteriv(target: GLenum, attachment: GLenum, pname: GLenum,
        params: *mut GLint) |s| {
        if let Some(v) = s.gl.get_framebuffer_attachment_parameteriv(target, attachment, pname) {
            put(params, v)
        }
    }
    fn glGetIntegerv(pname: GLenum, data: *mut GLint) |s| { put_all(data, &s.gl.get_integerv(pname)) }
    fn glGetProgramiv(program: GLuint, pname: GLenum, params: *mut GLint) |s| {
        if let Some(v) = s.gl.get_programiv(program, pname) {
            put(params, v)
        }
    }
    fn glGetProgramInfoLog(program: GLuint, buf_size: GLsizei, length: *mut GLsizei, log: *mut GLchar) |s| {
        if bad_buf_size(s, buf_size) {
            return;
        }
        if let Some(text) = s.gl.get_program_info_log(program) {
            put_string(buf_size, length, log, text.as_bytes())
        }
    }
    fn glGetRenderbufferParameteriv(target: GLenum, pname: GLenum, params: *mut GLint) |s| {
        if let Some(v) = s.gl.get_renderbuffer_parameteriv(target, pname) {
            put(params, v)
        }
    }
    fn glGetShaderiv(shader: GLuint, pname: GLenum, params: *mut GLint) |s| {
        if let Some(v) = s.gl.get_shaderiv(shader, pname) {
            put(params, v)
        }
    }
    fn glGetShaderInfoLog(shader: GLuint, buf_size: GLsizei, length: *mut GLsizei, log: *mut GLchar) |s| {
        if bad_buf_size(s, buf_size) {
            return;
        }
        if let Some(text) = s.gl.get_shader_info_log(shader) {
            put_string(buf_size, length, log, text.as_bytes())
        }
    }
    fn glGetShaderPrecisionFormat(shadertype: GLenum, precisiontype: GLenum, range: *mut GLint,
        precision: *mut GLint) |s| {
        if let Some(f) = s.gl.get_shader_precision_format(shadertype, precisiontype) {
            put_all(range, &f.range);
            put(precision, f.precision);
        }
    }
    fn glGetShaderSource(shader: GLuint, buf_size: GLsizei, length: *mut GLsizei, source: *mut GLchar) |s| {
        if bad_buf_size(s, buf_size) {
            return;
        }
        if let Some(text) = s.gl.get_shader_source(shader) {
            put_string(buf_size, length, source, &text)
        }
    }
    fn glGetString(n: GLenum) -> *const GLubyte |s| {
        match s.gl.get_string(n) {
            Some(text) => s.cache_string(n, text),
            None => std::ptr::null(),
        }
    }
    fn glGetTexParameterfv(target: GLenum, pname: GLenum, params: *mut GLfloat) |s| {
        if let Some(v) = s.gl.get_tex_parameterfv(target, pname) {
            put(params, v)
        }
    }
    fn glGetTexParameteriv(target: GLenum, pname: GLenum, params: *mut GLint) |s| {
        if let Some(v) = s.gl.get_tex_parameteriv(target, pname) {
            put(params, v)
        }
    }
    fn glGetUniformfv(program: GLuint, location: GLint, params: *mut GLfloat) |s| {
        put_all(params, &s.gl.get_uniformfv(program, location))
    }
    fn glGetUniformiv(program: GLuint, location: GLint, params: *mut GLint) |s| {
        put_all(params, &s.gl.get_uniformiv(program, location))
    }
    fn glGetUniformLocation(program: GLuint, n: *const GLchar) -> GLint |s| {
        s.gl.get_uniform_location(program, &name(n))
    }
    fn glGetVertexAttribfv(index: GLuint, pname: GLenum, params: *mut GLfloat) |s| {
        put_all(params, &s.gl.get_vertex_attribfv(index, pname))
    }
    fn glGetVertexAttribiv(index: GLuint, pname: GLenum, params: *mut GLint) |s| {
        put_all(params, &s.gl.get_vertex_attribiv(index, pname))
    }
    fn glGetVertexAttribPointerv(index: GLuint, pname: GLenum, pointer: *mut *mut c_void) |s| {
        if let Some(p) = s.gl.get_vertex_attrib_pointerv(index, pname) {
            put(pointer, p as *mut c_void)
        }
    }
    fn glHint(target: GLenum, mode: GLenum) |s| { s.gl.hint(target, mode) }
    fn glIsBuffer(buffer: GLuint) -> GLboolean |s| { s.gl.is_buffer(buffer).into() }
    fn glIsEnabled(cap: GLenum) -> GLboolean |s| { s.gl.is_enabled(cap).into() }
    fn glIsFramebuffer(framebuffer: GLuint) -> GLboolean |s| { s.gl.is_framebuffer(framebuffer).into() }
    fn glIsProgram(program: GLuint) -> GLboolean |s| { s.gl.is_program(program).into() }
    fn glIsRenderbuffer(renderbuffer: GLuint) -> GLboolean |s| { s.gl.is_renderbuffer(renderbuffer).into() }
    fn glIsShader(shader: GLuint) -> GLboolean |s| { s.gl.is_shader(shader).into() }
    fn glIsTexture(texture: GLuint) -> GLboolean |s| { s.gl.is_texture(texture).into() }
    fn glLineWidth(width: GLfloat) |s| { s.gl.line_width(width) }
    fn glLinkProgram(program: GLuint) |s| { s.gl.link_program(program) }
    fn glPixelStorei(pname: GLenum, param: GLint) |s| { s.gl.pixel_storei(pname, param) }
    fn glPolygonOffset(factor: GLfloat, units: GLfloat) |s| { s.gl.polygon_offset(factor, units) }
    fn glReadPixels(x: GLint, y: GLint, width: GLsizei, height: GLsizei, format: GLenum, ty: GLenum,
        pixels: *mut c_void) |s| {
        if es3(s) {
            return s.gl.read_pixels_at(x, y, width, height, format, ty, pixels as usize);
        }
        let n = s.gl.client_image_size(width, height, format, ty, true);
        s.gl.read_pixels(x, y, width, height, format, ty, bytes_mut(pixels, n))
    }
    fn glReleaseShaderCompiler() |s| { s.gl.release_shader_compiler() }
    fn glRenderbufferStorage(target: GLenum, internalformat: GLenum, width: GLsizei, height: GLsizei) |s| {
        s.gl.renderbuffer_storage(target, internalformat, width, height)
    }
    fn glSampleCoverage(value: GLfloat, invert: GLboolean) |s| { s.gl.sample_coverage(value, invert != 0) }
    fn glScissor(x: GLint, y: GLint, width: GLsizei, height: GLsizei) |s| { s.gl.scissor(x, y, width, height) }
    fn glShaderBinary(n: GLsizei, shaders: *const GLuint, binaryformat: GLenum, binary: *const c_void,
        length: GLsizei) |s| {
        s.gl.shader_binary(n, slice(shaders, count(n)), binaryformat, bytes(binary, count(length)))
    }
    fn glShaderSource(shader: GLuint, n: GLsizei, strings: *const *const GLchar, lengths: *const GLint) |s| {
        let ptrs = slice(strings, count(n));
        let lens = slice(lengths, if lengths.is_null() { 0 } else { ptrs.len() });
        let parts: Vec<&[u8]> = ptrs
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if p.is_null() {
                    return &[][..];
                }
                match lens.get(i) {
                    Some(&l) if l >= 0 => slice(*p as *const u8, l as usize),
                    _ => CStr::from_ptr(*p).to_bytes(),
                }
            })
            .collect();
        s.gl.shader_source(shader, n, &parts)
    }
    fn glStencilFunc(func: GLenum, reference: GLint, mask: GLuint) |s| { s.gl.stencil_func(func, reference, mask) }
    fn glStencilFuncSeparate(face: GLenum, func: GLenum, reference: GLint, mask: GLuint) |s| {
        s.gl.stencil_func_separate(face, func, reference, mask)
    }
    fn glStencilMask(mask: GLuint) |s| { s.gl.stencil_mask(mask) }
    fn glStencilMaskSeparate(face: GLenum, mask: GLuint) |s| { s.gl.stencil_mask_separate(face, mask) }
    fn glStencilOp(fail: GLenum, zfail: GLenum, zpass: GLenum) |s| { s.gl.stencil_op(fail, zfail, zpass) }
    fn glStencilOpSeparate(face: GLenum, sfail: GLenum, dpfail: GLenum, dppass: GLenum) |s| {
        s.gl.stencil_op_separate(face, sfail, dpfail, dppass)
    }
    fn glTexImage2D(target: GLenum, level: GLint, internalformat: GLint, width: GLsizei, height: GLsizei,
        border: GLint, format: GLenum, ty: GLenum, pixels: *const c_void) |s| {
        if es3(s) {
            return s.gl.tex_image_2d_at(target, level, internalformat, width, height, border, format, ty,
                pixels as usize);
        }
        let n = s.gl.client_image_size(width, height, format, ty, false);
        let data = (!pixels.is_null()).then(|| bytes(pixels, n));
        s.gl.tex_image_2d(target, level, internalformat, width, height, border, format, ty, data)
    }
    fn glTexParameterf(target: GLenum, pname: GLenum, param: GLfloat) |s| { s.gl.tex_parameterf(target, pname, param) }
    fn glTexParameterfv(target: GLenum, pname: GLenum, params: *const GLfloat) |s| {
        s.gl.tex_parameterfv(target, pname, slice(params, 1))
    }
    fn glTexParameteri(target: GLenum, pname: GLenum, param: GLint) |s| { s.gl.tex_parameteri(target, pname, param) }
    fn glTexParameteriv(target: GLenum, pname: GLenum, params: *const GLint) |s| {
        s.gl.tex_parameteriv(target, pname, slice(params, 1))
    }
    fn glTexSubImage2D(target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, width: GLsizei,
        height: GLsizei, format: GLenum, ty: GLenum, pixels: *const c_void) |s| {
        if es3(s) {
            return s.gl.tex_sub_image_2d_at(target, level, xoffset, yoffset, width, height, format, ty,
                pixels as usize);
        }
        let n = s.gl.client_image_size(width, height, format, ty, false);
        s.gl.tex_sub_image_2d(target, level, xoffset, yoffset, width, height, format, ty, bytes(pixels, n))
    }
    fn glUniform1f(location: GLint, v0: GLfloat) |s| { s.gl.uniform_1f(location, v0) }
    fn glUniform1fv(location: GLint, n: GLsizei, value: *const GLfloat) |s| {
        s.gl.uniform_1fv(location, n, slice(value, count(n)))
    }
    fn glUniform1i(location: GLint, v0: GLint) |s| { s.gl.uniform_1i(location, v0) }
    fn glUniform1iv(location: GLint, n: GLsizei, value: *const GLint) |s| {
        s.gl.uniform_1iv(location, n, slice(value, count(n)))
    }
    fn glUniform2f(location: GLint, v0: GLfloat, v1: GLfloat) |s| { s.gl.uniform_2f(location, v0, v1) }
    fn glUniform2fv(location: GLint, n: GLsizei, value: *const GLfloat) |s| {
        s.gl.uniform_2fv(location, n, slice(value, 2 * count(n)))
    }
    fn glUniform2i(location: GLint, v0: GLint, v1: GLint) |s| { s.gl.uniform_2i(location, v0, v1) }
    fn glUniform2iv(location: GLint, n: GLsizei, value: *const GLint) |s| {
        s.gl.uniform_2iv(location, n, slice(value, 2 * count(n)))
    }
    fn glUniform3f(location: GLint, v0: GLfloat, v1: GLfloat, v2: GLfloat) |s| {
        s.gl.uniform_3f(location, v0, v1, v2)
    }
    fn glUniform3fv(location: GLint, n: GLsizei, value: *const GLfloat) |s| {
        s.gl.uniform_3fv(location, n, slice(value, 3 * count(n)))
    }
    fn glUniform3i(location: GLint, v0: GLint, v1: GLint, v2: GLint) |s| { s.gl.uniform_3i(location, v0, v1, v2) }
    fn glUniform3iv(location: GLint, n: GLsizei, value: *const GLint) |s| {
        s.gl.uniform_3iv(location, n, slice(value, 3 * count(n)))
    }
    fn glUniform4f(location: GLint, v0: GLfloat, v1: GLfloat, v2: GLfloat, v3: GLfloat) |s| {
        s.gl.uniform_4f(location, v0, v1, v2, v3)
    }
    fn glUniform4fv(location: GLint, n: GLsizei, value: *const GLfloat) |s| {
        s.gl.uniform_4fv(location, n, slice(value, 4 * count(n)))
    }
    fn glUniform4i(location: GLint, v0: GLint, v1: GLint, v2: GLint, v3: GLint) |s| {
        s.gl.uniform_4i(location, v0, v1, v2, v3)
    }
    fn glUniform4iv(location: GLint, n: GLsizei, value: *const GLint) |s| {
        s.gl.uniform_4iv(location, n, slice(value, 4 * count(n)))
    }
    fn glUniformMatrix2fv(location: GLint, n: GLsizei, transpose: GLboolean, value: *const GLfloat) |s| {
        s.gl.uniform_matrix_2fv(location, n, transpose != 0, slice(value, 4 * count(n)))
    }
    fn glUniformMatrix3fv(location: GLint, n: GLsizei, transpose: GLboolean, value: *const GLfloat) |s| {
        s.gl.uniform_matrix_3fv(location, n, transpose != 0, slice(value, 9 * count(n)))
    }
    fn glUniformMatrix4fv(location: GLint, n: GLsizei, transpose: GLboolean, value: *const GLfloat) |s| {
        s.gl.uniform_matrix_4fv(location, n, transpose != 0, slice(value, 16 * count(n)))
    }
    fn glUseProgram(program: GLuint) |s| { s.gl.use_program(program) }
    fn glValidateProgram(program: GLuint) |s| { s.gl.validate_program(program) }
    fn glVertexAttrib1f(index: GLuint, x: GLfloat) |s| { s.gl.vertex_attrib_1f(index, x) }
    fn glVertexAttrib1fv(index: GLuint, v: *const GLfloat) |s| { s.gl.vertex_attrib_1fv(index, slice(v, 1)) }
    fn glVertexAttrib2f(index: GLuint, x: GLfloat, y: GLfloat) |s| { s.gl.vertex_attrib_2f(index, x, y) }
    fn glVertexAttrib2fv(index: GLuint, v: *const GLfloat) |s| { s.gl.vertex_attrib_2fv(index, slice(v, 2)) }
    fn glVertexAttrib3f(index: GLuint, x: GLfloat, y: GLfloat, z: GLfloat) |s| {
        s.gl.vertex_attrib_3f(index, x, y, z)
    }
    fn glVertexAttrib3fv(index: GLuint, v: *const GLfloat) |s| { s.gl.vertex_attrib_3fv(index, slice(v, 3)) }
    fn glVertexAttrib4f(index: GLuint, x: GLfloat, y: GLfloat, z: GLfloat, w: GLfloat) |s| {
        s.gl.vertex_attrib_4f(index, x, y, z, w)
    }
    fn glVertexAttrib4fv(index: GLuint, v: *const GLfloat) |s| { s.gl.vertex_attrib_4fv(index, slice(v, 4)) }
    fn glVertexAttribPointer(index: GLuint, size: GLint, ty: GLenum, normalized: GLboolean, stride: GLsizei,
        pointer: *const c_void) |s| {
        s.gl.vertex_attrib_pointer(index, size, ty, normalized != 0, stride, pointer as usize)
    }
    fn glViewport(x: GLint, y: GLint, width: GLsizei, height: GLsizei) |s| { s.gl.viewport(x, y, width, height) }
}

