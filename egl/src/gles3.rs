//! The OpenGL ES 3.0 entry points that ES 2.0 lacks, forwarding to the
//! `gl_wgpu_core::Context` method of the same name.

#![allow(non_snake_case, clippy::missing_safety_doc, clippy::too_many_arguments)]

use std::ffi::c_void;

use gl_wgpu_core::SyncHandle;

use crate::current::{with_gl, GlState};
use crate::gles2::{bytes, count, name, put, put_all, put_string, slice, slice_mut};
use crate::types::*;

const GL_COLOR: GLenum = 0x1800;
const GL_TEXTURE_BORDER_COLOR: GLenum = 0x1004;
const GL_INTERLEAVED_ATTRIBS: GLenum = 0x8C8C;
const GL_SEPARATE_ATTRIBS: GLenum = 0x8C8D;
const GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS: GLenum = 0x8C8B;
/// `cache_string` key space for `glGetStringi`, disjoint from GL enums.
const STRINGI_KEY: u32 = 0x8000_0000;

fn sync(p: *const c_void) -> SyncHandle {
    p as usize as SyncHandle
}

fn bad_buf_size(s: &mut GlState, buf_size: GLsizei) -> bool {
    if buf_size < 0 {
        s.error(GL_INVALID_VALUE);
        return true;
    }
    false
}

/// Copies at most `buf_size` values and writes the number copied to `length`.
unsafe fn put_some<T: Copy>(buf_size: GLsizei, length: *mut GLsizei, out: *mut T, v: &[T]) {
    let n = v.len().min(count(buf_size));
    put_all(out, &v[..n]);
    put(length, n as GLsizei);
}

unsafe fn names(n: GLsizei, p: *const *const GLchar) -> Vec<String> {
    slice(p, count(n)).iter().map(|&s| name(s)).collect()
}

fn sampler_param_count(pname: GLenum) -> usize {
    if pname == GL_TEXTURE_BORDER_COLOR {
        4
    } else {
        1
    }
}

fn clear_buffer_count(buffer: GLenum) -> usize {
    if buffer == GL_COLOR {
        4
    } else {
        1
    }
}

entry_points! {
    fn glBeginQuery(target: GLenum, id: GLuint) |s| { s.gl.begin_query(target, id) }
    fn glBeginTransformFeedback(primitive_mode: GLenum) |s| { s.gl.begin_transform_feedback(primitive_mode) }
    fn glBindBufferBase(target: GLenum, index: GLuint, buffer: GLuint) |s| {
        s.gl.bind_buffer_base(target, index, buffer)
    }
    fn glBindBufferRange(target: GLenum, index: GLuint, buffer: GLuint, offset: GLintptr, size: GLsizeiptr) |s| {
        s.gl.bind_buffer_range(target, index, buffer, offset, size)
    }
    fn glBindSampler(unit: GLuint, sampler: GLuint) |s| { s.gl.bind_sampler(unit, sampler) }
    fn glBindTransformFeedback(target: GLenum, id: GLuint) |s| { s.gl.bind_transform_feedback(target, id) }
    fn glBindVertexArray(array: GLuint) |s| { s.gl.bind_vertex_array(array) }
    fn glBlitFramebuffer(src_x0: GLint, src_y0: GLint, src_x1: GLint, src_y1: GLint, dst_x0: GLint,
        dst_y0: GLint, dst_x1: GLint, dst_y1: GLint, mask: GLbitfield, filter: GLenum) |s| {
        s.gl.blit_framebuffer(src_x0, src_y0, src_x1, src_y1, dst_x0, dst_y0, dst_x1, dst_y1, mask, filter)
    }
    fn glClearBufferfi(buffer: GLenum, drawbuffer: GLint, depth: GLfloat, stencil: GLint) |s| {
        s.gl.clear_bufferfi(buffer, drawbuffer, depth, stencil)
    }
    fn glClearBufferfv(buffer: GLenum, drawbuffer: GLint, value: *const GLfloat) |s| {
        s.gl.clear_bufferfv(buffer, drawbuffer, slice(value, clear_buffer_count(buffer)))
    }
    fn glClearBufferiv(buffer: GLenum, drawbuffer: GLint, value: *const GLint) |s| {
        s.gl.clear_bufferiv(buffer, drawbuffer, slice(value, clear_buffer_count(buffer)))
    }
    fn glClearBufferuiv(buffer: GLenum, drawbuffer: GLint, value: *const GLuint) |s| {
        s.gl.clear_bufferuiv(buffer, drawbuffer, slice(value, clear_buffer_count(buffer)))
    }
    fn glClientWaitSync(sync_: *mut c_void, flags: GLbitfield, timeout: u64) -> GLenum |s| {
        s.gl.client_wait_sync(sync(sync_), flags, timeout)
    }
    fn glCompressedTexImage3D(target: GLenum, level: GLint, internalformat: GLenum, width: GLsizei,
        height: GLsizei, depth: GLsizei, border: GLint, image_size: GLsizei, data: *const c_void) |s| {
        s.gl.compressed_tex_image_3d(target, level, internalformat, width, height, depth, border, image_size,
            data as usize)
    }
    fn glCompressedTexSubImage3D(target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint,
        width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, image_size: GLsizei,
        data: *const c_void) |s| {
        s.gl.compressed_tex_sub_image_3d(target, level, xoffset, yoffset, zoffset, width, height, depth, format,
            image_size, data as usize)
    }
    fn glCopyBufferSubData(read_target: GLenum, write_target: GLenum, read_offset: GLintptr,
        write_offset: GLintptr, size: GLsizeiptr) |s| {
        s.gl.copy_buffer_sub_data(read_target, write_target, read_offset, write_offset, size)
    }
    fn glCopyTexSubImage3D(target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint,
        x: GLint, y: GLint, width: GLsizei, height: GLsizei) |s| {
        s.gl.copy_tex_sub_image_3d(target, level, xoffset, yoffset, zoffset, x, y, width, height)
    }
    fn glDeleteQueries(n: GLsizei, ids: *const GLuint) |s| { s.gl.delete_queries(n, slice(ids, count(n))) }
    fn glDeleteSamplers(n: GLsizei, samplers: *const GLuint) |s| {
        s.gl.delete_samplers(n, slice(samplers, count(n)))
    }
    fn glDeleteSync(sync_: *mut c_void) |s| { s.gl.delete_sync(sync(sync_)) }
    fn glDeleteTransformFeedbacks(n: GLsizei, ids: *const GLuint) |s| {
        s.gl.delete_transform_feedbacks(n, slice(ids, count(n)))
    }
    fn glDeleteVertexArrays(n: GLsizei, arrays: *const GLuint) |s| {
        s.gl.delete_vertex_arrays(n, slice(arrays, count(n)))
    }
    fn glDrawArraysInstanced(mode: GLenum, first: GLint, n: GLsizei, instance_count: GLsizei) |s| {
        s.gl.draw_arrays_instanced(mode, first, n, instance_count)
    }
    fn glDrawBuffers(n: GLsizei, bufs: *const GLenum) |s| { s.gl.draw_buffers(n, slice(bufs, count(n))) }
    fn glDrawElementsInstanced(mode: GLenum, n: GLsizei, ty: GLenum, indices: *const c_void,
        instance_count: GLsizei) |s| {
        s.gl.draw_elements_instanced(mode, n, ty, indices as usize, instance_count)
    }
    fn glDrawRangeElements(mode: GLenum, start: GLuint, end: GLuint, n: GLsizei, ty: GLenum,
        indices: *const c_void) |s| {
        s.gl.draw_range_elements(mode, start, end, n, ty, indices as usize)
    }
    fn glEndQuery(target: GLenum) |s| { s.gl.end_query(target) }
    fn glEndTransformFeedback() |s| { s.gl.end_transform_feedback() }
    fn glFenceSync(condition: GLenum, flags: GLbitfield) -> *mut c_void |s| {
        s.gl.fence_sync(condition, flags) as usize as *mut c_void
    }
    fn glFlushMappedBufferRange(target: GLenum, offset: GLintptr, length: GLsizeiptr) |s| {
        s.gl.flush_mapped_buffer_range(target, offset, length)
    }
    fn glFramebufferTextureLayer(target: GLenum, attachment: GLenum, texture: GLuint, level: GLint,
        layer: GLint) |s| {
        s.gl.framebuffer_texture_layer(target, attachment, texture, level, layer)
    }
    fn glGenQueries(n: GLsizei, ids: *mut GLuint) |s| { s.gl.gen_queries(n, slice_mut(ids, count(n))) }
    fn glGenSamplers(n: GLsizei, samplers: *mut GLuint) |s| {
        s.gl.gen_samplers(n, slice_mut(samplers, count(n)))
    }
    fn glGenTransformFeedbacks(n: GLsizei, ids: *mut GLuint) |s| {
        s.gl.gen_transform_feedbacks(n, slice_mut(ids, count(n)))
    }
    fn glGenVertexArrays(n: GLsizei, arrays: *mut GLuint) |s| {
        s.gl.gen_vertex_arrays(n, slice_mut(arrays, count(n)))
    }
    fn glGetActiveUniformBlockName(program: GLuint, index: GLuint, buf_size: GLsizei, length: *mut GLsizei,
        block_name: *mut GLchar) |s| {
        if bad_buf_size(s, buf_size) {
            return;
        }
        if let Some(text) = s.gl.get_active_uniform_block_name(program, index) {
            put_string(buf_size, length, block_name, text.as_bytes())
        }
    }
    fn glGetActiveUniformBlockiv(program: GLuint, index: GLuint, pname: GLenum, params: *mut GLint) |s| {
        if let Some(v) = s.gl.get_active_uniform_blockiv(program, index, pname) {
            put_all(params, &v)
        }
    }
    fn glGetActiveUniformsiv(program: GLuint, n: GLsizei, indices: *const GLuint, pname: GLenum,
        params: *mut GLint) |s| {
        if n < 0 {
            return s.error(GL_INVALID_VALUE);
        }
        if let Some(v) = s.gl.get_active_uniformsiv(program, slice(indices, count(n)), pname) {
            put_all(params, &v[..v.len().min(count(n))])
        }
    }
    fn glGetBufferParameteri64v(target: GLenum, pname: GLenum, params: *mut i64) |s| {
        if let Some(v) = s.gl.get_buffer_parameteri64v(target, pname) {
            put(params, v)
        }
    }
    fn glGetBufferPointerv(target: GLenum, pname: GLenum, params: *mut *mut c_void) |s| {
        let p = s.gl.get_buffer_pointerv(target, pname);
        put(params, p as *mut c_void)
    }
    fn glGetFragDataLocation(program: GLuint, n: *const GLchar) -> GLint |s| {
        s.gl.get_frag_data_location(program, &name(n))
    }
    fn glGetInteger64i_v(target: GLenum, index: GLuint, data: *mut i64) |s| {
        put_all(data, &s.gl.get_integer64i_v(target, index))
    }
    fn glGetInteger64v(pname: GLenum, data: *mut i64) |s| { put_all(data, &s.gl.get_integer64v(pname)) }
    fn glGetIntegeri_v(target: GLenum, index: GLuint, data: *mut GLint) |s| {
        put_all(data, &s.gl.get_integeri_v(target, index))
    }
    fn glGetInternalformativ(target: GLenum, internalformat: GLenum, pname: GLenum, buf_size: GLsizei,
        params: *mut GLint) |s| {
        if bad_buf_size(s, buf_size) {
            return;
        }
        if let Some(v) = s.gl.get_internalformativ(target, internalformat, pname) {
            put_some(buf_size, std::ptr::null_mut(), params, &v)
        }
    }
    fn glGetProgramBinary(program: GLuint, buf_size: GLsizei, length: *mut GLsizei, binary_format: *mut GLenum,
        binary: *mut c_void) |s| {
        if bad_buf_size(s, buf_size) {
            return;
        }
        if let Some((format, data)) = s.gl.get_program_binary(program) {
            if data.len() > count(buf_size) {
                return s.error(GL_INVALID_OPERATION);
            }
            put_all(binary as *mut u8, &data);
            put(length, data.len() as GLsizei);
            put(binary_format, format);
        }
    }
    fn glGetQueryObjectuiv(id: GLuint, pname: GLenum, params: *mut GLuint) |s| {
        if let Some(v) = s.gl.get_query_objectuiv(id, pname) {
            put(params, v)
        }
    }
    fn glGetQueryiv(target: GLenum, pname: GLenum, params: *mut GLint) |s| {
        if let Some(v) = s.gl.get_queryiv(target, pname) {
            put(params, v)
        }
    }
    fn glGetSamplerParameterfv(sampler: GLuint, pname: GLenum, params: *mut GLfloat) |s| {
        if let Some(v) = s.gl.get_sampler_parameterfv(sampler, pname) {
            put_all(params, &v)
        }
    }
    fn glGetSamplerParameteriv(sampler: GLuint, pname: GLenum, params: *mut GLint) |s| {
        if let Some(v) = s.gl.get_sampler_parameteriv(sampler, pname) {
            put_all(params, &v)
        }
    }
    fn glGetStringi(n: GLenum, index: GLuint) -> *const GLubyte |s| {
        match s.gl.get_stringi(n, index) {
            Some(text) => s.cache_string(STRINGI_KEY | (index & !STRINGI_KEY), text),
            None => std::ptr::null(),
        }
    }
    fn glGetSynciv(sync_: *mut c_void, pname: GLenum, buf_size: GLsizei, length: *mut GLsizei,
        values: *mut GLint) |s| {
        if bad_buf_size(s, buf_size) {
            return;
        }
        if let Some(v) = s.gl.get_synciv(sync(sync_), pname) {
            put_some(buf_size, length, values, &v)
        }
    }
    fn glGetTransformFeedbackVarying(program: GLuint, index: GLuint, buf_size: GLsizei, length: *mut GLsizei,
        size: *mut GLsizei, ty: *mut GLenum, n: *mut GLchar) |s| {
        if bad_buf_size(s, buf_size) {
            return;
        }
        if let Some(info) = s.gl.get_transform_feedback_varying(program, index) {
            put(size, info.size);
            put(ty, info.ty);
            put_string(buf_size, length, n, info.name.as_bytes());
        }
    }
    fn glGetUniformBlockIndex(program: GLuint, n: *const GLchar) -> GLuint |s| {
        s.gl.get_uniform_block_index(program, &name(n))
    }
    fn glGetUniformIndices(program: GLuint, n: GLsizei, uniform_names: *const *const GLchar,
        indices: *mut GLuint) |s| {
        if n < 0 {
            return s.error(GL_INVALID_VALUE);
        }
        let owned = names(n, uniform_names);
        let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
        if let Some(v) = s.gl.get_uniform_indices(program, &refs) {
            put_all(indices, &v[..v.len().min(count(n))])
        }
    }
    fn glGetUniformuiv(program: GLuint, location: GLint, params: *mut GLuint) |s| {
        put_all(params, &s.gl.get_uniformuiv(program, location))
    }
    fn glGetVertexAttribIiv(index: GLuint, pname: GLenum, params: *mut GLint) |s| {
        if let Some(v) = s.gl.get_vertex_attrib_iiv(index, pname) {
            put_all(params, &v)
        }
    }
    fn glGetVertexAttribIuiv(index: GLuint, pname: GLenum, params: *mut GLuint) |s| {
        if let Some(v) = s.gl.get_vertex_attrib_iuiv(index, pname) {
            put_all(params, &v)
        }
    }
    fn glInvalidateFramebuffer(target: GLenum, n: GLsizei, attachments: *const GLenum) |s| {
        s.gl.invalidate_framebuffer(target, n, slice(attachments, count(n)))
    }
    fn glInvalidateSubFramebuffer(target: GLenum, n: GLsizei, attachments: *const GLenum, x: GLint, y: GLint,
        width: GLsizei, height: GLsizei) |s| {
        s.gl.invalidate_sub_framebuffer(target, n, slice(attachments, count(n)), x, y, width, height)
    }
    fn glIsQuery(id: GLuint) -> GLboolean |s| { s.gl.is_query(id).into() }
    fn glIsSampler(sampler: GLuint) -> GLboolean |s| { s.gl.is_sampler(sampler).into() }
    fn glIsSync(sync_: *mut c_void) -> GLboolean |s| { s.gl.is_sync(sync(sync_)).into() }
    fn glIsTransformFeedback(id: GLuint) -> GLboolean |s| { s.gl.is_transform_feedback(id).into() }
    fn glIsVertexArray(array: GLuint) -> GLboolean |s| { s.gl.is_vertex_array(array).into() }
    fn glMapBufferRange(target: GLenum, offset: GLintptr, length: GLsizeiptr, access: GLbitfield)
        -> *mut c_void |s| {
        s.gl.map_buffer_range(target, offset, length, access) as *mut c_void
    }
    fn glPauseTransformFeedback() |s| { s.gl.pause_transform_feedback() }
    fn glProgramBinary(program: GLuint, binary_format: GLenum, binary: *const c_void, length: GLsizei) |s| {
        if length < 0 {
            return s.error(GL_INVALID_VALUE);
        }
        s.gl.program_binary(program, binary_format, bytes(binary, count(length)))
    }
    fn glProgramParameteri(program: GLuint, pname: GLenum, value: GLint) |s| {
        s.gl.program_parameteri(program, pname, value)
    }
    fn glReadBuffer(src: GLenum) |s| { s.gl.read_buffer(src) }
    fn glRenderbufferStorageMultisample(target: GLenum, samples: GLsizei, internalformat: GLenum,
        width: GLsizei, height: GLsizei) |s| {
        s.gl.renderbuffer_storage_multisample(target, samples, internalformat, width, height)
    }
    fn glResumeTransformFeedback() |s| { s.gl.resume_transform_feedback() }
    fn glSamplerParameterf(sampler: GLuint, pname: GLenum, param: GLfloat) |s| {
        s.gl.sampler_parameterf(sampler, pname, param)
    }
    fn glSamplerParameterfv(sampler: GLuint, pname: GLenum, params: *const GLfloat) |s| {
        s.gl.sampler_parameterfv(sampler, pname, slice(params, sampler_param_count(pname)))
    }
    fn glSamplerParameteri(sampler: GLuint, pname: GLenum, param: GLint) |s| {
        s.gl.sampler_parameteri(sampler, pname, param)
    }
    fn glSamplerParameteriv(sampler: GLuint, pname: GLenum, params: *const GLint) |s| {
        s.gl.sampler_parameteriv(sampler, pname, slice(params, sampler_param_count(pname)))
    }
    fn glTexImage3D(target: GLenum, level: GLint, internalformat: GLint, width: GLsizei, height: GLsizei,
        depth: GLsizei, border: GLint, format: GLenum, ty: GLenum, pixels: *const c_void) |s| {
        s.gl.tex_image_3d(target, level, internalformat, width, height, depth, border, format, ty, pixels as usize)
    }
    fn glTexStorage2D(target: GLenum, levels: GLsizei, internalformat: GLenum, width: GLsizei,
        height: GLsizei) |s| {
        s.gl.tex_storage_2d(target, levels, internalformat, width, height)
    }
    fn glTexStorage3D(target: GLenum, levels: GLsizei, internalformat: GLenum, width: GLsizei,
        height: GLsizei, depth: GLsizei) |s| {
        s.gl.tex_storage_3d(target, levels, internalformat, width, height, depth)
    }
    fn glTexSubImage3D(target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint,
        width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, ty: GLenum, pixels: *const c_void) |s| {
        s.gl.tex_sub_image_3d(target, level, xoffset, yoffset, zoffset, width, height, depth, format, ty,
            pixels as usize)
    }
    fn glTransformFeedbackVaryings(program: GLuint, n: GLsizei, varyings: *const *const GLchar,
        buffer_mode: GLenum) |s| {
        let max_separate = s.gl.get_integerv(GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS).first().copied();
        let rejected = !matches!(buffer_mode, GL_INTERLEAVED_ATTRIBS | GL_SEPARATE_ATTRIBS)
            || (buffer_mode == GL_SEPARATE_ATTRIBS && max_separate.is_some_and(|m| n > m));
        // Core rejects these before reading the names, and the application's
        // array need not hold `n` of them.
        let owned = if rejected { Vec::new() } else { names(n, varyings) };
        let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
        s.gl.transform_feedback_varyings(program, n, &refs, buffer_mode)
    }
    fn glUniform1ui(location: GLint, v0: GLuint) |s| { s.gl.uniform_1ui(location, v0) }
    fn glUniform1uiv(location: GLint, n: GLsizei, value: *const GLuint) |s| {
        s.gl.uniform_1uiv(location, n, slice(value, count(n)))
    }
    fn glUniform2ui(location: GLint, v0: GLuint, v1: GLuint) |s| { s.gl.uniform_2ui(location, v0, v1) }
    fn glUniform2uiv(location: GLint, n: GLsizei, value: *const GLuint) |s| {
        s.gl.uniform_2uiv(location, n, slice(value, 2 * count(n)))
    }
    fn glUniform3ui(location: GLint, v0: GLuint, v1: GLuint, v2: GLuint) |s| {
        s.gl.uniform_3ui(location, v0, v1, v2)
    }
    fn glUniform3uiv(location: GLint, n: GLsizei, value: *const GLuint) |s| {
        s.gl.uniform_3uiv(location, n, slice(value, 3 * count(n)))
    }
    fn glUniform4ui(location: GLint, v0: GLuint, v1: GLuint, v2: GLuint, v3: GLuint) |s| {
        s.gl.uniform_4ui(location, v0, v1, v2, v3)
    }
    fn glUniform4uiv(location: GLint, n: GLsizei, value: *const GLuint) |s| {
        s.gl.uniform_4uiv(location, n, slice(value, 4 * count(n)))
    }
    fn glUniformBlockBinding(program: GLuint, index: GLuint, binding: GLuint) |s| {
        s.gl.uniform_block_binding(program, index, binding)
    }
    fn glUniformMatrix2x3fv(location: GLint, n: GLsizei, transpose: GLboolean, value: *const GLfloat) |s| {
        s.gl.uniform_matrix_2x3fv(location, n, transpose != 0, slice(value, 6 * count(n)))
    }
    fn glUniformMatrix2x4fv(location: GLint, n: GLsizei, transpose: GLboolean, value: *const GLfloat) |s| {
        s.gl.uniform_matrix_2x4fv(location, n, transpose != 0, slice(value, 8 * count(n)))
    }
    fn glUniformMatrix3x2fv(location: GLint, n: GLsizei, transpose: GLboolean, value: *const GLfloat) |s| {
        s.gl.uniform_matrix_3x2fv(location, n, transpose != 0, slice(value, 6 * count(n)))
    }
    fn glUniformMatrix3x4fv(location: GLint, n: GLsizei, transpose: GLboolean, value: *const GLfloat) |s| {
        s.gl.uniform_matrix_3x4fv(location, n, transpose != 0, slice(value, 12 * count(n)))
    }
    fn glUniformMatrix4x2fv(location: GLint, n: GLsizei, transpose: GLboolean, value: *const GLfloat) |s| {
        s.gl.uniform_matrix_4x2fv(location, n, transpose != 0, slice(value, 8 * count(n)))
    }
    fn glUniformMatrix4x3fv(location: GLint, n: GLsizei, transpose: GLboolean, value: *const GLfloat) |s| {
        s.gl.uniform_matrix_4x3fv(location, n, transpose != 0, slice(value, 12 * count(n)))
    }
    fn glUnmapBuffer(target: GLenum) -> GLboolean |s| { s.gl.unmap_buffer(target).into() }
    fn glVertexAttribDivisor(index: GLuint, divisor: GLuint) |s| { s.gl.vertex_attrib_divisor(index, divisor) }
    fn glVertexAttribI4i(index: GLuint, x: GLint, y: GLint, z: GLint, w: GLint) |s| {
        s.gl.vertex_attrib_i4i(index, x, y, z, w)
    }
    fn glVertexAttribI4iv(index: GLuint, v: *const GLint) |s| { s.gl.vertex_attrib_i4iv(index, slice(v, 4)) }
    fn glVertexAttribI4ui(index: GLuint, x: GLuint, y: GLuint, z: GLuint, w: GLuint) |s| {
        s.gl.vertex_attrib_i4ui(index, x, y, z, w)
    }
    fn glVertexAttribI4uiv(index: GLuint, v: *const GLuint) |s| { s.gl.vertex_attrib_i4uiv(index, slice(v, 4)) }
    fn glVertexAttribIPointer(index: GLuint, size: GLint, ty: GLenum, stride: GLsizei, pointer: *const c_void) |s| {
        s.gl.vertex_attrib_i_pointer(index, size, ty, stride, pointer as usize)
    }
    fn glWaitSync(sync_: *mut c_void, flags: GLbitfield, timeout: u64) |s| {
        s.gl.wait_sync(sync(sync_), flags, timeout)
    }
}
