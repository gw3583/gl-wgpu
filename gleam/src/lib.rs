//! `gleam::gl::Gl` over a `gl_wgpu_core::Context` (an OpenGL ES 3.0 context).
//!
//! Pointer-shaped arguments follow `gleam::GlesFns`: slices are passed to core
//! as client addresses, and offsets as offsets into the bound buffer.
//! Extension entry points for extensions core does not advertise panic with
//! `unimplemented!`.

use std::cell::{Cell, RefCell, RefMut};
use std::os::raw::{c_int, c_void};
use std::rc::Rc;

use gl_wgpu_core::raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use gl_wgpu_core::{AdapterOptions, ApiVersion, ClientMemory, Context, ContextError, FramebufferConfig, GlError, PresentOutcome, WindowHandles};
use gleam::gl::*;

pub use gl_wgpu_core as core;

struct RawClientMemory;

impl ClientMemory for RawClientMemory {
    fn read(&self, address: usize, len: usize) -> Option<&[u8]> {
        if address == 0 {
            return None;
        }
        // SAFETY: addresses come from slices or pointers the caller passed to
        // a `Gl` method, which must cover what GL reads.
        Some(unsafe { std::slice::from_raw_parts(address as *const u8, len) })
    }

    fn read_mut(&self, address: usize, len: usize) -> Option<&mut [u8]> {
        if address == 0 {
            return None;
        }
        // SAFETY: as for `read`, for `glReadPixels` destinations.
        Some(unsafe { std::slice::from_raw_parts_mut(address as *mut u8, len) })
    }
}

/// A gl-wgpu ES 3.0 context with an offscreen default framebuffer, usable as
/// `Rc<dyn gleam::gl::Gl>`.
pub struct GlWgpu {
    ctx: RefCell<Context>,
    /// Set by `GL_WGPU_GLEAM_LOG`: every GL error and dropped draw is printed
    /// with the entry point that caused it.
    log: bool,
    pending_error: Cell<u32>,
    /// Whether `GL_EXT_disjoint_timer_query` is advertised. Without it the
    /// EXT-only query entry points do nothing, as `gleam::GlesFns` does
    /// when the driver lacks them.
    timer_query: bool,
    internal_errors: Cell<u64>,
    uncaptured_errors: Cell<u64>,
    /// Lines printed per (kind, entry point); repeats beyond `LOG_REPEATS` are dropped.
    logged: RefCell<std::collections::HashMap<(&'static str, String), u32>>,
}

const LOG_REPEATS: u32 = 10;

fn framebuffer_config(width: i32, height: i32) -> FramebufferConfig {
    FramebufferConfig::rgba8(width.max(1) as u32, height.max(1) as u32)
}

fn copy_into<T: Copy>(src: &[T], dst: &mut [T]) {
    let n = src.len().min(dst.len());
    dst[..n].copy_from_slice(&src[..n]);
}

fn addr<T>(data: &[T]) -> usize {
    if data.is_empty() {
        0
    } else {
        data.as_ptr() as usize
    }
}

impl GlWgpu {
    /// Creates an ES 3.0 context whose default framebuffer is `width` x
    /// `height` RGBA8 with 24-bit depth and 8-bit stencil, on the adapter
    /// chosen by `GL_WGPU_ADAPTER` (`AdapterOptions::from_env`).
    pub fn new(width: i32, height: i32) -> Result<Rc<GlWgpu>, ContextError> {
        let options = AdapterOptions::from_env();
        let ctx = Context::new_with_version(&options, Some(&framebuffer_config(width, height)), ApiVersion::Es3)?;
        Ok(Self::wrap(ctx))
    }

    /// Like `new`, but the default framebuffer is shown in a native window
    /// by [`GlWgpu::present`], on an adapter that can present to it.
    ///
    /// # Safety
    ///
    /// The handles must be valid and stay valid until the returned context
    /// and every clone of it are dropped.
    pub unsafe fn new_with_window(
        display: RawDisplayHandle,
        window: RawWindowHandle,
        width: i32,
        height: i32,
    ) -> Result<Rc<GlWgpu>, ContextError> {
        let options = AdapterOptions::from_env();
        let handles = WindowHandles { display, window };
        // SAFETY: forwarded to the caller.
        let mut ctx = unsafe {
            Context::new_with_window(&options, handles, &framebuffer_config(width, height), ApiVersion::Es3)?
        };
        ctx.resize_window(width.max(0) as u32, height.max(0) as u32)?;
        Ok(Self::wrap(ctx))
    }

    fn wrap(mut ctx: Context) -> Rc<GlWgpu> {
        eprintln!("gl-wgpu-gleam: adapter {}", ctx.adapter_info());
        ctx.set_client_memory(Some(Box::new(RawClientMemory)));
        let timer_query = ctx
            .get_string(EXTENSIONS)
            .is_some_and(|e| e.split(' ').any(|e| e == "GL_EXT_disjoint_timer_query"));
        Rc::new(GlWgpu {
            timer_query,
            ctx: RefCell::new(ctx),
            log: std::env::var_os("GL_WGPU_GLEAM_LOG").is_some(),
            pending_error: Cell::new(0),
            internal_errors: Cell::new(0),
            uncaptured_errors: Cell::new(0),
            logged: RefCell::default(),
        })
    }

    /// Replaces the default framebuffer with one of the new size, and
    /// resizes the window surface if there is one. Contents are discarded
    /// unless the size is unchanged. With a window, a zero size suspends
    /// presenting.
    pub fn resize(&self, width: i32, height: i32) -> Result<(), ContextError> {
        let mut ctx = self.ctx.borrow_mut();
        if ctx.has_window() {
            return ctx.resize_window(width.max(0) as u32, height.max(0) as u32);
        }
        ctx.set_default_framebuffer(Some(&framebuffer_config(width, height)))
    }

    /// `eglSwapInterval` for the window: 0 does not wait for the display when
    /// the surface allows it. Without a window this does nothing.
    pub fn set_swap_interval(&self, interval: u32) {
        self.ctx.borrow_mut().set_swap_interval(interval)
    }

    /// Shows the default framebuffer in the window. Without a window this
    /// does nothing and returns `PresentOutcome::NoSurface`.
    pub fn present(&self) -> PresentOutcome {
        self.call("present", |ctx| ctx.present())
    }

    /// The underlying context, for embedders that need more than `Gl`.
    pub fn context(&self) -> RefMut<'_, Context> {
        self.ctx.borrow_mut()
    }

    fn log_line(&self, kind: &'static str, name: &str, message: std::fmt::Arguments) {
        let mut logged = self.logged.borrow_mut();
        let n = logged.entry((kind, name.to_string())).or_insert(0);
        *n += 1;
        if *n <= LOG_REPEATS {
            eprintln!("gl-wgpu-gleam: {kind} in {name}: {message}");
        }
        if *n == LOG_REPEATS {
            eprintln!("gl-wgpu-gleam: further {kind} lines for {name} are suppressed");
        }
    }

    fn call<R>(&self, name: &str, f: impl FnOnce(&mut Context) -> R) -> R {
        let mut ctx = self.ctx.borrow_mut();
        let r = f(&mut ctx);
        if self.log {
            let e = ctx.get_error();
            if e != NO_ERROR {
                self.log_line("GL error", name, format_args!("0x{e:x}"));
                if self.pending_error.get() == NO_ERROR {
                    self.pending_error.set(e);
                }
            }
            let (internal, message) = ctx.internal_errors();
            if internal != self.internal_errors.get() {
                self.internal_errors.set(internal);
                self.log_line("internal error", name, format_args!("{}", message.unwrap_or_default()));
            }
            let uncaptured = ctx.uncaptured_wgpu_errors();
            if uncaptured != self.uncaptured_errors.get() {
                self.uncaptured_errors.set(uncaptured);
                let message = ctx.last_uncaptured_wgpu_error().unwrap_or_default();
                self.log_line("uncaptured wgpu error", name, format_args!("{message}"));
            }
        }
        r
    }
}

macro_rules! forward {
    ($( fn $name:ident(&self $(, $arg:ident: $t:ty)* $(,)?) $(-> $ret:ty)? => |$c:ident| $body:expr; )*) => {
        $(
            fn $name(&self $(, $arg: $t)*) $(-> $ret)? {
                self.call(stringify!($name), |$c: &mut Context| $body)
            }
        )*
    };
}

macro_rules! unsupported {
    ($( fn $name:ident(&self $(, $arg:ident: $t:ty)* $(,)?) $(-> $ret:ty)?; )*) => {
        $(
            #[allow(unused_variables)]
            fn $name(&self $(, $arg: $t)*) $(-> $ret)? {
                unimplemented!(concat!("gl-wgpu-gleam: ", stringify!($name), " (not part of OpenGL ES 3.0 or an advertised extension)"))
            }
        )*
    };
}

macro_rules! unsupported_unsafe {
    ($( fn $name:ident(&self $(, $arg:ident: $t:ty)* $(,)?) $(-> $ret:ty)?; )*) => {
        $(
            #[allow(unused_variables)]
            unsafe fn $name(&self $(, $arg: $t)*) $(-> $ret)? {
                unimplemented!(concat!("gl-wgpu-gleam: ", stringify!($name), " (not part of OpenGL ES 3.0 or an advertised extension)"))
            }
        )*
    };
}

fn gen(n: GLsizei, f: impl FnOnce(&mut [u32])) -> Vec<GLuint> {
    let mut v = vec![0; n.max(0) as usize];
    f(&mut v);
    v
}

impl Gl for GlWgpu {
    fn get_type(&self) -> GlType {
        GlType::Gles
    }

    fn buffer_data_untyped(&self, target: GLenum, size: GLsizeiptr, data: *const GLvoid, usage: GLenum) {
        let data = (!data.is_null() && size > 0)
            .then(|| unsafe { std::slice::from_raw_parts(data as *const u8, size as usize) });
        self.call("buffer_data_untyped", |c| c.buffer_data(target, size, data, usage))
    }

    fn buffer_sub_data_untyped(&self, target: GLenum, offset: isize, size: GLsizeiptr, data: *const GLvoid) {
        let data: &[u8] = if data.is_null() || size <= 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(data as *const u8, size as usize) }
        };
        self.call("buffer_sub_data_untyped", |c| c.buffer_sub_data(target, offset, size, data))
    }

    fn shader_source(&self, shader: GLuint, strings: &[&[u8]]) {
        self.call("shader_source", |c| c.shader_source(shader, strings.len() as i32, strings))
    }

    fn read_pixels_into_buffer(
        &self,
        x: GLint,
        y: GLint,
        width: GLsizei,
        height: GLsizei,
        format: GLenum,
        pixel_type: GLenum,
        dst_buffer: &mut [u8],
    ) {
        let ptr = addr(dst_buffer);
        self.call("read_pixels_into_buffer", |c| {
            c.pixel_storei(PACK_ALIGNMENT, 1);
            c.read_pixels_at(x, y, width, height, format, pixel_type, ptr)
        })
    }

    fn read_pixels(&self, x: GLint, y: GLint, width: GLsizei, height: GLsizei, format: GLenum, pixel_type: GLenum) -> Vec<u8> {
        let bpp = match (format, pixel_type) {
            (_, UNSIGNED_INT_8_8_8_8_REV) => 4,
            (RGBA | BGRA, UNSIGNED_BYTE) => 4,
            (RGB, UNSIGNED_BYTE) => 3,
            (RED | ALPHA | LUMINANCE, UNSIGNED_BYTE) => 1,
            (RGBA, FLOAT) => 16,
            (RED, FLOAT) | (DEPTH_COMPONENT, FLOAT) => 4,
            (RED | R16, UNSIGNED_SHORT) => 2,
            _ => panic!("gl-wgpu-gleam: unsupported read_pixels format 0x{:x}/0x{:x}", format, pixel_type),
        };
        let mut pixels = vec![0u8; (width.max(0) * height.max(0)) as usize * bpp];
        self.read_pixels_into_buffer(x, y, width, height, format, pixel_type, &mut pixels);
        pixels
    }

    unsafe fn read_pixels_into_pbo(&self, x: GLint, y: GLint, width: GLsizei, height: GLsizei, format: GLenum, pixel_type: GLenum) {
        self.call("read_pixels_into_pbo", |c| c.read_pixels_at(x, y, width, height, format, pixel_type, 0))
    }

    fn gen_buffers(&self, n: GLsizei) -> Vec<GLuint> {
        self.call("gen_buffers", |c| gen(n, |v| c.gen_buffers(n, v)))
    }
    fn gen_renderbuffers(&self, n: GLsizei) -> Vec<GLuint> {
        self.call("gen_renderbuffers", |c| gen(n, |v| c.gen_renderbuffers(n, v)))
    }
    fn gen_framebuffers(&self, n: GLsizei) -> Vec<GLuint> {
        self.call("gen_framebuffers", |c| gen(n, |v| c.gen_framebuffers(n, v)))
    }
    fn gen_textures(&self, n: GLsizei) -> Vec<GLuint> {
        self.call("gen_textures", |c| gen(n, |v| c.gen_textures(n, v)))
    }
    fn gen_vertex_arrays(&self, n: GLsizei) -> Vec<GLuint> {
        self.call("gen_vertex_arrays", |c| gen(n, |v| c.gen_vertex_arrays(n, v)))
    }
    fn gen_queries(&self, n: GLsizei) -> Vec<GLuint> {
        self.call("gen_queries", |c| gen(n, |v| c.gen_queries(n, v)))
    }

    forward! {
        fn begin_query(&self, target: GLenum, id: GLuint) => |c| c.begin_query(target, id);
        fn end_query(&self, target: GLenum) => |c| c.end_query(target);
        fn get_query_object_uiv(&self, id: GLuint, pname: GLenum) -> u32 => |c| c.get_query_objectuiv(id, pname).unwrap_or(0);
        fn delete_queries(&self, queries: &[GLuint]) => |c| c.delete_queries(queries.len() as i32, queries);
        fn delete_vertex_arrays(&self, vertex_arrays: &[GLuint]) => |c| c.delete_vertex_arrays(vertex_arrays.len() as i32, vertex_arrays);
        fn delete_buffers(&self, buffers: &[GLuint]) => |c| c.delete_buffers(buffers.len() as i32, buffers);
        fn delete_renderbuffers(&self, renderbuffers: &[GLuint]) => |c| c.delete_renderbuffers(renderbuffers.len() as i32, renderbuffers);
        fn delete_framebuffers(&self, framebuffers: &[GLuint]) => |c| c.delete_framebuffers(framebuffers.len() as i32, framebuffers);
        fn delete_textures(&self, textures: &[GLuint]) => |c| c.delete_textures(textures.len() as i32, textures);
        fn map_buffer_range(&self, target: GLenum, offset: GLintptr, length: GLsizeiptr, access: GLbitfield) -> *mut c_void
            => |c| c.map_buffer_range(target, offset, length, access) as *mut c_void;
        fn unmap_buffer(&self, target: GLenum) -> GLboolean => |c| c.unmap_buffer(target) as GLboolean;
        fn read_buffer(&self, mode: GLenum) => |c| c.read_buffer(mode);
        fn sample_coverage(&self, value: GLclampf, invert: bool) => |c| c.sample_coverage(value, invert);
        fn polygon_offset(&self, factor: GLfloat, units: GLfloat) => |c| c.polygon_offset(factor, units);
        fn pixel_store_i(&self, name: GLenum, param: GLint) => |c| c.pixel_storei(name, param);
        fn framebuffer_renderbuffer(&self, target: GLenum, attachment: GLenum, renderbuffertarget: GLenum, renderbuffer: GLuint)
            => |c| c.framebuffer_renderbuffer(target, attachment, renderbuffertarget, renderbuffer);
        fn renderbuffer_storage(&self, target: GLenum, internalformat: GLenum, width: GLsizei, height: GLsizei)
            => |c| c.renderbuffer_storage(target, internalformat, width, height);
        fn depth_func(&self, func: GLenum) => |c| c.depth_func(func);
        fn active_texture(&self, texture: GLenum) => |c| c.active_texture(texture);
        fn attach_shader(&self, program: GLuint, shader: GLuint) => |c| c.attach_shader(program, shader);
        fn bind_attrib_location(&self, program: GLuint, index: GLuint, name: &str) => |c| c.bind_attrib_location(program, index, name);
        fn get_uniform_block_index(&self, program: GLuint, name: &str) -> GLuint => |c| c.get_uniform_block_index(program, name);
        fn get_uniform_indices(&self, program: GLuint, names: &[&str]) -> Vec<GLuint>
            => |c| c.get_uniform_indices(program, names).unwrap_or_else(|| vec![INVALID_INDEX; names.len()]);
        fn bind_buffer_base(&self, target: GLenum, index: GLuint, buffer: GLuint) => |c| c.bind_buffer_base(target, index, buffer);
        fn bind_buffer_range(&self, target: GLenum, index: GLuint, buffer: GLuint, offset: GLintptr, size: GLsizeiptr)
            => |c| c.bind_buffer_range(target, index, buffer, offset, size);
        fn uniform_block_binding(&self, program: GLuint, uniform_block_index: GLuint, uniform_block_binding: GLuint)
            => |c| c.uniform_block_binding(program, uniform_block_index, uniform_block_binding);
        fn bind_buffer(&self, target: GLenum, buffer: GLuint) => |c| c.bind_buffer(target, buffer);
        fn bind_vertex_array(&self, vao: GLuint) => |c| c.bind_vertex_array(vao);
        fn bind_renderbuffer(&self, target: GLenum, renderbuffer: GLuint) => |c| c.bind_renderbuffer(target, renderbuffer);
        fn bind_framebuffer(&self, target: GLenum, framebuffer: GLuint) => |c| c.bind_framebuffer(target, framebuffer);
        fn bind_texture(&self, target: GLenum, texture: GLuint) => |c| c.bind_texture(target, texture);
        fn draw_buffers(&self, bufs: &[GLenum]) => |c| c.draw_buffers(bufs.len() as i32, bufs);
        fn tex_image_2d(&self, target: GLenum, level: GLint, internal_format: GLint, width: GLsizei, height: GLsizei,
            border: GLint, format: GLenum, ty: GLenum, opt_data: Option<&[u8]>)
            => |c| c.tex_image_2d_at(target, level, internal_format, width, height, border, format, ty, opt_data.map_or(0, addr));
        fn compressed_tex_image_2d(&self, target: GLenum, level: GLint, internal_format: GLenum, width: GLsizei,
            height: GLsizei, border: GLint, data: &[u8])
            => |c| c.compressed_tex_image_2d_at(target, level, internal_format, width, height, border, data.len() as i32, addr(data));
        fn compressed_tex_sub_image_2d(&self, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint,
            width: GLsizei, height: GLsizei, format: GLenum, data: &[u8])
            => |c| c.compressed_tex_sub_image_2d_at(target, level, xoffset, yoffset, width, height, format, data.len() as i32, addr(data));
        fn tex_image_3d(&self, target: GLenum, level: GLint, internal_format: GLint, width: GLsizei, height: GLsizei,
            depth: GLsizei, border: GLint, format: GLenum, ty: GLenum, opt_data: Option<&[u8]>)
            => |c| c.tex_image_3d(target, level, internal_format, width, height, depth, border, format, ty, opt_data.map_or(0, addr));
        fn copy_tex_image_2d(&self, target: GLenum, level: GLint, internal_format: GLenum, x: GLint, y: GLint,
            width: GLsizei, height: GLsizei, border: GLint)
            => |c| c.copy_tex_image_2d(target, level, internal_format, x, y, width, height, border);
        fn copy_tex_sub_image_2d(&self, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, x: GLint, y: GLint,
            width: GLsizei, height: GLsizei)
            => |c| c.copy_tex_sub_image_2d(target, level, xoffset, yoffset, x, y, width, height);
        fn copy_tex_sub_image_3d(&self, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint,
            x: GLint, y: GLint, width: GLsizei, height: GLsizei)
            => |c| c.copy_tex_sub_image_3d(target, level, xoffset, yoffset, zoffset, x, y, width, height);
        fn tex_sub_image_2d(&self, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, width: GLsizei,
            height: GLsizei, format: GLenum, ty: GLenum, data: &[u8])
            => |c| c.tex_sub_image_2d_at(target, level, xoffset, yoffset, width, height, format, ty, addr(data));
        fn tex_sub_image_2d_pbo(&self, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, width: GLsizei,
            height: GLsizei, format: GLenum, ty: GLenum, offset: usize)
            => |c| c.tex_sub_image_2d_at(target, level, xoffset, yoffset, width, height, format, ty, offset);
        fn tex_sub_image_3d(&self, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint,
            width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, ty: GLenum, data: &[u8])
            => |c| c.tex_sub_image_3d(target, level, xoffset, yoffset, zoffset, width, height, depth, format, ty, addr(data));
        fn tex_sub_image_3d_pbo(&self, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint,
            width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, ty: GLenum, offset: usize)
            => |c| c.tex_sub_image_3d(target, level, xoffset, yoffset, zoffset, width, height, depth, format, ty, offset);
        fn tex_storage_2d(&self, target: GLenum, levels: GLint, internal_format: GLenum, width: GLsizei, height: GLsizei)
            => |c| c.tex_storage_2d(target, levels, internal_format, width, height);
        fn tex_storage_3d(&self, target: GLenum, levels: GLint, internal_format: GLenum, width: GLsizei, height: GLsizei,
            depth: GLsizei)
            => |c| c.tex_storage_3d(target, levels, internal_format, width, height, depth);
        fn invalidate_framebuffer(&self, target: GLenum, attachments: &[GLenum])
            => |c| c.invalidate_framebuffer(target, attachments.len() as i32, attachments);
        fn invalidate_sub_framebuffer(&self, target: GLenum, attachments: &[GLenum], xoffset: GLint, yoffset: GLint,
            width: GLsizei, height: GLsizei)
            => |c| c.invalidate_sub_framebuffer(target, attachments.len() as i32, attachments, xoffset, yoffset, width, height);
        fn get_framebuffer_attachment_parameter_iv(&self, target: GLenum, attachment: GLenum, pname: GLenum) -> GLint
            => |c| c.get_framebuffer_attachment_parameteriv(target, attachment, pname).unwrap_or(0);
        fn get_renderbuffer_parameter_iv(&self, target: GLenum, pname: GLenum) -> GLint
            => |c| c.get_renderbuffer_parameteriv(target, pname).unwrap_or(0);
        fn get_tex_parameter_iv(&self, target: GLenum, name: GLenum) -> GLint => |c| c.get_tex_parameteriv(target, name).unwrap_or(0);
        fn get_tex_parameter_fv(&self, target: GLenum, name: GLenum) -> GLfloat => |c| c.get_tex_parameterfv(target, name).unwrap_or(0.0);
        fn tex_parameter_i(&self, target: GLenum, pname: GLenum, param: GLint) => |c| c.tex_parameteri(target, pname, param);
        fn tex_parameter_f(&self, target: GLenum, pname: GLenum, param: GLfloat) => |c| c.tex_parameterf(target, pname, param);
        fn framebuffer_texture_2d(&self, target: GLenum, attachment: GLenum, textarget: GLenum, texture: GLuint, level: GLint)
            => |c| c.framebuffer_texture_2d(target, attachment, textarget, texture, level);
        fn framebuffer_texture_layer(&self, target: GLenum, attachment: GLenum, texture: GLuint, level: GLint, layer: GLint)
            => |c| c.framebuffer_texture_layer(target, attachment, texture, level, layer);
        fn blit_framebuffer(&self, src_x0: GLint, src_y0: GLint, src_x1: GLint, src_y1: GLint, dst_x0: GLint, dst_y0: GLint,
            dst_x1: GLint, dst_y1: GLint, mask: GLbitfield, filter: GLenum)
            => |c| c.blit_framebuffer(src_x0, src_y0, src_x1, src_y1, dst_x0, dst_y0, dst_x1, dst_y1, mask, filter);
        fn vertex_attrib_4f(&self, index: GLuint, x: GLfloat, y: GLfloat, z: GLfloat, w: GLfloat) => |c| c.vertex_attrib_4f(index, x, y, z, w);
        fn vertex_attrib_pointer_f32(&self, index: GLuint, size: GLint, normalized: bool, stride: GLsizei, offset: GLuint)
            => |c| c.vertex_attrib_pointer(index, size, FLOAT, normalized, stride, offset as usize);
        fn vertex_attrib_pointer(&self, index: GLuint, size: GLint, type_: GLenum, normalized: bool, stride: GLsizei, offset: GLuint)
            => |c| c.vertex_attrib_pointer(index, size, type_, normalized, stride, offset as usize);
        fn vertex_attrib_i_pointer(&self, index: GLuint, size: GLint, type_: GLenum, stride: GLsizei, offset: GLuint)
            => |c| c.vertex_attrib_i_pointer(index, size, type_, stride, offset as usize);
        fn vertex_attrib_divisor(&self, index: GLuint, divisor: GLuint) => |c| c.vertex_attrib_divisor(index, divisor);
        fn viewport(&self, x: GLint, y: GLint, width: GLsizei, height: GLsizei) => |c| c.viewport(x, y, width, height);
        fn scissor(&self, x: GLint, y: GLint, width: GLsizei, height: GLsizei) => |c| c.scissor(x, y, width, height);
        fn line_width(&self, width: GLfloat) => |c| c.line_width(width);
        fn use_program(&self, program: GLuint) => |c| c.use_program(program);
        fn validate_program(&self, program: GLuint) => |c| c.validate_program(program);
        fn draw_arrays(&self, mode: GLenum, first: GLint, count: GLsizei) => |c| c.draw_arrays(mode, first, count);
        fn draw_arrays_instanced(&self, mode: GLenum, first: GLint, count: GLsizei, primcount: GLsizei)
            => |c| c.draw_arrays_instanced(mode, first, count, primcount);
        fn draw_elements(&self, mode: GLenum, count: GLsizei, element_type: GLenum, indices_offset: GLuint)
            => |c| c.draw_elements(mode, count, element_type, indices_offset as usize);
        fn draw_elements_instanced(&self, mode: GLenum, count: GLsizei, element_type: GLenum, indices_offset: GLuint, primcount: GLsizei)
            => |c| c.draw_elements_instanced(mode, count, element_type, indices_offset as usize, primcount);
        fn blend_color(&self, r: f32, g: f32, b: f32, a: f32) => |c| c.blend_color(r, g, b, a);
        fn blend_func(&self, sfactor: GLenum, dfactor: GLenum) => |c| c.blend_func(sfactor, dfactor);
        fn blend_func_separate(&self, src_rgb: GLenum, dest_rgb: GLenum, src_alpha: GLenum, dest_alpha: GLenum)
            => |c| c.blend_func_separate(src_rgb, dest_rgb, src_alpha, dest_alpha);
        fn blend_equation(&self, mode: GLenum) => |c| c.blend_equation(mode);
        fn blend_equation_separate(&self, mode_rgb: GLenum, mode_alpha: GLenum) => |c| c.blend_equation_separate(mode_rgb, mode_alpha);
        fn color_mask(&self, r: bool, g: bool, b: bool, a: bool) => |c| c.color_mask(r, g, b, a);
        fn cull_face(&self, mode: GLenum) => |c| c.cull_face(mode);
        fn front_face(&self, mode: GLenum) => |c| c.front_face(mode);
        fn enable(&self, cap: GLenum) => |c| c.enable(cap);
        fn disable(&self, cap: GLenum) => |c| c.disable(cap);
        fn hint(&self, param_name: GLenum, param_val: GLenum) => |c| c.hint(param_name, param_val);
        fn is_enabled(&self, cap: GLenum) -> GLboolean => |c| c.is_enabled(cap) as GLboolean;
        fn is_shader(&self, shader: GLuint) -> GLboolean => |c| c.is_shader(shader) as GLboolean;
        fn is_texture(&self, texture: GLenum) -> GLboolean => |c| c.is_texture(texture) as GLboolean;
        fn is_framebuffer(&self, framebuffer: GLenum) -> GLboolean => |c| c.is_framebuffer(framebuffer) as GLboolean;
        fn is_renderbuffer(&self, renderbuffer: GLenum) -> GLboolean => |c| c.is_renderbuffer(renderbuffer) as GLboolean;
        fn check_frame_buffer_status(&self, target: GLenum) -> GLenum => |c| c.check_framebuffer_status(target);
        fn enable_vertex_attrib_array(&self, index: GLuint) => |c| c.enable_vertex_attrib_array(index);
        fn disable_vertex_attrib_array(&self, index: GLuint) => |c| c.disable_vertex_attrib_array(index);
        fn uniform_1f(&self, location: GLint, v0: GLfloat) => |c| c.uniform_1f(location, v0);
        fn uniform_1fv(&self, location: GLint, values: &[f32]) => |c| c.uniform_1fv(location, values.len() as i32, values);
        fn uniform_1i(&self, location: GLint, v0: GLint) => |c| c.uniform_1i(location, v0);
        fn uniform_1iv(&self, location: GLint, values: &[i32]) => |c| c.uniform_1iv(location, values.len() as i32, values);
        fn uniform_1ui(&self, location: GLint, v0: GLuint) => |c| c.uniform_1ui(location, v0);
        fn uniform_2f(&self, location: GLint, v0: GLfloat, v1: GLfloat) => |c| c.uniform_2f(location, v0, v1);
        fn uniform_2fv(&self, location: GLint, values: &[f32]) => |c| c.uniform_2fv(location, (values.len() / 2) as i32, values);
        fn uniform_2i(&self, location: GLint, v0: GLint, v1: GLint) => |c| c.uniform_2i(location, v0, v1);
        fn uniform_2iv(&self, location: GLint, values: &[i32]) => |c| c.uniform_2iv(location, (values.len() / 2) as i32, values);
        fn uniform_2ui(&self, location: GLint, v0: GLuint, v1: GLuint) => |c| c.uniform_2ui(location, v0, v1);
        fn uniform_3f(&self, location: GLint, v0: GLfloat, v1: GLfloat, v2: GLfloat) => |c| c.uniform_3f(location, v0, v1, v2);
        fn uniform_3fv(&self, location: GLint, values: &[f32]) => |c| c.uniform_3fv(location, (values.len() / 3) as i32, values);
        fn uniform_3i(&self, location: GLint, v0: GLint, v1: GLint, v2: GLint) => |c| c.uniform_3i(location, v0, v1, v2);
        fn uniform_3iv(&self, location: GLint, values: &[i32]) => |c| c.uniform_3iv(location, (values.len() / 3) as i32, values);
        fn uniform_3ui(&self, location: GLint, v0: GLuint, v1: GLuint, v2: GLuint) => |c| c.uniform_3ui(location, v0, v1, v2);
        fn uniform_4f(&self, location: GLint, x: GLfloat, y: GLfloat, z: GLfloat, w: GLfloat) => |c| c.uniform_4f(location, x, y, z, w);
        fn uniform_4i(&self, location: GLint, x: GLint, y: GLint, z: GLint, w: GLint) => |c| c.uniform_4i(location, x, y, z, w);
        fn uniform_4iv(&self, location: GLint, values: &[i32]) => |c| c.uniform_4iv(location, (values.len() / 4) as i32, values);
        fn uniform_4ui(&self, location: GLint, x: GLuint, y: GLuint, z: GLuint, w: GLuint) => |c| c.uniform_4ui(location, x, y, z, w);
        fn uniform_4fv(&self, location: GLint, values: &[f32]) => |c| c.uniform_4fv(location, (values.len() / 4) as i32, values);
        fn uniform_matrix_2fv(&self, location: GLint, transpose: bool, value: &[f32])
            => |c| c.uniform_matrix_2fv(location, (value.len() / 4) as i32, transpose, value);
        fn uniform_matrix_3fv(&self, location: GLint, transpose: bool, value: &[f32])
            => |c| c.uniform_matrix_3fv(location, (value.len() / 9) as i32, transpose, value);
        fn uniform_matrix_4fv(&self, location: GLint, transpose: bool, value: &[f32])
            => |c| c.uniform_matrix_4fv(location, (value.len() / 16) as i32, transpose, value);
        fn depth_mask(&self, flag: bool) => |c| c.depth_mask(flag);
        fn depth_range(&self, near: f64, far: f64) => |c| c.depth_rangef(near as f32, far as f32);
        fn get_active_attrib(&self, program: GLuint, index: GLuint) -> (i32, u32, String)
            => |c| c.get_active_attrib(program, index).map_or((0, 0, String::new()), |i| (i.size, i.ty, i.name));
        fn get_active_uniform(&self, program: GLuint, index: GLuint) -> (i32, u32, String)
            => |c| c.get_active_uniform(program, index).map_or((0, 0, String::new()), |i| (i.size, i.ty, i.name));
        fn get_active_uniforms_iv(&self, program: GLuint, indices: Vec<GLuint>, pname: GLenum) -> Vec<GLint>
            => |c| c.get_active_uniformsiv(program, &indices, pname).unwrap_or_else(|| vec![0; indices.len()]);
        fn get_active_uniform_block_i(&self, program: GLuint, index: GLuint, pname: GLenum) -> GLint
            => |c| c.get_active_uniform_blockiv(program, index, pname).and_then(|v| v.first().copied()).unwrap_or(0);
        fn get_active_uniform_block_iv(&self, program: GLuint, index: GLuint, pname: GLenum) -> Vec<GLint>
            => |c| c.get_active_uniform_blockiv(program, index, pname).unwrap_or_default();
        fn get_active_uniform_block_name(&self, program: GLuint, index: GLuint) -> String
            => |c| c.get_active_uniform_block_name(program, index).unwrap_or_default();
        fn get_attrib_location(&self, program: GLuint, name: &str) -> c_int => |c| c.get_attrib_location(program, name);
        fn get_frag_data_location(&self, program: GLuint, name: &str) -> c_int => |c| c.get_frag_data_location(program, name);
        fn bind_frag_data_location_indexed(&self, program: GLuint, color_number: GLuint, index: GLuint, name: &str)
            => |c| c.bind_frag_data_location_indexed_ext(program, color_number, index, name);
        fn get_frag_data_index(&self, program: GLuint, name: &str) -> GLint => |c| c.get_frag_data_index_ext(program, name);
        fn get_uniform_location(&self, program: GLuint, name: &str) -> c_int => |c| c.get_uniform_location(program, name);
        fn get_program_info_log(&self, program: GLuint) -> String => |c| c.get_program_info_log(program).unwrap_or_default();
        fn get_program_binary(&self, program: GLuint) -> (Vec<u8>, GLenum)
            => |c| c.get_program_binary(program).map_or((Vec::new(), NONE), |(format, data)| (data, format));
        fn program_binary(&self, program: GLuint, format: GLenum, binary: &[u8]) => |c| c.program_binary(program, format, binary);
        fn program_parameter_i(&self, program: GLuint, pname: GLenum, value: GLint) => |c| c.program_parameteri(program, pname, value);
        fn get_vertex_attrib_pointer_v(&self, index: GLuint, pname: GLenum) -> GLsizeiptr
            => |c| c.get_vertex_attrib_pointerv(index, pname).unwrap_or(0) as GLsizeiptr;
        fn get_buffer_parameter_iv(&self, target: GLuint, pname: GLenum) -> GLint => |c| c.get_buffer_parameteriv(target, pname).unwrap_or(0);
        fn get_shader_info_log(&self, shader: GLuint) -> String => |c| c.get_shader_info_log(shader).unwrap_or_default();
        fn get_string(&self, which: GLenum) -> String => |c| c.get_string(which).unwrap_or_default();
        fn get_string_i(&self, which: GLenum, index: GLuint) -> String => |c| c.get_stringi(which, index).unwrap_or_default();
        fn compile_shader(&self, shader: GLuint) => |c| c.compile_shader(shader);
        fn create_program(&self) -> GLuint => |c| c.create_program();
        fn delete_program(&self, program: GLuint) => |c| c.delete_program(program);
        fn create_shader(&self, shader_type: GLenum) -> GLuint => |c| c.create_shader(shader_type);
        fn delete_shader(&self, shader: GLuint) => |c| c.delete_shader(shader);
        fn detach_shader(&self, program: GLuint, shader: GLuint) => |c| c.detach_shader(program, shader);
        fn link_program(&self, program: GLuint) => |c| c.link_program(program);
        fn clear_color(&self, r: f32, g: f32, b: f32, a: f32) => |c| c.clear_color(r, g, b, a);
        fn clear(&self, buffer_mask: GLbitfield) => |c| c.clear(buffer_mask);
        fn clear_depth(&self, depth: f64) => |c| c.clear_depthf(depth as f32);
        fn clear_stencil(&self, s: GLint) => |c| c.clear_stencil(s);
        fn flush(&self) => |c| c.flush();
        fn finish(&self) => |c| c.finish();
        fn stencil_mask(&self, mask: GLuint) => |c| c.stencil_mask(mask);
        fn stencil_mask_separate(&self, face: GLenum, mask: GLuint) => |c| c.stencil_mask_separate(face, mask);
        fn stencil_func(&self, func: GLenum, ref_: GLint, mask: GLuint) => |c| c.stencil_func(func, ref_, mask);
        fn stencil_func_separate(&self, face: GLenum, func: GLenum, ref_: GLint, mask: GLuint) => |c| c.stencil_func_separate(face, func, ref_, mask);
        fn stencil_op(&self, sfail: GLenum, dpfail: GLenum, dppass: GLenum) => |c| c.stencil_op(sfail, dpfail, dppass);
        fn stencil_op_separate(&self, face: GLenum, sfail: GLenum, dpfail: GLenum, dppass: GLenum)
            => |c| c.stencil_op_separate(face, sfail, dpfail, dppass);
        fn generate_mipmap(&self, target: GLenum) => |c| c.generate_mipmap(target);
        fn insert_event_marker_ext(&self, message: &str) => |c| c.insert_event_marker_ext(message);
        fn push_group_marker_ext(&self, message: &str) => |c| c.push_group_marker_ext(message);
        fn pop_group_marker_ext(&self) => |c| c.pop_group_marker_ext();
        fn fence_sync(&self, condition: GLenum, flags: GLbitfield) -> GLsync => |c| c.fence_sync(condition, flags) as usize as GLsync;
        fn client_wait_sync(&self, sync: GLsync, flags: GLbitfield, timeout: GLuint64) -> GLenum
            => |c| c.client_wait_sync(sync as usize as u64, flags, timeout);
        fn wait_sync(&self, sync: GLsync, flags: GLbitfield, timeout: GLuint64) => |c| c.wait_sync(sync as usize as u64, flags, timeout);
        fn delete_sync(&self, sync: GLsync) => |c| c.delete_sync(sync as usize as u64);
        fn flush_mapped_buffer_range(&self, target: GLenum, offset: GLintptr, length: GLsizeiptr)
            => |c| c.flush_mapped_buffer_range(target, offset, length);
    }

    unsafe fn get_uniform_iv(&self, program: GLuint, location: GLint, result: &mut [GLint]) {
        self.call("get_uniform_iv", |c| copy_into(&c.get_uniformiv(program, location), result))
    }

    unsafe fn get_uniform_fv(&self, program: GLuint, location: GLint, result: &mut [GLfloat]) {
        self.call("get_uniform_fv", |c| copy_into(&c.get_uniformfv(program, location), result))
    }

    unsafe fn get_integer_v(&self, name: GLenum, result: &mut [GLint]) {
        self.call("get_integer_v", |c| copy_into(&c.get_integerv(name), result))
    }

    unsafe fn get_integer_64v(&self, name: GLenum, result: &mut [GLint64]) {
        self.call("get_integer_64v", |c| copy_into(&c.get_integer64v(name), result))
    }

    unsafe fn get_integer_iv(&self, name: GLenum, index: GLuint, result: &mut [GLint]) {
        self.call("get_integer_iv", |c| copy_into(&c.get_integeri_v(name, index), result))
    }

    unsafe fn get_integer_64iv(&self, name: GLenum, index: GLuint, result: &mut [GLint64]) {
        self.call("get_integer_64iv", |c| copy_into(&c.get_integer64i_v(name, index), result))
    }

    unsafe fn get_boolean_v(&self, name: GLenum, result: &mut [GLboolean]) {
        self.call("get_boolean_v", |c| {
            let v: Vec<GLboolean> = c.get_booleanv(name).into_iter().map(GLboolean::from).collect();
            copy_into(&v, result)
        })
    }

    unsafe fn get_float_v(&self, name: GLenum, result: &mut [GLfloat]) {
        self.call("get_float_v", |c| copy_into(&c.get_floatv(name), result))
    }

    unsafe fn get_program_iv(&self, program: GLuint, pname: GLenum, result: &mut [GLint]) {
        self.call("get_program_iv", |c| {
            if let Some(v) = c.get_programiv(program, pname) {
                copy_into(&[v], result)
            }
        })
    }

    unsafe fn get_shader_iv(&self, shader: GLuint, pname: GLenum, result: &mut [GLint]) {
        self.call("get_shader_iv", |c| {
            if let Some(v) = c.get_shaderiv(shader, pname) {
                copy_into(&[v], result)
            }
        })
    }

    unsafe fn get_vertex_attrib_iv(&self, index: GLuint, pname: GLenum, result: &mut [GLint]) {
        self.call("get_vertex_attrib_iv", |c| copy_into(&c.get_vertex_attribiv(index, pname), result))
    }

    unsafe fn get_vertex_attrib_fv(&self, index: GLuint, pname: GLenum, result: &mut [GLfloat]) {
        self.call("get_vertex_attrib_fv", |c| copy_into(&c.get_vertex_attribfv(index, pname), result))
    }

    fn get_shader_precision_format(&self, shader_type: GLuint, precision_type: GLuint) -> (GLint, GLint, GLint) {
        let mut ctx = self.ctx.borrow_mut();
        match ctx.get_shader_precision_format(shader_type, precision_type) {
            Some(f) => (f.range[0], f.range[1], f.precision),
            None => {
                ctx.get_error();
                match precision_type {
                    LOW_INT | MEDIUM_INT | HIGH_INT => (31, 30, 0),
                    _ => (127, 127, 23),
                }
            }
        }
    }

    fn get_query_object_iv(&self, id: GLuint, pname: GLenum) -> i32 {
        if !self.timer_query {
            return self.call("get_query_object_iv", |c| c.get_query_objectuiv(id, pname).unwrap_or(0).min(i32::MAX as u32) as i32);
        }
        self.call("get_query_object_iv", |c| c.get_query_objectiv_ext(id, pname).unwrap_or(0))
    }

    fn get_query_object_i64v(&self, id: GLuint, pname: GLenum) -> i64 {
        if !self.timer_query {
            return 0;
        }
        self.call("get_query_object_i64v", |c| c.get_query_objecti64v_ext(id, pname).unwrap_or(0))
    }

    fn get_query_object_ui64v(&self, id: GLuint, pname: GLenum) -> u64 {
        if !self.timer_query {
            return 0;
        }
        self.call("get_query_object_ui64v", |c| c.get_query_objectui64v_ext(id, pname).unwrap_or(0))
    }

    fn query_counter(&self, id: GLuint, target: GLenum) {
        if self.timer_query {
            self.call("query_counter", |c| c.query_counter_ext(id, target))
        }
    }

    fn get_error(&self) -> GLenum {
        let pending = self.pending_error.replace(NO_ERROR);
        let e = self.ctx.borrow_mut().get_error();
        if pending != NO_ERROR {
            if let Some(err) = GlError::from_gl_enum(e) {
                self.ctx.borrow_mut().record_gl_error(err);
            }
            return pending;
        }
        e
    }

    fn get_debug_messages(&self) -> Vec<DebugMessage> {
        Vec::new()
    }

    fn debug_message_insert_khr(&self, _source: GLenum, _type_: GLenum, _id: GLuint, _severity: GLenum, _message: &str) {}

    fn push_debug_group_khr(&self, _source: GLenum, _id: GLuint, _message: &str) {}

    fn pop_debug_group_khr(&self) {}

    unsupported! {
        fn map_buffer(&self, target: GLenum, access: GLbitfield) -> *mut c_void;
        fn tex_buffer(&self, target: GLenum, internal_format: GLenum, buffer: GLuint);
        fn gen_vertex_arrays_apple(&self, n: GLsizei) -> Vec<GLuint>;
        fn delete_vertex_arrays_apple(&self, vertex_arrays: &[GLuint]);
        fn bind_vertex_array_apple(&self, vao: GLuint);
        fn bind_vertex_buffer(&self, binding_index: GLuint, buffer: GLuint, offset: GLintptr, stride: GLint);
        fn get_tex_image_into_buffer(&self, target: GLenum, level: GLint, format: GLenum, ty: GLenum, output: &mut [u8]);
        fn vertex_attrib_binding(&self, attrib_index: GLuint, binding_index: GLuint);
        fn vertex_attrib_format(&self, attrib_index: GLuint, size: GLint, type_: GLenum, normalized: bool, relative_offset: GLuint);
        fn vertex_attrib_i_format(&self, attrib_index: GLuint, size: GLint, type_: GLenum, relative_offset: GLuint);
        fn vertex_binding_divisor(&self, binding_index: GLuint, divisor: GLuint);
        fn egl_image_target_texture2d_oes(&self, target: GLenum, image: GLeglImageOES);
        fn egl_image_target_renderbuffer_storage_oes(&self, target: GLenum, image: GLeglImageOES);
        fn texture_range_apple(&self, target: GLenum, data: &[u8]);
        fn gen_fences_apple(&self, n: GLsizei) -> Vec<GLuint>;
        fn delete_fences_apple(&self, fences: &[GLuint]);
        fn set_fence_apple(&self, fence: GLuint);
        fn finish_fence_apple(&self, fence: GLuint);
        fn test_fence_apple(&self, fence: GLuint);
        fn test_object_apple(&self, object: GLenum, name: GLuint) -> GLboolean;
        fn finish_object_apple(&self, object: GLenum, name: GLuint);
        fn blend_barrier_khr(&self);
        fn provoking_vertex_angle(&self, mode: GLenum);
        fn copy_texture_chromium(&self, source_id: GLuint, source_level: GLint, dest_target: GLenum, dest_id: GLuint,
            dest_level: GLint, internal_format: GLint, dest_type: GLenum, unpack_flip_y: GLboolean,
            unpack_premultiply_alpha: GLboolean, unpack_unmultiply_alpha: GLboolean);
        fn copy_sub_texture_chromium(&self, source_id: GLuint, source_level: GLint, dest_target: GLenum, dest_id: GLuint,
            dest_level: GLint, x_offset: GLint, y_offset: GLint, x: GLint, y: GLint, width: GLsizei, height: GLsizei,
            unpack_flip_y: GLboolean, unpack_premultiply_alpha: GLboolean, unpack_unmultiply_alpha: GLboolean);
        fn copy_texture_3d_angle(&self, source_id: GLuint, source_level: GLint, dest_target: GLenum, dest_id: GLuint,
            dest_level: GLint, internal_format: GLint, dest_type: GLenum, unpack_flip_y: GLboolean,
            unpack_premultiply_alpha: GLboolean, unpack_unmultiply_alpha: GLboolean);
        fn copy_sub_texture_3d_angle(&self, source_id: GLuint, source_level: GLint, dest_target: GLenum, dest_id: GLuint,
            dest_level: GLint, x_offset: GLint, y_offset: GLint, z_offset: GLint, x: GLint, y: GLint, z: GLint,
            width: GLsizei, height: GLsizei, depth: GLsizei, unpack_flip_y: GLboolean,
            unpack_premultiply_alpha: GLboolean, unpack_unmultiply_alpha: GLboolean);
        fn buffer_storage(&self, target: GLenum, size: GLsizeiptr, data: *const GLvoid, flags: GLbitfield);
        fn start_tiling_qcom(&self, x: GLuint, y: GLuint, width: GLuint, height: GLuint, preserve_mask: GLbitfield);
        fn end_tiling_qcom(&self, preserve_mask: GLbitfield);
        fn draw_arrays_instanced_base_instance(&self, mode: GLenum, first: GLint, count: GLsizei, instance_count: GLsizei,
            base_instance: GLuint);
        fn draw_elements_instanced_base_instance(&self, mode: GLenum, count: GLsizei, element_type: GLenum,
            indices_offset: GLuint, instance_count: GLsizei, base_instance: GLuint);
        fn draw_elements_instanced_base_vertex_base_instance(&self, mode: GLenum, count: GLsizei, element_type: GLenum,
            indices_offset: GLuint, instance_count: GLsizei, base_vertex: GLint, base_instance: GLuint);
    }

    unsupported_unsafe! {
        fn copy_image_sub_data(&self, src_name: GLuint, src_target: GLenum, src_level: GLint, src_x: GLint, src_y: GLint,
            src_z: GLint, dst_name: GLuint, dst_target: GLenum, dst_level: GLint, dst_x: GLint, dst_y: GLint, dst_z: GLint,
            src_width: GLsizei, src_height: GLsizei, src_depth: GLsizei);
    }
}
