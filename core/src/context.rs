use std::collections::HashMap;
use std::sync::atomic::AtomicBool;

use crate::backend::{self, AdapterOptions, ContextError, Gpu, GpuTexture};
use crate::buffer::Buffer;
use crate::format::{self, StorageFormat};
use crate::framebuffer::{Framebuffer, Renderbuffer};
use crate::hash::FxHashMap;
use crate::program::{Executable, ShaderPrograms};
use crate::state::State;
use crate::store::{Key, Store};
use crate::texture::Texture;
use crate::buffer::IndexedBuffer;
use crate::vertex::{CurrentAttrib, VertexArray, VertexAttrib};
use crate::GlError;

/// Pixel format of the default framebuffer (the EGL surface).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FramebufferConfig {
    pub width: u32,
    pub height: u32,
    pub red_bits: u8,
    pub green_bits: u8,
    pub blue_bits: u8,
    pub alpha_bits: u8,
    pub depth_bits: u8,
    pub stencil_bits: u8,
    /// 0 for single-sampled.
    pub samples: u8,
}

impl FramebufferConfig {
    pub fn rgba8(width: u32, height: u32) -> Self {
        FramebufferConfig {
            width,
            height,
            red_bits: 8,
            green_bits: 8,
            blue_bits: 8,
            alpha_bits: 8,
            depth_bits: 24,
            stencil_bits: 8,
            samples: 0,
        }
    }
}

/// Access to client memory for ES 2.0 client-side vertex arrays and index
/// pointers. Implemented by the C ABI layer, where GL pointers are valid.
pub trait ClientMemory: Send {
    /// The `len` bytes at client address `address`, or `None` if they cannot
    /// be read (for example a null pointer).
    fn read(&self, address: usize, len: usize) -> Option<&[u8]>;

    /// The `len` writable bytes at client address `address` (`glReadPixels`
    /// into client memory through `read_pixels_at`).
    fn read_mut(&self, address: usize, len: usize) -> Option<&mut [u8]> {
        let _ = (address, len);
        None
    }
}

/// The OpenGL ES version a context implements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ApiVersion {
    #[default]
    Es2,
    Es3,
}

/// Result of `glGetActiveAttrib` / `glGetActiveUniform`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveInfo {
    pub name: String,
    pub size: i32,
    pub ty: u32,
}

/// Result of `glGetShaderPrecisionFormat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderPrecisionFormat {
    pub range: [i32; 2],
    pub precision: i32,
}

/// Implementation limits, derived from the wgpu device.
#[derive(Clone, Debug)]
pub(crate) struct Caps {
    pub max_texture_size: u32,
    pub max_cube_map_size: u32,
    pub max_renderbuffer_size: u32,
    pub max_viewport_dim: u32,
    pub max_vertex_attribs: u32,
    pub max_texture_units: u32,
    pub max_vertex_texture_units: u32,
    pub max_combined_texture_units: u32,
    pub max_vertex_uniform_vectors: u32,
    pub max_fragment_uniform_vectors: u32,
    pub max_varying_vectors: u32,
    pub max_3d_texture_size: u32,
    pub max_array_texture_layers: u32,
    pub max_draw_buffers: u32,
    pub max_samples: u32,
    pub max_uniform_blocks_per_stage: u32,
    pub max_uniform_block_size: u32,
    pub uniform_buffer_offset_alignment: u32,
    pub extensions: Vec<&'static str>,
    /// `GL_EXT_blend_func_extended` (wgpu `DUAL_SOURCE_BLENDING`).
    pub dual_source_blending: bool,
    /// `GL_EXT_disjoint_timer_query` (wgpu `TIMESTAMP_QUERY`).
    pub timer_query: bool,
}

impl Caps {
    fn new(limits: &backend::wgpu::Limits) -> Self {
        let tex = limits.max_texture_dimension_2d.min(16384);
        let units = limits
            .max_sampled_textures_per_shader_stage
            .min(limits.max_samplers_per_shader_stage)
            .min(16);
        let uniform_vectors = (limits.max_uniform_buffer_binding_size / 16).min(1024) as u32;
        Caps {
            max_texture_size: tex,
            max_cube_map_size: tex,
            max_renderbuffer_size: tex,
            max_viewport_dim: tex,
            max_vertex_attribs: limits.max_vertex_attributes.min(16),
            max_texture_units: units,
            max_vertex_texture_units: units,
            max_combined_texture_units: units * 2,
            max_vertex_uniform_vectors: uniform_vectors.min(256),
            max_fragment_uniform_vectors: uniform_vectors.min(224),
            max_varying_vectors: limits.max_inter_stage_shader_variables.saturating_sub(1).min(15),
            max_3d_texture_size: limits.max_texture_dimension_3d.min(2048),
            max_array_texture_layers: limits.max_texture_array_layers.min(2048),
            max_draw_buffers: limits.max_color_attachments.min(8),
            max_samples: 4,
            max_uniform_blocks_per_stage: limits.max_uniform_buffers_per_shader_stage.saturating_sub(1).min(12),
            max_uniform_block_size: limits.max_uniform_buffer_binding_size.min(65536) as u32,
            uniform_buffer_offset_alignment: limits.min_uniform_buffer_offset_alignment,
            extensions: vec!["GL_OES_packed_depth_stencil", "GL_OES_rgb8_rgba8", "GL_EXT_texture_format_BGRA8888", "GL_EXT_debug_marker"],
            dual_source_blending: false,
            timer_query: false,
        }
    }
}

pub(crate) struct DefaultFramebuffer {
    pub config: FramebufferConfig,
    pub color: GpuTexture,
    pub depth_stencil: Option<GpuTexture>,
    pub front: Option<GpuTexture>,
}

#[derive(Clone, Debug)]
pub(crate) struct Bindings {
    pub array_buffer: Option<Key>,
    pub copy_read_buffer: Option<Key>,
    pub copy_write_buffer: Option<Key>,
    pub read_framebuffer: Option<Key>,
    pub pixel_pack_buffer: Option<Key>,
    pub pixel_unpack_buffer: Option<Key>,
    pub uniform_buffer: Option<Key>,
    pub transform_feedback_buffer: Option<Key>,
    pub uniform_buffers: Vec<IndexedBuffer>,
    /// Sampler object per texture unit.
    pub samplers: Vec<Option<Key>>,
    pub transform_feedback_buffers: Vec<IndexedBuffer>,
    pub active_texture: u32,
    /// Per unit: `GL_TEXTURE_2D`, `GL_TEXTURE_CUBE_MAP`, `GL_TEXTURE_3D` and
    /// `GL_TEXTURE_2D_ARRAY` bindings.
    pub textures: Vec<[Option<Key>; 4]>,
    pub framebuffer: Option<Key>,
    pub renderbuffer: Option<Key>,
    pub program: u32,
    pub executable: Option<u64>,
}

/// A GL ES context.
pub struct Context {
    pub(crate) error: Option<GlError>,
    pub(crate) gpu: Gpu,
    pub(crate) caps: Caps,
    pub(crate) es3: bool,
    pub(crate) state: State,
    pub(crate) client_memory: Option<Box<dyn ClientMemory>>,
    /// Reused for texel data converted from client data on upload.
    pub(crate) upload_scratch: Vec<u8>,
    pub(crate) buffers: Store<Buffer>,
    pub(crate) textures: Store<Texture>,
    pub(crate) renderbuffers: Store<Renderbuffer>,
    pub(crate) framebuffers: Store<Framebuffer>,
    pub(crate) shader_programs: ShaderPrograms,
    pub(crate) executables: FxHashMap<u64, Executable>,
    /// Per-draw scratch space and caches of the draw path (`draw.rs`).
    pub(crate) draw_scratch: crate::draw::DrawScratch,
    /// The draw framebuffer's completeness, kept between draws.
    pub(crate) draw_status: crate::framebuffer::StatusCache,
    pub(crate) next_executable: u64,
    pub(crate) bindings: Bindings,
    /// The bound vertex array's state.
    pub(crate) vao: VertexArray,
    /// The default vertex array's state while another one is bound.
    pub(crate) default_vao: VertexArray,
    pub(crate) bound_vao: Option<Key>,
    pub(crate) vertex_arrays: Store<VertexArray>,
    pub(crate) samplers: Store<crate::sampler::SamplerParams>,
    pub(crate) transform_feedbacks: Store<crate::transform_feedback::TransformFeedback>,
    pub(crate) bound_tf: Option<Key>,
    /// `glDrawBuffers` / `glReadBuffer` state of framebuffer 0 (`BACK` or `NONE`).
    pub(crate) default_draw_buffer: u32,
    pub(crate) default_read_buffer: u32,
    /// The default transform feedback object while another one is bound.
    pub(crate) default_tf: crate::transform_feedback::TransformFeedback,
    /// The bound transform feedback object's state.
    pub(crate) tf: crate::transform_feedback::TfState,
    pub(crate) queries: Store<crate::query_object::QueryObject>,
    /// Active query per target: any samples, conservative, primitives
    /// written, time elapsed.
    pub(crate) active_queries: [Option<crate::query_object::ActiveQuery>; 4],
    /// Fence sync objects by handle: the submission each one waits for
    /// (`Gpu::fence`).
    pub(crate) syncs: HashMap<u64, u64>,
    pub(crate) next_sync: u64,
    pub(crate) current_attribs: Vec<CurrentAttrib>,
    pub(crate) default_fb: Option<DefaultFramebuffer>,
    /// The default texture objects (name 0) for `GL_TEXTURE_2D` and
    /// `GL_TEXTURE_CUBE_MAP`.
    pub(crate) default_textures: [Key; 4],
    pub(crate) compile_options_hook: Option<fn(&mut gl_wgpu_glsl::CompileOptions)>,
}

static TIMER_ABSENT_LOGGED: AtomicBool = AtomicBool::new(false);
static TIMER_FALLBACK_LOGGED: AtomicBool = AtomicBool::new(false);

fn log_once(flag: &AtomicBool, msg: &str) {
    if !flag.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!("gl-wgpu: {msg}");
    }
}

impl Context {
    /// Creates a context on a new wgpu device. `default_framebuffer` is the
    /// surface bound as framebuffer 0, or `None` for a surfaceless context.
    pub fn new(
        options: &AdapterOptions,
        default_framebuffer: Option<&FramebufferConfig>,
    ) -> Result<Context, ContextError> {
        Self::new_with_version(options, default_framebuffer, ApiVersion::Es2)
    }

    /// `new` for an OpenGL ES 2.0 or 3.0 context.
    pub fn new_with_version(
        options: &AdapterOptions,
        default_framebuffer: Option<&FramebufferConfig>,
        version: ApiVersion,
    ) -> Result<Context, ContextError> {
        let dev = backend::create_device(options)?;
        Self::with_device(dev, default_framebuffer, version)
    }

    /// Creates a context on an existing wgpu device. The device must have
    /// been created from `adapter`. An uncaptured-error handler is installed
    /// on the device.
    pub fn from_wgpu(
        adapter: backend::wgpu::Adapter,
        device: backend::wgpu::Device,
        queue: backend::wgpu::Queue,
        default_framebuffer: Option<&FramebufferConfig>,
    ) -> Result<Context, ContextError> {
        Self::from_wgpu_with_version(adapter, device, queue, default_framebuffer, ApiVersion::Es2)
    }

    /// `from_wgpu` for an OpenGL ES 2.0 or 3.0 context.
    pub fn from_wgpu_with_version(
        adapter: backend::wgpu::Adapter,
        device: backend::wgpu::Device,
        queue: backend::wgpu::Queue,
        default_framebuffer: Option<&FramebufferConfig>,
        version: ApiVersion,
    ) -> Result<Context, ContextError> {
        let uncaptured = backend::install_error_handler(&device);
        Self::with_device(
            backend::DeviceHandles {
                adapter,
                device,
                queue,
                uncaptured,
            },
            default_framebuffer,
            version,
        )
    }

    /// Creates a context whose default framebuffer, of `config`'s format and
    /// size, is shown in a native window by [`Context::present`]. The
    /// adapter is one that can present to the window.
    ///
    /// # Safety
    ///
    /// `window`'s handles must be valid and stay valid until the context is
    /// dropped.
    pub unsafe fn new_with_window(
        options: &AdapterOptions,
        window: backend::WindowHandles,
        config: &FramebufferConfig,
        version: ApiVersion,
    ) -> Result<Context, ContextError> {
        // SAFETY: forwarded to the caller.
        let (dev, presenter) = unsafe { backend::create_device_for_window(options, &window)? };
        let mut ctx = Self::with_device(dev, Some(config), version)?;
        ctx.gpu.set_presenter(presenter);
        ctx.gpu.resize_surface(config.width, config.height, config.alpha_bits == 0);
        Ok(ctx)
    }

    /// Whether the context was created with [`Context::new_with_window`].
    pub fn has_window(&self) -> bool {
        self.gpu.has_presenter()
    }

    /// Resizes the window surface and the default framebuffer, whose
    /// contents are discarded. A zero width or height is allowed: the
    /// default framebuffer keeps its old size and presenting is suspended.
    pub fn resize_window(&mut self, width: u32, height: u32) -> Result<(), ContextError> {
        let Some(fb) = &self.default_fb else {
            return Err(ContextError::UnsupportedConfig("the context has no default framebuffer".into()));
        };
        let mut config = fb.config;
        self.gpu.resize_surface(width, height, config.alpha_bits == 0);
        if width == 0 || height == 0 {
            return Ok(());
        }
        config.width = width;
        config.height = height;
        self.set_default_framebuffer(Some(&config))
    }

    /// `eglSwapInterval` for the window surface: 0 presents without waiting
    /// for the display when the surface supports it, any other value waits.
    /// `GL_WGPU_PRESENT_MODE` overrides it. Without a window this does nothing.
    pub fn set_swap_interval(&mut self, interval: u32) {
        self.gpu.set_swap_interval(interval);
    }

    /// Shows the default framebuffer in the window (`eglSwapBuffers` on a
    /// window surface). All pending work is submitted. The back buffer keeps
    /// its contents.
    pub fn present(&mut self) -> backend::PresentOutcome {
        let Some(fb) = &self.default_fb else {
            return backend::PresentOutcome::NoSurface;
        };
        if !self.gpu.has_presenter() {
            return backend::PresentOutcome::NoSurface;
        }
        if fb.color.samples > 1 {
            let resolved = self.gpu.resolve_texture(&fb.color);
            self.gpu.present(&resolved)
        } else {
            self.gpu.present(&fb.color)
        }
    }

    pub fn api_version(&self) -> ApiVersion {
        if self.es3 {
            ApiVersion::Es3
        } else {
            ApiVersion::Es2
        }
    }

    fn with_device(
        dev: backend::DeviceHandles,
        default_framebuffer: Option<&FramebufferConfig>,
        version: ApiVersion,
    ) -> Result<Context, ContextError> {
        let gpu = Gpu::new(dev);
        let mut caps = Caps::new(&gpu.limits);
        if version == ApiVersion::Es3 {
            caps.extensions.push("GL_OES_depth_texture");
        }
        if version == ApiVersion::Es3 && crate::backend::rg11b10_renderable() {
            caps.extensions.push("GL_EXT_color_buffer_float");
        }
        if gpu.features.contains(backend::wgpu::Features::DUAL_SOURCE_BLENDING) {
            caps.dual_source_blending = true;
            caps.extensions.push("GL_EXT_blend_func_extended");
        }
        match gpu.timestamp_mode() {
            Some(mode) => {
                caps.timer_query = true;
                caps.extensions.push("GL_EXT_disjoint_timer_query");
                if mode != backend::TimestampMode::InsidePasses {
                    log_once(&TIMER_FALLBACK_LOGGED, &format!(
                        "wgpu cannot write timestamps inside render passes ({mode:?}); timer query boundaries end the open render pass"
                    ));
                }
            }
            None => log_once(
                &TIMER_ABSENT_LOGGED,
                "wgpu TIMESTAMP_QUERY is unavailable; GL_EXT_disjoint_timer_query is not advertised",
            ),
        }
        let (w, h) = default_framebuffer.map_or((0, 0), |c| (c.width as i32, c.height as i32));
        let attribs = caps.max_vertex_attribs as usize;
        let uniform_bindings = caps.max_uniform_blocks_per_stage as usize * 2;
        let units = caps.max_combined_texture_units as usize;
        let mut textures = Store::default();
        let default_textures = [
            textures.insert_unnamed(crate::texture::Texture::new(crate::gl::TEXTURE_2D)),
            textures.insert_unnamed(crate::texture::Texture::new(crate::gl::TEXTURE_CUBE_MAP)),
            textures.insert_unnamed(crate::texture::Texture::new(crate::gl::TEXTURE_3D)),
            textures.insert_unnamed(crate::texture::Texture::new(crate::gl::TEXTURE_2D_ARRAY)),
        ];
        let mut ctx = Context {
            error: None,
            gpu,
            caps,
            es3: version == ApiVersion::Es3,
            state: State::new(w, h),
            client_memory: None,
            upload_scratch: Vec::new(),
            buffers: Store::default(),
            textures,
            renderbuffers: Store::default(),
            framebuffers: Store::default(),
            shader_programs: ShaderPrograms::default(),
            executables: Default::default(),
            draw_scratch: Default::default(),
            draw_status: Default::default(),
            next_executable: 1,
            bindings: Bindings {
                array_buffer: None,
                copy_read_buffer: None,
                copy_write_buffer: None,
                read_framebuffer: None,
                pixel_pack_buffer: None,
                pixel_unpack_buffer: None,
                uniform_buffer: None,
                transform_feedback_buffer: None,
                uniform_buffers: vec![IndexedBuffer::default(); uniform_bindings],
                samplers: vec![None; units],
                transform_feedback_buffers: vec![IndexedBuffer::default(); 4],
                active_texture: 0,
                textures: vec![default_textures.map(Some); units],
                framebuffer: None,
                renderbuffer: None,
                program: 0,
                executable: None,
            },
            vao: VertexArray {
                attribs: vec![VertexAttrib::default(); attribs],
                element_buffer: None,
            },
            default_vao: VertexArray::default(),
            bound_vao: None,
            vertex_arrays: Store::default(),
            samplers: Store::default(),
            transform_feedbacks: Store::default(),
            bound_tf: None,
            default_draw_buffer: crate::gl::BACK,
            default_read_buffer: crate::gl::BACK,
            default_tf: Default::default(),
            tf: Default::default(),
            queries: Store::default(),
            active_queries: [None; 4],
            syncs: HashMap::new(),
            next_sync: 1,
            current_attribs: vec![CurrentAttrib::Float([0.0, 0.0, 0.0, 1.0]); attribs],
            default_fb: None,
            default_textures,
            compile_options_hook: None,
        };
        ctx.set_default_framebuffer(default_framebuffer)?;
        Ok(ctx)
    }

    /// Replaces the surface bound as framebuffer 0 (EGL `MakeCurrent` with a
    /// different surface, or a resize). Contents are not preserved, except
    /// that a config equal to the current one is a no-op. The viewport and
    /// scissor are not changed.
    pub fn set_default_framebuffer(
        &mut self,
        config: Option<&FramebufferConfig>,
    ) -> Result<(), ContextError> {
        if self.default_fb.as_ref().map(|d| &d.config) == config {
            return Ok(());
        }
        if let Some(old) = self.default_fb.take() {
            self.gpu.release_texture(old.color.id);
            if let Some(ds) = &old.depth_stencil {
                self.gpu.release_texture(ds.id);
            }
        }
        let Some(c) = config else {
            return Ok(());
        };
        let unsupported = |what: &str| Err(ContextError::UnsupportedConfig(what.to_string()));
        if (c.red_bits, c.green_bits, c.blue_bits) != (8, 8, 8) || !matches!(c.alpha_bits, 0 | 8) {
            return unsupported("colour must be RGB8 or RGBA8");
        }
        if !matches!(c.samples, 0 | 4) {
            return unsupported("samples must be 0 or 4");
        }
        let samples = if c.samples == 4 { 4 } else { 1 };
        let max = self.caps.max_renderbuffer_size;
        if c.width == 0 || c.height == 0 || c.width > max || c.height > max {
            return unsupported("size out of range");
        }
        let ds_format = match (c.depth_bits, c.stencil_bits) {
            (0, 0) => None,
            (16, 0) => Some(StorageFormat::Depth16),
            (24, 0) => Some(StorageFormat::Depth24),
            (0, 8) => Some(StorageFormat::Stencil8),
            (24, 8) => Some(StorageFormat::Depth24Stencil8),
            _ => return unsupported("depth/stencil must be 0/0, 16/0, 24/0, 0/8 or 24/8"),
        };
        if samples > 1 && (!self.gpu.supports_msaa(StorageFormat::Rgba8) || ds_format.is_some_and(|f| !self.gpu.supports_msaa(f))) {
            return unsupported("4x multisampling is not supported for these formats");
        }
        let color = self.gpu.create_texture_ext(StorageFormat::Rgba8, c.width, c.height, 1, 1, false, samples);
        let depth_stencil = ds_format.map(|f| self.gpu.create_texture_ext(f, c.width, c.height, 1, 1, false, samples));
        self.default_fb = Some(DefaultFramebuffer {
            config: *c,
            color,
            depth_stencil,
            front: None,
        });
        if c.alpha_bits == 0 {
            self.clear_default_alpha();
        }
        Ok(())
    }

    fn clear_default_alpha(&mut self) {
        let Some(fb) = &self.default_fb else { return };
        let (w, h) = (fb.config.width, fb.config.height);
        if fb.color.samples > 1 {
            let target = crate::backend::types::Target {
                colors: [Some(crate::backend::types::Attachment {
                    texture: &fb.color,
                    level: 0,
                    layer: 0,
                    alpha_masked: false,
                })]
                .into_iter()
                .collect(),
                depth_stencil: None,
                depth_attached: false,
                stencil_attached: false,
                width: w,
                height: h,
                samples: fb.color.samples,
            };
            let ops = crate::backend::types::ClearOps {
                colors: vec![Some(crate::backend::types::ClearAspect::Full([0.0, 0.0, 0.0, 1.0]))],
                color_mask: [true; 4],
                scissor: [0, 0, w, h],
                ..Default::default()
            };
            self.gpu.clear(&target, &ops);
            return;
        }
        let data = [0u8, 0, 0, 255].repeat((w * h) as usize);
        self.gpu.write_texture(&fb.color, 0, (0, 0, 0), (w, h, 1), &data);
    }

    /// Installs the reader used for client-side vertex arrays and indices.
    /// Without one, draws that need client memory record
    /// `GL_INVALID_OPERATION`.
    pub fn set_client_memory(&mut self, memory: Option<Box<dyn ClientMemory>>) {
        self.client_memory = memory;
    }

    /// Human-readable adapter description.
    pub fn adapter_info(&self) -> String {
        let info = self.gpu.adapter_info();
        format!("{} ({:?}, {})", info.name, info.backend, info.driver)
    }

    /// Number of wgpu errors that escaped validation. Always 0 unless there
    /// is a bug in this crate.
    pub fn uncaptured_wgpu_errors(&self) -> u64 {
        self.gpu
            .dev
            .uncaptured
            .count
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The wgpu device, for embedding and for tests that use error scopes.
    pub fn wgpu_device(&self) -> &backend::wgpu::Device {
        &self.gpu.dev.device
    }

    pub fn last_uncaptured_wgpu_error(&self) -> Option<String> {
        self.gpu.dev.uncaptured.last.lock().unwrap().clone()
    }

    /// Draws or links that were dropped because wgpu rejected what this
    /// crate built (a bug here or in the frontend), with the last message.
    pub fn internal_errors(&self) -> (u64, Option<String>) {
        (self.gpu.internal_errors, self.gpu.last_internal_error.clone())
    }

    /// Counters of buffer uploads, for benchmarks and tests.
    pub fn upload_stats(&self) -> backend::UploadStats {
        self.gpu.stats
    }

    /// Queue submissions and device polls so far, for benchmarks and tests.
    pub fn submit_stats(&self) -> backend::SubmitStats {
        self.gpu.submit_stats
    }

    /// Bind groups created for draws and clears, how many draws reused a
    /// cached one, and how many are cached now. Set
    /// `GL_WGPU_NO_BIND_GROUP_CACHE=1` to create one for every draw.
    pub fn bind_group_stats(&self) -> (u64, u64, usize) {
        self.gpu.bind_group_stats()
    }

    /// Records `error` as if a GL entry point had generated it, for checks a
    /// caller performs before reaching the context (C bindings).
    pub fn record_gl_error(&mut self, error: GlError) {
        self.record_error(error)
    }

    pub(crate) fn record_error(&mut self, error: GlError) {
        self.error.get_or_insert(error);
    }

    /// `glGetError`.
    pub fn get_error(&mut self) -> u32 {
        self.error.take().map_or(crate::gl::NO_ERROR, GlError::gl_enum)
    }

    /// Bytes of client memory that `glTexImage2D`/`glTexSubImage2D` (`pack ==
    /// false`) or `glReadPixels` (`pack == true`) access for these arguments
    /// under the current alignment. 0 for invalid arguments or empty images.
    pub fn client_image_size(&self, width: i32, height: i32, format: u32, ty: u32, pack: bool) -> usize {
        if width <= 0 || height <= 0 {
            return 0;
        }
        let align = if pack {
            self.state.pack_alignment
        } else {
            self.state.unpack_alignment
        };
        format::image_layout(width as usize, height as usize, format, ty, align as usize)
            .map_or(0, |(_, size)| size)
    }

    /// Reads the default framebuffer's colour buffer as tightly packed RGBA8,
    /// in GL row order (row 0 is the bottom row).
    pub fn read_default_framebuffer(&mut self) -> Vec<u8> {
        let Some(fb) = &self.default_fb else {
            return Vec::new();
        };
        let size = (fb.config.width, fb.config.height);
        self.gpu.read_texture(&fb.color, 0, 0, (0, 0), size)
    }

    /// `eglSwapBuffers`: finishes rendering to the default framebuffer and
    /// copies it, flipped to top-down row order, to the front buffer. The
    /// back buffer keeps its contents.
    pub fn swap_buffers(&mut self) {
        let Some(fb) = &mut self.default_fb else {
            return;
        };
        if fb.front.is_none() {
            let (w, h) = (fb.config.width, fb.config.height);
            fb.front = Some(self.gpu.create_texture(StorageFormat::Rgba8, w, h, 1, 1));
        }
        let fb = self.default_fb.as_ref().unwrap();
        if fb.color.samples > 1 {
            let resolved = self.gpu.resolve_texture(&fb.color);
            self.gpu.blit_flipped(&resolved, fb.front.as_ref().unwrap());
        } else {
            self.gpu.blit_flipped(&fb.color, fb.front.as_ref().unwrap());
        }
        self.gpu.submit();
    }

    /// The front buffer as tightly packed top-down RGBA8. Empty before the
    /// first `swap_buffers`.
    pub fn read_front_buffer(&mut self) -> Vec<u8> {
        let Some(fb) = &self.default_fb else {
            return Vec::new();
        };
        let Some(front) = &fb.front else {
            return Vec::new();
        };
        let size = (fb.config.width, fb.config.height);
        self.gpu.read_texture(front, 0, 0, (0, 0), size)
    }
}
