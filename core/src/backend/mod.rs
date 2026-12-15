//! The only module tree that touches wgpu, so that a later port to `wgpu-core`
//! is mechanical.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::hash::FxHashMap;

pub use wgpu;

mod arena;
mod bind_cache;
mod device;
mod draw;
mod ds_blit;
mod occlusion;
mod present;
mod program;
mod timer;
pub(crate) mod types;

pub use arena::UploadStats;
pub use device::{block_on, AdapterOptions, ContextError};
pub(crate) use device::{create_device, create_device_for_window, install_error_handler, DeviceHandles};
pub use present::{PresentOutcome, WindowHandles};
pub(crate) use present::Presenter;
pub(crate) use program::GpuProgram;
pub use ds_blit::DsBlit;
pub use occlusion::Occlusion;
pub use timer::{Stamp, TimestampMode};

use crate::format::StorageFormat;
use types::{Channel, ClearAspect, ClearOps, IncompleteKind, TexDim, Target, IDENTITY_SWIZZLE};

/// Wraps a frontend module for `wgpu::Device::create_shader_module`.
pub fn shader_source(module: wgpu::naga::Module) -> wgpu::ShaderSource<'static> {
    wgpu::ShaderSource::Naga(Cow::Owned(module))
}

/// Whether devices have `DEPTH32FLOAT_STENCIL8`; without it
/// `GL_DEPTH32F_STENCIL8` is stored as `Depth24PlusStencil8`.
static DEPTH32_STENCIL8: AtomicBool = AtomicBool::new(false);

/// Whether devices have `RG11B10UFLOAT_RENDERABLE`; without it
/// `GL_R11F_G11F_B10F` is not colour-renderable.
static RG11B10_RENDERABLE: AtomicBool = AtomicBool::new(false);

fn note_device_features(features: wgpu::Features) {
    DEPTH32_STENCIL8.store(features.contains(wgpu::Features::DEPTH32FLOAT_STENCIL8), Ordering::Relaxed);
    RG11B10_RENDERABLE.store(features.contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE), Ordering::Relaxed);
}

/// The device's `max_color_attachment_bytes_per_sample`.
static COLOR_BYTES_PER_SAMPLE: AtomicU32 = AtomicU32::new(32);

fn note_device_limits(limits: &wgpu::Limits) {
    COLOR_BYTES_PER_SAMPLE.store(limits.max_color_attachment_bytes_per_sample, Ordering::Relaxed);
}

/// Whether colour attachments of these formats fit wgpu's per-sample byte
/// budget for one render pass.
pub(crate) fn color_attachments_fit(formats: impl Iterator<Item = StorageFormat>) -> bool {
    let mut total = 0u32;
    for f in formats {
        let f = wgpu_format(f);
        let align = f.target_component_alignment().unwrap_or(1);
        total = total.next_multiple_of(align) + f.target_pixel_byte_cost().unwrap_or(0);
    }
    total <= COLOR_BYTES_PER_SAMPLE.load(Ordering::Relaxed)
}

pub(crate) fn rg11b10_renderable() -> bool {
    RG11B10_RENDERABLE.load(Ordering::Relaxed)
}

pub(crate) fn wgpu_format(format: StorageFormat) -> wgpu::TextureFormat {
    use wgpu::TextureFormat as T;
    use StorageFormat as S;
    match format {
        S::R8Unorm => T::R8Unorm,
        S::R8Snorm => T::R8Snorm,
        S::R8Uint => T::R8Uint,
        S::R8Sint => T::R8Sint,
        S::R16Uint => T::R16Uint,
        S::R16Sint => T::R16Sint,
        S::R16Float => T::R16Float,
        S::R32Uint => T::R32Uint,
        S::R32Sint => T::R32Sint,
        S::R32Float => T::R32Float,
        S::Rg8Unorm => T::Rg8Unorm,
        S::Rg8Snorm => T::Rg8Snorm,
        S::Rg8Uint => T::Rg8Uint,
        S::Rg8Sint => T::Rg8Sint,
        S::Rg16Uint => T::Rg16Uint,
        S::Rg16Sint => T::Rg16Sint,
        S::Rg16Float => T::Rg16Float,
        S::Rg32Uint => T::Rg32Uint,
        S::Rg32Sint => T::Rg32Sint,
        S::Rg32Float => T::Rg32Float,
        S::Rgba8 => T::Rgba8Unorm,
        S::Rgba8Srgb => T::Rgba8UnormSrgb,
        S::Rgba8Snorm => T::Rgba8Snorm,
        S::Rgba8Uint => T::Rgba8Uint,
        S::Rgba8Sint => T::Rgba8Sint,
        S::Rgb10a2Unorm => T::Rgb10a2Unorm,
        S::Rgb10a2Uint => T::Rgb10a2Uint,
        S::Rg11b10Float => T::Rg11b10Ufloat,
        S::Rgb9e5Float => T::Rgb9e5Ufloat,
        S::Rgba16Uint => T::Rgba16Uint,
        S::Rgba16Sint => T::Rgba16Sint,
        S::Rgba16Float => T::Rgba16Float,
        S::Rgba32Uint => T::Rgba32Uint,
        S::Rgba32Sint => T::Rgba32Sint,
        S::Rgba32Float => T::Rgba32Float,
        S::Depth16 => T::Depth16Unorm,
        S::Depth24 => T::Depth24Plus,
        S::Depth32Float => T::Depth32Float,
        S::Depth24Stencil8 => T::Depth24PlusStencil8,
        S::Depth32FloatStencil8 if DEPTH32_STENCIL8.load(Ordering::Relaxed) => T::Depth32FloatStencil8,
        S::Depth32FloatStencil8 => T::Depth24PlusStencil8,
        S::Stencil8 => T::Stencil8,
    }
}

/// Depth formats wgpu cannot write with copies: their depth aspect is
/// written by drawing.
fn depth_needs_draw(format: StorageFormat) -> bool {
    matches!(
        format,
        StorageFormat::Depth24 | StorageFormat::Depth32Float | StorageFormat::Depth24Stencil8 | StorageFormat::Depth32FloatStencil8
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ViewKey {
    dim: Option<TexDim>,
    base_level: u32,
    levels: u32,
    base_layer: u32,
    swizzle: [Channel; 4],
}

fn component_swizzle(c: Channel) -> wgpu::ComponentSwizzle {
    match c {
        Channel::R => wgpu::ComponentSwizzle::R,
        Channel::G => wgpu::ComponentSwizzle::G,
        Channel::B => wgpu::ComponentSwizzle::B,
        Channel::A => wgpu::ComponentSwizzle::A,
        Channel::Zero => wgpu::ComponentSwizzle::Zero,
        Channel::One => wgpu::ComponentSwizzle::One,
    }
}

/// A wgpu texture holding GL images.
pub(crate) struct GpuTexture {
    pub id: u64,
    texture: wgpu::Texture,
    pub format: StorageFormat,
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    /// Array layers, or the depth of a 3D texture.
    pub layers: u32,
    pub d3: bool,
    pub samples: u32,
    views: Mutex<FxHashMap<ViewKey, wgpu::TextureView>>,
    _tombstone: bind_cache::Tombstone,
}

impl GpuTexture {
    pub fn level_size(&self, level: u32) -> (u32, u32) {
        ((self.width >> level).max(1), (self.height >> level).max(1))
    }

    /// Width, height and depth (or layer count) of mip `level`.
    pub fn level_extent(&self, level: u32) -> (u32, u32, u32) {
        let (w, h) = self.level_size(level);
        (w, h, if self.d3 { (self.layers >> level).max(1) } else { self.layers })
    }

    fn view(&self, key: ViewKey) -> wgpu::TextureView {
        let mut views = self.views.lock().unwrap();
        views
            .entry(key)
            .or_insert_with(|| {
                let (dimension, layers) = match key.dim {
                    None if self.d3 => (wgpu::TextureViewDimension::D3, None),
                    None | Some(TexDim::D2) => (wgpu::TextureViewDimension::D2, Some(1)),
                    Some(TexDim::Cube) => (wgpu::TextureViewDimension::Cube, Some(6)),
                    Some(TexDim::D2Array) => (wgpu::TextureViewDimension::D2Array, Some(self.layers - key.base_layer)),
                    Some(TexDim::D3) => (wgpu::TextureViewDimension::D3, None),
                };
                let aspect = if key.dim.is_some() && self.format.has_depth() {
                    wgpu::TextureAspect::DepthOnly
                } else {
                    wgpu::TextureAspect::All
                };
                self.texture.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(dimension),
                    aspect,
                    base_mip_level: key.base_level,
                    mip_level_count: Some(key.levels),
                    base_array_layer: if self.d3 { 0 } else { key.base_layer },
                    array_layer_count: layers,
                    swizzle: wgpu::TextureComponentSwizzle {
                        r: component_swizzle(key.swizzle[0]),
                        g: component_swizzle(key.swizzle[1]),
                        b: component_swizzle(key.swizzle[2]),
                        a: component_swizzle(key.swizzle[3]),
                    },
                    ..Default::default()
                })
            })
            .clone()
    }

    /// A view for rendering to `layer` of `level`, with the depth slice for
    /// 3D textures.
    fn attachment_view(&self, level: u32, layer: u32) -> (wgpu::TextureView, Option<u32>) {
        let view = self.view(ViewKey {
            dim: None,
            base_level: level,
            levels: 1,
            base_layer: if self.d3 { 0 } else { layer },
            swizzle: IDENTITY_SWIZZLE,
        });
        (view, self.d3.then_some(layer))
    }

    /// A 2D view of one layer of one level, for sampling.
    fn layer_view(&self, level: u32, layer: u32) -> wgpu::TextureView {
        if self.d3 {
            return self.texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D3),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            });
        }
        self.view(ViewKey {
            dim: Some(TexDim::D2),
            base_level: level,
            levels: 1,
            base_layer: layer,
            swizzle: IDENTITY_SWIZZLE,
        })
    }
}

/// A wgpu buffer holding a GL buffer object's data.
#[derive(Clone)]
pub(crate) struct GpuBuffer {
    pub id: u64,
    buffer: wgpu::Buffer,
    pub size: u64,
    _tombstone: std::sync::Arc<bind_cache::Tombstone>,
}

/// Bytes in the transient arena (`arena.rs`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Transient {
    chunk: usize,
    pub offset: u64,
    pub size: u64,
    generation: u64,
}

struct Chunk {
    id: u64,
    buffer: wgpu::Buffer,
    data: Vec<u8>,
    used: usize,
    /// Bytes already uploaded.
    flushed: usize,
    /// Changes each time the chunk is recycled.
    generation: u64,
    /// The last batch that allocated from or bound the chunk.
    batch: u64,
    /// The last GL draw that allocated from or bound the chunk.
    draw: u64,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct TargetKey {
    colors: crate::small_vec::SmallVec<Option<(u64, u32, u32)>, 8>,
    depth_stencil: Option<(u64, u32, u32)>,
}

struct CurrentTarget {
    key: TargetKey,
    colors: Vec<Option<(wgpu::TextureView, Option<u32>)>>,
    depth_stencil: Option<(wgpu::TextureView, StorageFormat)>,
    ids: Vec<u64>,
}

#[derive(Default)]
struct PendingClear {
    colors: Vec<Option<[f64; 4]>>,
    depth: Option<f32>,
    stencil: Option<u32>,
}

impl PendingClear {
    fn is_empty(&self) -> bool {
        self.colors.iter().all(|c| c.is_none()) && self.depth.is_none() && self.stencil.is_none()
    }
}

/// wgpu device state: the open command encoder and render pass, transient
/// uploads, and caches.
pub(crate) struct Gpu {
    pub dev: DeviceHandles,
    pub limits: wgpu::Limits,
    pub features: wgpu::Features,
    next_id: u64,
    encoder: Option<wgpu::CommandEncoder>,
    /// Draws recorded since the last submission.
    batch_draws: u32,
    pass: Option<wgpu::RenderPass<'static>>,
    target: Option<CurrentTarget>,
    pending: PendingClear,
    used: bind_cache::FxHashSet<u64>,
    chunks: Vec<Chunk>,
    current_chunk: usize,
    /// Submissions so far.
    batch: u64,
    /// Arena bytes allocated since the last submission.
    batch_bytes: usize,
    /// GL draws begun so far; a chunk the current one uses is not recycled.
    arena_draw: u64,
    generation: u64,
    pub stats: UploadStats,
    pipelines: FxHashMap<draw::PipelineKey, wgpu::RenderPipeline>,
    layout_variants: FxHashMap<(u64, Vec<(u32, u32)>), draw::LayoutVariant>,
    draw_cache: draw::DrawCache,
    /// Samplers with the id that stands for them in bind group keys.
    samplers: bind_cache::FxHashMap<types::SamplerKey, (wgpu::Sampler, u64)>,
    bind_groups: bind_cache::BindGroupCache,
    incomplete: FxHashMap<(TexDim, IncompleteKind), GpuTexture>,
    internal: Option<draw::InternalPipelines>,
    occlusion: Option<occlusion::OcclusionRun>,
    timers: Option<timer::Timers>,
    ds_blit: ds_blit::DsBlitPipelines,
    tf_placeholders: Option<(wgpu::Buffer, wgpu::Buffer)>,
    /// Whether the open pass has the occlusion query set attached.
    pass_queries: bool,
    presenter: Option<Presenter>,
    pub internal_errors: u64,
    pub last_internal_error: Option<String>,
    /// Queue submissions so far; the open batch becomes number
    /// `submitted + 1`.
    submitted: u64,
    /// The highest submission number the GPU is known to have finished.
    completed: Arc<AtomicU64>,
    /// Recent submissions not known to be finished, oldest first.
    in_flight: VecDeque<(u64, wgpu::SubmissionIndex)>,
    /// Queue writes made since the last submission.
    pending_writes: bool,
    pub submit_stats: SubmitStats,
}

/// Counters of queue submissions and device polls, for tests and
/// benchmarks.
#[derive(Clone, Copy, Debug, Default)]
pub struct SubmitStats {
    /// `Queue::submit` calls.
    pub submits: u64,
    /// `Device::poll` calls, blocking or not.
    pub polls: u64,
    /// Polls that waited for the GPU.
    pub waits: u64,
}

impl Gpu {
    pub fn new(dev: DeviceHandles) -> Self {
        let limits = dev.device.limits();
        let features = dev.device.features();
        note_device_features(features);
        note_device_limits(&limits);
        Gpu {
            dev,
            limits,
            features,
            next_id: 1,
            encoder: None,
            pass: None,
            target: None,
            pending: PendingClear::default(),
            used: Default::default(),
            batch_draws: 0,
            chunks: Vec::new(),
            current_chunk: 0,
            batch: 0,
            batch_bytes: 0,
            arena_draw: 0,
            generation: 0,
            stats: UploadStats::default(),
            pipelines: Default::default(),
            layout_variants: Default::default(),
            draw_cache: Default::default(),
            samplers: Default::default(),
            bind_groups: bind_cache::BindGroupCache::new(),
            incomplete: Default::default(),
            internal: None,
            occlusion: None,
            timers: None,
            ds_blit: Default::default(),
            tf_placeholders: None,
            pass_queries: false,
            presenter: None,
            internal_errors: 0,
            last_internal_error: None,
            submitted: 0,
            completed: Arc::new(AtomicU64::new(0)),
            in_flight: VecDeque::new(),
            pending_writes: false,
            submit_stats: SubmitStats::default(),
        }
    }

    pub(crate) fn set_presenter(&mut self, presenter: Presenter) {
        self.presenter = Some(presenter);
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub(crate) fn internal_error(&mut self, msg: String) {
        if std::env::var_os("GL_WGPU_LOG_ERRORS").is_some() {
            eprintln!("gl-wgpu: internal error: {msg}");
        }
        self.internal_errors += 1;
        self.last_internal_error = Some(msg);
    }

    pub fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.dev.adapter.get_info()
    }

    fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        let device = &self.dev.device;
        self.encoder
            .get_or_insert_with(|| device.create_command_encoder(&Default::default()))
    }

    /// Whether `format` supports 4x multisampling (and, for colour formats,
    /// resolving).
    pub fn supports_msaa(&self, format: StorageFormat) -> bool {
        let flags = wgpu_format(format).guaranteed_format_features(self.features).flags;
        flags.sample_count_supported(4)
            && (!format.is_color() || flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE))
    }

    pub fn create_texture(&mut self, format: StorageFormat, width: u32, height: u32, levels: u32, layers: u32) -> GpuTexture {
        self.create_texture_ext(format, width, height, layers, levels, false, 1)
    }

    /// A texture with `layers` array layers, or `layers` depth when `d3`.
    #[allow(clippy::too_many_arguments)]
    pub fn create_texture_ext(
        &mut self,
        format: StorageFormat,
        width: u32,
        height: u32,
        layers: u32,
        levels: u32,
        d3: bool,
        samples: u32,
    ) -> GpuTexture {
        let wf = wgpu_format(format);
        let allowed = wf.guaranteed_format_features(self.features).allowed_usages;
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        if samples == 1 {
            usage |= wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
        }
        usage &= allowed;
        if format.has_depth() || format.has_stencil() {
            usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
        }
        let texture = self.dev.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: layers,
            },
            mip_level_count: levels,
            sample_count: samples,
            dimension: if d3 { wgpu::TextureDimension::D3 } else { wgpu::TextureDimension::D2 },
            format: wf,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let id = self.alloc_id();
        GpuTexture {
            id,
            _tombstone: bind_cache::Tombstone::new(id, &self.bind_groups.graveyard),
            texture,
            format,
            width,
            height,
            levels,
            layers,
            d3,
            samples,
            views: Mutex::new(Default::default()),
        }
    }

    pub fn create_buffer(&mut self, size: u64) -> GpuBuffer {
        let size = size.max(4).next_multiple_of(4);
        let buffer = self.dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::INDEX
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let id = self.alloc_id();
        self.stats.buffers_created += 1;
        GpuBuffer {
            id,
            buffer,
            size,
            _tombstone: std::sync::Arc::new(bind_cache::Tombstone::new(id, &self.bind_groups.graveyard)),
        }
    }

    /// Whether commands recorded since the last submission use `buffer`.
    pub fn buffer_busy(&self, buffer: &GpuBuffer) -> bool {
        self.used.contains(&buffer.id)
    }

    /// Reads `len` bytes at `offset` (multiples of 4) back from a buffer,
    /// waiting for the GPU.
    pub fn read_buffer(&mut self, buffer: &GpuBuffer, offset: u64, len: u64) -> Vec<u8> {
        if len == 0 {
            return Vec::new();
        }
        self.settle();
        let staging = self.dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.encoder().copy_buffer_to_buffer(&buffer.buffer, offset, &staging, 0, len);
        self.submit();
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.wait_idle();
        let Ok(mapped) = slice.get_mapped_range() else {
            self.internal_error("buffer readback mapping failed".into());
            return vec![0; len as usize];
        };
        mapped.to_vec()
    }

    /// Placeholder buffers bound to transform feedback slots by draws that
    /// do not capture: a storage buffer and a 32-byte uniform buffer.
    fn tf_placeholders(&mut self) -> (wgpu::Buffer, wgpu::Buffer) {
        if self.tf_placeholders.is_none() {
            let make = |usage| {
                self.dev.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: 32,
                    usage,
                    mapped_at_creation: false,
                })
            };
            self.tf_placeholders = Some((make(wgpu::BufferUsages::STORAGE), make(wgpu::BufferUsages::UNIFORM)));
        }
        self.tf_placeholders.clone().unwrap()
    }

    /// Orders a queue write to resource `id` after everything recorded so far.
    fn before_queue_write(&mut self, id: u64) {
        if self.target.as_ref().is_some_and(|t| t.ids.contains(&id)) {
            self.settle();
        }
        if self.used.contains(&id) {
            self.submit();
        }
        self.pending_writes = true;
    }

    /// Writes `data` (a multiple of 4 bytes) at `offset` (a multiple of 4).
    pub fn write_buffer(&mut self, buffer: &GpuBuffer, offset: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.before_queue_write(buffer.id);
        self.dev.queue.write_buffer(&buffer.buffer, offset, data);
        self.stats.queue_writes += 1;
        self.stats.queue_write_bytes += data.len() as u64;
    }

    fn queue_write(
        &mut self,
        texture: &GpuTexture,
        level: u32,
        origin: (u32, u32, u32),
        size: (u32, u32, u32),
        aspect: wgpu::TextureAspect,
        texel: u32,
        data: &[u8],
    ) {
        self.queue_write_strided(texture, level, origin, size, aspect, (size.0 * texel, size.1), data);
    }

    /// `queue_write` of rows `pitch.0` bytes apart and images `pitch.1` rows
    /// apart.
    #[allow(clippy::too_many_arguments)]
    fn queue_write_strided(
        &mut self,
        texture: &GpuTexture,
        level: u32,
        origin: (u32, u32, u32),
        size: (u32, u32, u32),
        aspect: wgpu::TextureAspect,
        pitch: (u32, u32),
        data: &[u8],
    ) {
        self.before_queue_write(texture.id);
        self.dev.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture.texture,
                mip_level: level,
                origin: wgpu::Origin3d {
                    x: origin.0,
                    y: origin.1,
                    z: origin.2,
                },
                aspect,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(pitch.0),
                rows_per_image: Some(pitch.1),
            },
            wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: size.2,
            },
        );
    }

    /// Writes a box of tightly packed texels in `texture.format`'s encoding
    /// (`StorageFormat::encode`). `origin.2` is the layer or 3D slice.
    pub fn write_texture(
        &mut self,
        texture: &GpuTexture,
        level: u32,
        origin: (u32, u32, u32),
        size: (u32, u32, u32),
        data: &[u8],
    ) {
        if size.0 == 0 || size.1 == 0 || size.2 == 0 {
            return;
        }
        let format = texture.format;
        // wgpu copies depth and stencil only as whole subresources.
        let whole = origin.0 == 0 && origin.1 == 0 && (size.0, size.1) == texture.level_size(level);
        if format.is_color() || (!depth_needs_draw(format) && whole) {
            let texel = format.texel_size() as u32;
            return self.queue_write(texture, level, origin, size, wgpu::TextureAspect::All, texel, data);
        }
        let n = (size.0 * size.1 * size.2) as usize;
        if format == StorageFormat::Stencil8 {
            return self.write_stencil_by_draw(texture, level, origin, size, &data[..n]);
        }
        let stride = format.texel_size();
        let depth: Vec<f32> = (0..n)
            .map(|i| {
                let b = &data[i * stride..];
                if format == StorageFormat::Depth16 {
                    u16::from_le_bytes([b[0], b[1]]) as f32 / 65535.0
                } else {
                    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
                }
            })
            .collect();
        if format.has_stencil() {
            let stencil: Vec<u8> = (0..n).map(|i| data[i * stride + 4]).collect();
            if whole {
                self.queue_write(texture, level, origin, size, wgpu::TextureAspect::StencilOnly, 1, &stencil);
            } else {
                self.write_stencil_by_draw(texture, level, origin, size, &stencil);
            }
        }
        self.write_depth_by_draw(texture, level, origin, size, &depth);
    }

    /// `write_texture` of a colour texture from texels whose rows start
    /// `pitch.0` bytes apart and images `pitch.1` rows apart.
    pub fn write_texture_strided(
        &mut self,
        texture: &GpuTexture,
        level: u32,
        origin: (u32, u32, u32),
        size: (u32, u32, u32),
        pitch: (u32, u32),
        data: &[u8],
    ) {
        debug_assert!(texture.format.is_color());
        if size.0 == 0 || size.1 == 0 || size.2 == 0 {
            return;
        }
        self.queue_write_strided(texture, level, origin, size, wgpu::TextureAspect::All, pitch, data);
    }

    /// Copies a box between images of two textures of the same format.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture(
        &mut self,
        src: &GpuTexture,
        src_level: u32,
        src_origin: (u32, u32, u32),
        dst: &GpuTexture,
        dst_level: u32,
        dst_origin: (u32, u32, u32),
        size: (u32, u32, u32),
    ) {
        if size.0 == 0 || size.1 == 0 || size.2 == 0 {
            return;
        }
        if depth_needs_draw(src.format) {
            return self.copy_depth_by_draw(src, src_level, src_origin, dst, dst_level, dst_origin, size);
        }
        self.settle();
        self.used.insert(src.id);
        self.used.insert(dst.id);
        fn info(t: &GpuTexture, level: u32, o: (u32, u32, u32)) -> wgpu::TexelCopyTextureInfo<'_> {
            wgpu::TexelCopyTextureInfo {
                texture: &t.texture,
                mip_level: level,
                origin: wgpu::Origin3d { x: o.0, y: o.1, z: o.2 },
                aspect: wgpu::TextureAspect::All,
            }
        }
        let (s, d) = (info(src, src_level, src_origin), info(dst, dst_level, dst_origin));
        self.encoder().copy_texture_to_texture(
            s,
            d,
            wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: size.2,
            },
        );
    }

    /// Reads a rectangle of one layer of a colour image as tightly packed
    /// texels in its storage encoding, in texture row order. Blocks until the
    /// GPU is done.
    pub fn read_texture(
        &mut self,
        texture: &GpuTexture,
        level: u32,
        layer: u32,
        origin: (u32, u32),
        size: (u32, u32),
    ) -> Vec<u8> {
        let (w, h) = size;
        let texel = texture.format.texel_size() as u32;
        if w == 0 || h == 0 {
            return Vec::new();
        }
        if texture.samples > 1 && texture.format.is_color() && level == 0 && layer == 0 {
            let resolved = self.resolve_texture(texture);
            return self.read_texture(&resolved, 0, 0, origin, size);
        }
        if texture.samples > 1 || !texture.format.is_color() {
            self.internal_error("readback of a multisampled or depth texture".into());
            return vec![0; (w * h * texel) as usize];
        }
        self.settle();
        let pitch = (w * texel).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = self.dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: pitch as u64 * h as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.encoder().copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture.texture,
                mip_level: level,
                origin: wgpu::Origin3d {
                    x: origin.0,
                    y: origin.1,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.submit();
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.wait_idle();
        let row = (w * texel) as usize;
        let mut out = Vec::with_capacity(row * h as usize);
        let Ok(mapped) = slice.get_mapped_range() else {
            self.internal_error("readback mapping failed".into());
            out.resize(row * h as usize, 0);
            return out;
        };
        for r in 0..h as usize {
            let start = r * pitch as usize;
            out.extend_from_slice(&mapped[start..start + row]);
        }
        drop(mapped);
        staging.unmap();
        out
    }

    /// Resolves a multisampled colour texture into a new single-sampled one.
    pub fn resolve_texture(&mut self, src: &GpuTexture) -> GpuTexture {
        let dst = self.create_texture_ext(src.format, src.width, src.height, 1, 1, false, 1);
        self.settle();
        let (view, _) = src.attachment_view(0, 0);
        let (resolve, _) = dst.attachment_view(0, 0);
        self.used.insert(src.id);
        self.used.insert(dst.id);
        let _pass = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: Some(&resolve),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        dst
    }

    fn end_pass(&mut self) {
        self.pass = None;
    }

    /// Applies pending clears and ends the render pass, so that commands
    /// outside a pass can be recorded.
    pub fn settle(&mut self) {
        if self.pass.is_none() && !self.pending.is_empty() {
            self.begin_pass();
        }
        self.end_pass();
    }

    /// Submits everything recorded so far.
    pub fn submit(&mut self) {
        let open = self.batch_open();
        self.settle();
        self.resolve_timestamps();
        self.flush_arena();
        if open || self.encoder.is_some() {
            let index = self.dev.queue.submit(self.encoder.take().map(|e| e.finish()));
            self.submitted(index.clone());
            self.timestamps_submitted(index);
        }
        self.used.clear();
        self.batch_draws = 0;
        self.bind_groups.end_submit();
    }

    fn submitted(&mut self, index: Option<wgpu::SubmissionIndex>) {
        self.submitted += 1;
        self.pending_writes = false;
        self.submit_stats.submits += 1;
        let n = self.submitted;
        let completed = self.completed.clone();
        self.dev.queue.on_submitted_work_done(move || {
            completed.fetch_max(n, Ordering::Release);
        });
        let done = self.completed.load(Ordering::Acquire);
        while self.in_flight.front().is_some_and(|f| f.0 <= done) || self.in_flight.len() >= 16 {
            self.in_flight.pop_front();
        }
        if let Some(index) = index {
            self.in_flight.push_back((n, index));
        }
    }

    /// The submission that a fence inserted now waits for: the open batch
    /// if anything has been recorded since the last submission, otherwise
    /// the last submission (0 when there has been none).
    pub fn fence(&self) -> u64 {
        self.submitted + self.batch_open() as u64
    }

    /// Whether anything has been recorded or written since the last
    /// submission.
    fn batch_open(&self) -> bool {
        self.encoder.is_some() || self.pending_writes || !self.pending.is_empty() || self.batch_bytes > 0
    }

    /// Whether the GPU is known to have finished submission `fence`, without
    /// asking the device.
    pub fn fence_signalled(&self, fence: u64) -> bool {
        fence <= self.completed.load(Ordering::Acquire)
    }

    /// Whether submission `fence` has finished, checking without blocking.
    /// A fence whose batch is still open is submitted, so that repeated
    /// checks always end up signalled.
    pub fn fence_status(&mut self, fence: u64) -> bool {
        if self.fence_signalled(fence) {
            return true;
        }
        if fence > self.submitted {
            self.submit();
        } else {
            self.poll();
        }
        self.fence_signalled(fence)
    }

    /// Waits up to `timeout_ns` (`u64::MAX`: forever) for submission
    /// `fence` to finish, submitting it first if its batch is still open.
    pub fn wait_fence(&mut self, fence: u64, timeout_ns: u64) -> bool {
        if self.fence_signalled(fence) {
            return true;
        }
        if fence > self.submitted {
            self.submit();
        }
        let submission_index = self.in_flight.iter().find(|f| f.0 >= fence).map(|f| f.1.clone());
        let timeout = (timeout_ns != u64::MAX).then(|| Duration::from_nanos(timeout_ns));
        let r = self.poll_device(wgpu::PollType::Wait { submission_index, timeout });
        if matches!(r, Ok(wgpu::PollStatus::QueueEmpty | wgpu::PollStatus::WaitSucceeded)) {
            self.completed.fetch_max(fence, Ordering::Release);
        }
        self.fence_signalled(fence)
    }

    /// `Device::poll`, counted in `submit_stats`.
    pub(super) fn poll_device(&mut self, ty: wgpu::PollType) -> Result<wgpu::PollStatus, wgpu::PollError> {
        self.submit_stats.polls += 1;
        if matches!(ty, wgpu::PollType::Wait { .. }) {
            self.submit_stats.waits += 1;
        }
        self.dev.device.poll(ty)
    }

    /// Waits for everything submitted so far.
    fn wait_idle(&mut self) {
        if self.poll_device(wgpu::PollType::wait_indefinitely()).is_ok() {
            self.completed.fetch_max(self.submitted, Ordering::Release);
        }
    }

    /// Submits once a batch of draws has been recorded, so that wgpu's
    /// deferred command encoding, GPU latency and transient memory stay
    /// bounded between `glFlush` calls. Called before a GL draw allocates
    /// transient data.
    pub fn submit_full_batch(&mut self) {
        const BATCH_DRAWS: u32 = 2048;
        self.arena_draw += 1;
        if self.batch_draws >= BATCH_DRAWS || self.arena_over_budget() {
            self.submit();
        }
    }

    /// Processes finished GPU work without blocking.
    pub fn poll(&mut self) {
        let _ = self.poll_device(wgpu::PollType::Poll);
    }

    /// `glFinish`.
    pub fn finish(&mut self) {
        self.submit();
        self.wait_idle();
    }

    fn target_key(target: &Target) -> TargetKey {
        TargetKey {
            colors: target.colors.iter().map(|c| c.map(|a| (a.texture.id, a.level, a.layer))).collect(),
            depth_stencil: target.depth_stencil.map(|a| (a.texture.id, a.level, a.layer)),
        }
    }

    /// Makes `target` the current render target, ending work on the old one.
    fn set_target(&mut self, target: &Target) {
        let key = Self::target_key(target);
        if self.target.as_ref().is_some_and(|t| t.key == key) {
            return;
        }
        self.settle();
        let mut ids = Vec::new();
        let colors = target
            .colors
            .iter()
            .map(|c| {
                c.map(|a| {
                    ids.push(a.texture.id);
                    a.texture.attachment_view(a.level, a.layer)
                })
            })
            .collect();
        let depth_stencil = target.depth_stencil.map(|a| {
            ids.push(a.texture.id);
            (a.texture.attachment_view(a.level, a.layer).0, a.texture.format)
        });
        self.target = Some(CurrentTarget {
            key,
            colors,
            depth_stencil,
            ids,
        });
    }

    /// Forgets the current target if it uses texture `id` (which is going
    /// away), applying its pending clears first.
    pub fn release_texture(&mut self, id: u64) {
        if self.target.as_ref().is_some_and(|t| t.ids.contains(&id)) {
            self.settle();
            self.target = None;
        }
    }

    fn begin_pass(&mut self) {
        let Some(target) = &self.target else {
            return;
        };
        self.draw_cache.new_pass();
        let pending = std::mem::take(&mut self.pending);
        let colors = target.colors.clone();
        let depth_stencil = target.depth_stencil.clone();
        let ids = target.ids.clone();
        self.used.extend(ids);
        let color_attachments: Vec<Option<wgpu::RenderPassColorAttachment>> = colors
            .iter()
            .enumerate()
            .map(|(i, c)| {
                c.as_ref().map(|(view, slice)| wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: *slice,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: match pending.colors.get(i).copied().flatten() {
                            Some(c) => wgpu::LoadOp::Clear(wgpu::Color {
                                r: c[0],
                                g: c[1],
                                b: c[2],
                                a: c[3],
                            }),
                            None => wgpu::LoadOp::Load,
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })
            })
            .collect();
        let ds_attachment = depth_stencil.as_ref().map(|(view, format)| {
            wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: format.has_depth().then(|| wgpu::Operations {
                    load: match pending.depth {
                        Some(d) => wgpu::LoadOp::Clear(d),
                        None => wgpu::LoadOp::Load,
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: format.has_stencil().then(|| wgpu::Operations {
                    load: match pending.stencil {
                        Some(s) => wgpu::LoadOp::Clear(s),
                        None => wgpu::LoadOp::Load,
                    },
                    store: wgpu::StoreOp::Store,
                }),
            }
        });
        let query_set = self.occlusion.as_ref().map(|r| r.set.clone());
        let pass = self
            .encoder()
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &color_attachments,
                depth_stencil_attachment: ds_attachment,
                timestamp_writes: None,
                occlusion_query_set: query_set.as_ref(),
                multiview_mask: None,
            })
            .forget_lifetime();
        self.pass = Some(pass);
        self.pass_queries = self.occlusion.is_some();
    }

    fn ensure_pass(&mut self) {
        if self.pass.is_none() {
            self.begin_pass();
        }
    }

    /// `glClear` and `glClearBuffer*` on `target`. Full clears become load
    /// operations of the next render pass on the target; partial ones are
    /// drawn.
    pub fn clear(&mut self, target: &Target, ops: &ClearOps) {
        self.set_target(target);
        let any_full = ops.colors.iter().any(|c| matches!(c, Some(ClearAspect::Full(_))))
            || matches!(ops.depth, Some(ClearAspect::Full(_)))
            || matches!(ops.stencil, Some(ClearAspect::Full(_)));
        if any_full {
            self.end_pass();
            if self.pending.colors.len() < ops.colors.len() {
                self.pending.colors.resize(ops.colors.len(), None);
            }
            for (i, c) in ops.colors.iter().enumerate() {
                if let Some(ClearAspect::Full(c)) = c {
                    self.pending.colors[i] = Some(*c);
                }
            }
            if let Some(ClearAspect::Full(d)) = ops.depth {
                self.pending.depth = Some(d);
            }
            if let Some(ClearAspect::Full(s)) = ops.stencil {
                self.pending.stencil = Some(s);
            }
        }
        let partial = draw::PartialClear {
            colors: ops
                .colors
                .iter()
                .map(|c| match c {
                    Some(ClearAspect::Partial(c)) => Some(*c),
                    _ => None,
                })
                .collect(),
            depth: match ops.depth {
                Some(ClearAspect::Partial(d)) => Some(d),
                _ => None,
            },
            stencil: match ops.stencil {
                Some(ClearAspect::Partial(s)) => Some(s),
                _ => None,
            },
        };
        if partial.colors.iter().any(|c| c.is_some()) || partial.depth.is_some() || partial.stencil.is_some() {
            self.clear_by_draw(target, ops, &partial);
        }
    }

    fn incomplete_texture(&mut self, dim: TexDim, kind: IncompleteKind) -> &GpuTexture {
        if !self.incomplete.contains_key(&(dim, kind)) {
            let layers = if dim == TexDim::Cube { 6 } else { 1 };
            let format = match kind {
                IncompleteKind::Float => StorageFormat::Rgba8,
                IncompleteKind::Sint => StorageFormat::Rgba8Sint,
                IncompleteKind::Uint => StorageFormat::Rgba8Uint,
                IncompleteKind::Depth => StorageFormat::Depth16,
            };
            let t = self.create_texture_ext(format, 1, 1, layers, 1, dim == TexDim::D3, 1);
            let texel: &[u8] = match kind {
                IncompleteKind::Float => &[0, 0, 0, 255],
                IncompleteKind::Sint | IncompleteKind::Uint => &[0, 0, 0, 1],
                IncompleteKind::Depth => &[0, 0],
            };
            let data = texel.repeat(layers as usize);
            self.queue_write(&t, 0, (0, 0, 0), (1, 1, layers), wgpu::TextureAspect::All, texel.len() as u32, &data);
            self.incomplete.insert((dim, kind), t);
        }
        &self.incomplete[&(dim, kind)]
    }
}
