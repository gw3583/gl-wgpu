//! Plain data that core builds from GL state and the backend translates.
//! GL enums are kept as GL values; the backend maps them to wgpu.

use super::{GpuBuffer, GpuTexture, Transient};
use crate::format::StorageFormat;
use crate::small_vec::SmallVec;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Topology {
    Points,
    Lines,
    LineStrip,
    Triangles,
    TriangleStrip,
}

impl Topology {
    pub fn is_triangles(self) -> bool {
        matches!(self, Topology::Triangles | Topology::TriangleStrip)
    }

    pub fn is_strip(self) -> bool {
        matches!(self, Topology::LineStrip | Topology::TriangleStrip)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum IndexFormat {
    U16,
    U32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BlendKey {
    pub eq_rgb: u32,
    pub eq_alpha: u32,
    pub src_rgb: u32,
    pub dst_rgb: u32,
    pub src_alpha: u32,
    pub dst_alpha: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StencilFaceKey {
    pub func: u32,
    pub fail: u32,
    pub zfail: u32,
    pub zpass: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StencilKey {
    pub front: StencilFaceKey,
    pub back: StencilFaceKey,
    pub read_mask: u32,
    pub write_mask: u32,
}

/// Pipeline state other than shaders, vertex layout and attachment formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RasterState {
    pub topology: Topology,
    pub strip_index_format: Option<IndexFormat>,
    /// `GL_FRONT` or `GL_BACK`, or 0 for no culling.
    pub cull: u32,
    /// GL's `glFrontFace` is `GL_CCW`.
    pub front_ccw: bool,
    pub blend: Option<BlendKey>,
    pub color_write: [bool; 4],
    /// Compare function and depth write; `None` disables the depth test.
    pub depth: Option<(u32, bool)>,
    pub stencil: Option<StencilKey>,
    pub depth_bias: i32,
    pub depth_bias_slope_bits: u32,
    pub alpha_to_coverage: bool,
    /// Multisample coverage mask (`glSampleCoverage`).
    pub sample_mask: u32,
    /// `glDepthRangef(n, f)` with `n > f`: the vertex module's depth sign
    /// override is -1.
    pub depth_reversed: bool,
    /// Points drawn as quads by the program's point variant.
    pub point_sprites: bool,
    /// Draws through the program's capturing vertex entry point.
    pub tf_capture: bool,
    /// Rasterizer discard: no colour, depth or stencil writes.
    pub discard: bool,
}

/// Vertex formats the backend can fetch directly. Integer and half-float
/// formats are for ES 3.0 attributes.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum VFormat {
    Float32(u8),
    Float16(u8),
    Unorm8(u8),
    Snorm8(u8),
    Unorm16(u8),
    Snorm16(u8),
    Uint8(u8),
    Sint8(u8),
    Uint16(u8),
    Sint16(u8),
    Uint32(u8),
    Sint32(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct VertexAttributeKey {
    pub format: VFormat,
    pub offset: u32,
    pub location: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct VertexBufferKey {
    pub stride: u32,
    pub instance: bool,
    /// End of this buffer's attributes in `VertexLayouts::attributes`.
    end: u32,
}

/// The vertex buffer layouts of a draw, one per vertex buffer, with their
/// attributes in one list so that the whole is reused between draws.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct VertexLayouts {
    buffers: Vec<VertexBufferKey>,
    attributes: Vec<VertexAttributeKey>,
}

impl VertexLayouts {
    pub fn clear(&mut self) {
        self.buffers.clear();
        self.attributes.clear();
    }

    pub fn push(&mut self, stride: u32, instance: bool, attributes: &[VertexAttributeKey]) {
        self.attributes.extend_from_slice(attributes);
        self.buffers.push(VertexBufferKey {
            stride,
            instance,
            end: self.attributes.len() as u32,
        });
    }

    pub fn iter(&self) -> impl Iterator<Item = (&VertexBufferKey, &[VertexAttributeKey])> + '_ {
        let starts = std::iter::once(0).chain(self.buffers.iter().map(|b| b.end));
        self.buffers
            .iter()
            .zip(starts)
            .map(|(b, start)| (b, &self.attributes[start as usize..b.end as usize]))
    }

    pub fn set_all_instance(&mut self) {
        for b in &mut self.buffers {
            b.instance = true;
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum BufferRef<'a> {
    Gpu(&'a GpuBuffer, u64),
    Transient(Transient),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TexDim {
    D2,
    Cube,
    D3,
    D2Array,
}

/// Where one channel of a sampled view comes from in the stored texel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Channel {
    R,
    G,
    B,
    A,
    Zero,
    One,
}

pub(crate) const IDENTITY_SWIZZLE: [Channel; 4] = [Channel::R, Channel::G, Channel::B, Channel::A];

/// The kind of texture an incomplete unit samples, matching the sampler's
/// binding type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum IncompleteKind {
    Float,
    Sint,
    Uint,
    Depth,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SamplerKey {
    pub min_filter: u32,
    pub mag_filter: u32,
    pub wrap_s: u32,
    pub wrap_t: u32,
    pub wrap_r: u32,
    pub min_lod_bits: u32,
    pub max_lod_bits: u32,
    /// Compare function for shadow samplers, or 0.
    pub compare: u32,
}

impl SamplerKey {
    pub fn nearest() -> Self {
        SamplerKey {
            min_filter: crate::gl::NEAREST,
            mag_filter: crate::gl::NEAREST,
            wrap_s: crate::gl::CLAMP_TO_EDGE,
            wrap_t: crate::gl::CLAMP_TO_EDGE,
            wrap_r: crate::gl::CLAMP_TO_EDGE,
            min_lod_bits: 0f32.to_bits(),
            max_lod_bits: 32f32.to_bits(),
            compare: 0,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum TexSource<'a> {
    Texture {
        texture: &'a GpuTexture,
        dim: TexDim,
        base_level: u32,
        mip_count: u32,
        /// Applied only when the device has `TEXTURE_COMPONENT_SWIZZLE`.
        swizzle: [Channel; 4],
    },
    /// The texture for an incomplete texture unit: samples as (0, 0, 0, 1).
    Incomplete(TexDim, IncompleteKind),
}

#[derive(Clone, Copy)]
pub(crate) struct TextureBinding<'a> {
    pub texture_slot: (u32, u32),
    pub sampler_slot: (u32, u32),
    pub source: TexSource<'a>,
    pub sampler: SamplerKey,
    /// Bind as unfilterable float with a non-filtering sampler (depth and
    /// 32-bit float textures read by a float sampler).
    pub unfilterable: bool,
}

/// One image of a texture used as a render pass attachment.
#[derive(Clone, Copy)]
pub(crate) struct Attachment<'a> {
    pub texture: &'a GpuTexture,
    pub level: u32,
    /// Array layer, cube face or 3D slice.
    pub layer: u32,
    /// The GL format has no alpha: writes leave the stored 1.0 alone.
    pub alpha_masked: bool,
}

#[derive(Clone)]
pub(crate) struct Target<'a> {
    /// Indexed by draw buffer.
    pub colors: SmallVec<Option<Attachment<'a>>, 8>,
    pub depth_stencil: Option<Attachment<'a>>,
    /// Whether the depth and stencil attachment points are in use; a
    /// combined image attached to only one of them has the other aspect
    /// ignored.
    pub depth_attached: bool,
    pub stencil_attached: bool,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
}

impl Target<'_> {
    pub fn depth_stencil_format(&self) -> Option<StorageFormat> {
        self.depth_stencil.map(|a| a.texture.format)
    }

    pub fn has_depth(&self) -> bool {
        self.depth_attached && self.depth_stencil_format().is_some_and(|f| f.has_depth())
    }

    pub fn has_stencil(&self) -> bool {
        self.stencil_attached && self.depth_stencil_format().is_some_and(|f| f.has_stencil())
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ClearAspect<T> {
    Full(T),
    Partial(T),
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ClearOps {
    /// Per draw buffer; integer formats take the values as integers.
    pub colors: Vec<Option<ClearAspect<[f64; 4]>>>,
    pub depth: Option<ClearAspect<f32>>,
    pub stencil: Option<ClearAspect<u32>>,
    pub color_mask: [bool; 4],
    pub stencil_write_mask: u32,
    /// x, y, width, height in framebuffer rows (non-empty, inside the target).
    pub scissor: [u32; 4],
}

pub(crate) enum DrawRange {
    Vertices { first: u32, count: u32 },
    Indexed { first: u32, count: u32, base_vertex: i32 },
}

pub(crate) struct DrawCall<'a> {
    pub target: Target<'a>,
    pub program: &'a super::GpuProgram,
    pub raster: RasterState,
    pub vertex_layouts: &'a VertexLayouts,
    pub vertex_buffers: SmallVec<BufferRef<'a>, 20>,
    pub index: Option<(BufferRef<'a>, IndexFormat)>,
    pub range: DrawRange,
    pub uniforms: Option<Transient>,
    /// One buffer per `LinkedProgram::uniform_blocks` entry.
    pub uniform_blocks: Vec<Transient>,
    pub textures: SmallVec<TextureBinding<'a>, 16>,
    pub viewport: [f32; 4],
    pub depth_range: [f32; 2],
    pub scissor: [u32; 4],
    pub stencil_reference: u32,
    pub blend_constant: [f32; 4],
    pub instance_count: u32,
    pub first_instance: u32,
    /// The point variant's `params` buffer, for programs that have one.
    pub point_params: Option<Transient>,
    pub tf: Option<TfCapture<'a>>,
}

/// Transform feedback buffers (whole) and the capture parameters.
pub(crate) struct TfCapture<'a> {
    pub buffers: Vec<&'a GpuBuffer>,
    pub params: Transient,
}
