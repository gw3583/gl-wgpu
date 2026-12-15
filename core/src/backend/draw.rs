use crate::hash::FxHashMap;

use gl_wgpu_glsl::ScalarKind;

use super::program::BindingKind;
use super::types::*;
use super::{block_on, wgpu_format, Gpu, GpuTexture, Transient, ViewKey};
use crate::format::{SampleKind, StorageFormat};
use crate::gl;
use crate::small_vec::SmallVec;

/// Colour targets a pipeline can have.
const MAX_TARGETS: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct PipelineKey {
    program: u64,
    /// Interned `VertexLayouts` and unfilterable binding list.
    layouts: u32,
    unfilterable: u32,
    raster: RasterState,
    colors: [Option<(StorageFormat, bool)>; MAX_TARGETS],
    color_count: u8,
    depth_stencil: Option<StorageFormat>,
    samples: u32,
}

/// Lookup state and scratch space kept between draws.
#[derive(Default)]
pub(super) struct DrawCache {
    layout_ids: FxHashMap<VertexLayouts, u32>,
    /// The last layouts looked up, to skip hashing when they repeat.
    last_layouts: Option<(VertexLayouts, u32)>,
    unfilterable_ids: FxHashMap<Vec<(u32, u32)>, u32>,
    /// The pipeline of the last draw.
    current: Option<(PipelineKey, wgpu::RenderPipeline)>,
    unfilterable: Vec<(u32, u32)>,
    groups: Vec<wgpu::BindGroup>,
    offsets: Vec<u32>,
    offset_ends: Vec<usize>,
    pass: PassState,
}

/// What draws have set in the open render pass, so that unchanged state is
/// not set again.
#[derive(Default)]
struct PassState {
    pipeline: Option<PipelineKey>,
    groups: Vec<wgpu::BindGroup>,
    offsets: Vec<u32>,
    offset_ends: Vec<usize>,
    /// Buffer or arena chunk id, offset and size.
    vertex_buffers: SmallVec<Option<(u64, u64, u64)>, 20>,
    index: Option<(u64, u64, u64, IndexFormat)>,
    viewport: Option<[f32; 6]>,
    scissor: Option<[u32; 4]>,
    stencil_reference: Option<u32>,
    blend_constant: Option<[f32; 4]>,
}

impl DrawCache {
    /// Forgets the state set in the previous render pass.
    pub(super) fn new_pass(&mut self) {
        let p = &mut self.pass;
        p.pipeline = None;
        p.groups.clear();
        p.offsets.clear();
        p.offset_ends.clear();
        p.vertex_buffers.clear();
        p.index = None;
        p.viewport = None;
        p.scissor = None;
        p.stencil_reference = None;
        p.blend_constant = None;
    }
}

fn buffer_id(chunks: &[super::Chunk], r: &BufferRef) -> (u64, u64, u64) {
    match r {
        BufferRef::Gpu(b, offset) => (b.id, *offset, b.size.saturating_sub(*offset)),
        BufferRef::Transient(t) => (chunks[t.chunk].id, t.offset, t.size),
    }
}

fn slice_of<'a>(chunks: &'a [super::Chunk], r: &'a BufferRef) -> (&'a wgpu::Buffer, u64, u64) {
    match r {
        BufferRef::Gpu(b, offset) => (&b.buffer, *offset, b.size.saturating_sub(*offset)),
        BufferRef::Transient(t) => (&chunks[t.chunk].buffer, t.offset, t.size),
    }
}

/// A program's bind group layouts with some float textures switched to
/// unfilterable.
pub(super) struct LayoutVariant {
    groups: Vec<wgpu::BindGroupLayout>,
    layout: wgpu::PipelineLayout,
}

pub(super) struct PartialClear {
    pub colors: Vec<Option<[f64; 4]>>,
    pub depth: Option<f32>,
    pub stencil: Option<u32>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ClearKey {
    /// Per attachment: format and write mask (all false when not cleared).
    colors: Vec<Option<(StorageFormat, [bool; 4])>>,
    depth_stencil: Option<StorageFormat>,
    depth_write: bool,
    stencil_write_mask: u32,
    samples: u32,
}

pub(super) struct InternalPipelines {
    module: wgpu::ShaderModule,
    clear_layout: wgpu::BindGroupLayout,
    clear_pipeline_layout: wgpu::PipelineLayout,
    clear: FxHashMap<ClearKey, wgpu::RenderPipeline>,
    blit_layout: wgpu::BindGroupLayout,
    blit_pipeline_layout: wgpu::PipelineLayout,
    blit: FxHashMap<(&'static str, StorageFormat), wgpu::RenderPipeline>,
    blit3d_layout: wgpu::BindGroupLayout,
    blit3d_pipeline_layout: wgpu::PipelineLayout,
    depth_layouts: [wgpu::BindGroupLayout; 2],
    depth_pipeline_layouts: [wgpu::PipelineLayout; 2],
    depth: FxHashMap<(StorageFormat, bool), wgpu::RenderPipeline>,
    linear: wgpu::Sampler,
}

const INTERNAL_WGSL: &str = r#"
fn corner(i: u32) -> vec2<f32> {
    return vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
}

@vertex fn full_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(corner(i), 0.0, 1.0);
}

@group(0) @binding(0) var blit_tex: texture_2d<f32>;
@group(0) @binding(1) var blit_sampler: sampler;
struct BlitOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex fn blit_vs(@builtin(vertex_index) i: u32) -> BlitOut {
    let p = corner(i);
    return BlitOut(vec4<f32>(p, 0.0, 1.0), vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5));
}
@vertex fn blit_flip_vs(@builtin(vertex_index) i: u32) -> BlitOut {
    let p = corner(i);
    return BlitOut(vec4<f32>(p, 0.0, 1.0), vec2<f32>(p.x * 0.5 + 0.5, 0.5 + p.y * 0.5));
}
@fragment fn blit_fs(v: BlitOut) -> @location(0) vec4<f32> {
    return textureSampleLevel(blit_tex, blit_sampler, v.uv, 0.0);
}
"#;

const BLIT3D_WGSL: &str = r#"
fn corner(i: u32) -> vec2<f32> {
    return vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
}
struct BlitOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn blit_vs(@builtin(vertex_index) i: u32) -> BlitOut {
    let p = corner(i);
    return BlitOut(vec4<f32>(p, 0.0, 1.0), vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5));
}
@group(0) @binding(0) var src: texture_3d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<uniform> w: vec4<f32>;
@fragment fn blit3d_fs(v: BlitOut) -> @location(0) vec4<f32> {
    return textureSampleLevel(src, smp, vec3<f32>(v.uv, w.x), 0.0);
}
"#;

const DEPTH_WGSL: &str = r#"
fn corner(i: u32) -> vec2<f32> {
    return vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
}
@vertex fn full_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(corner(i), 0.0, 1.0);
}
@group(0) @binding(0) var<uniform> offset: vec4<i32>;
@group(0) @binding(1) var src: texture_2d<f32>;
@fragment fn depth_fs(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {
    return textureLoad(src, vec2<i32>(p.xy) + offset.xy, 0).r;
}
"#;

const DEPTH_COPY_WGSL: &str = r#"
fn corner(i: u32) -> vec2<f32> {
    return vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
}
@vertex fn full_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(corner(i), 0.0, 1.0);
}
@group(0) @binding(0) var<uniform> offset: vec4<i32>;
@group(0) @binding(1) var src: texture_depth_2d;
@fragment fn depth_fs(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {
    return textureLoad(src, vec2<i32>(p.xy) + offset.xy, 0);
}
"#;

/// WGSL for a clear draw writing `key`'s colour attachments.
fn clear_wgsl(key: &ClearKey) -> String {
    let mut s = String::from(
        "struct Clear { color: vec4<f32>, depth: f32, icolor: vec4<i32>, ucolor: vec4<u32> }\n\
         @group(0) @binding(0) var<uniform> clear: Clear;\n\
         fn corner(i: u32) -> vec2<f32> { return vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0; }\n\
         @vertex fn clear_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {\n\
             return vec4<f32>(corner(i), clear.depth, 1.0);\n}\n",
    );
    let outputs: Vec<(usize, SampleKind)> = key
        .colors
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.map(|(f, _)| (i, f.kind())))
        .collect();
    if outputs.is_empty() {
        s.push_str("@fragment fn clear_fs() {}\n");
        return s;
    }
    s.push_str("struct Out {\n");
    for (i, k) in &outputs {
        let ty = match k {
            SampleKind::Float => "f32",
            SampleKind::Int => "i32",
            SampleKind::Uint => "u32",
        };
        s.push_str(&format!("    @location({i}) c{i}: vec4<{ty}>,\n"));
    }
    s.push_str("}\n@fragment fn clear_fs() -> Out {\n    var o: Out;\n");
    for (i, k) in &outputs {
        let v = match k {
            SampleKind::Float => "clear.color",
            SampleKind::Int => "clear.icolor",
            SampleKind::Uint => "clear.ucolor",
        };
        s.push_str(&format!("    o.c{i} = {v};\n"));
    }
    s.push_str("    return o;\n}\n");
    s
}

fn output_matches(kind: ScalarKind, format: StorageFormat) -> bool {
    matches!(
        (kind, format.kind()),
        (ScalarKind::Float, SampleKind::Float) | (ScalarKind::Int, SampleKind::Int) | (ScalarKind::Uint, SampleKind::Uint)
    )
}

fn blendable(format: StorageFormat) -> bool {
    format.kind() == SampleKind::Float && !format.is_float32()
}

fn bgl_entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty,
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    bgl_entry(
        binding,
        wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    )
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    bgl_entry(
        binding,
        wgpu::BindingType::Texture {
            sample_type,
            view_dimension: dim,
            multisampled: false,
        },
    )
}

fn compare(func: u32) -> wgpu::CompareFunction {
    match func {
        gl::NEVER => wgpu::CompareFunction::Never,
        gl::LESS => wgpu::CompareFunction::Less,
        gl::EQUAL => wgpu::CompareFunction::Equal,
        gl::LEQUAL => wgpu::CompareFunction::LessEqual,
        gl::GREATER => wgpu::CompareFunction::Greater,
        gl::NOTEQUAL => wgpu::CompareFunction::NotEqual,
        gl::GEQUAL => wgpu::CompareFunction::GreaterEqual,
        _ => wgpu::CompareFunction::Always,
    }
}

fn stencil_op(op: u32) -> wgpu::StencilOperation {
    match op {
        gl::ZERO => wgpu::StencilOperation::Zero,
        gl::REPLACE => wgpu::StencilOperation::Replace,
        gl::INCR => wgpu::StencilOperation::IncrementClamp,
        gl::DECR => wgpu::StencilOperation::DecrementClamp,
        gl::INVERT => wgpu::StencilOperation::Invert,
        gl::INCR_WRAP => wgpu::StencilOperation::IncrementWrap,
        gl::DECR_WRAP => wgpu::StencilOperation::DecrementWrap,
        _ => wgpu::StencilOperation::Keep,
    }
}

fn blend_factor(f: u32) -> wgpu::BlendFactor {
    use wgpu::BlendFactor as B;
    match f {
        gl::ZERO => B::Zero,
        gl::ONE => B::One,
        gl::SRC_COLOR => B::Src,
        gl::ONE_MINUS_SRC_COLOR => B::OneMinusSrc,
        gl::DST_COLOR => B::Dst,
        gl::ONE_MINUS_DST_COLOR => B::OneMinusDst,
        gl::SRC_ALPHA => B::SrcAlpha,
        gl::ONE_MINUS_SRC_ALPHA => B::OneMinusSrcAlpha,
        gl::DST_ALPHA => B::DstAlpha,
        gl::ONE_MINUS_DST_ALPHA => B::OneMinusDstAlpha,
        gl::CONSTANT_COLOR | gl::CONSTANT_ALPHA => B::Constant,
        gl::ONE_MINUS_CONSTANT_COLOR | gl::ONE_MINUS_CONSTANT_ALPHA => B::OneMinusConstant,
        gl::SRC_ALPHA_SATURATE => B::SrcAlphaSaturated,
        gl::SRC1_COLOR_EXT => B::Src1,
        gl::ONE_MINUS_SRC1_COLOR_EXT => B::OneMinusSrc1,
        gl::SRC1_ALPHA_EXT => B::Src1Alpha,
        gl::ONE_MINUS_SRC1_ALPHA_EXT => B::OneMinusSrc1Alpha,
        _ => B::One,
    }
}

fn blend_component(eq: u32, src: u32, dst: u32) -> wgpu::BlendComponent {
    let operation = match eq {
        gl::FUNC_SUBTRACT => wgpu::BlendOperation::Subtract,
        gl::FUNC_REVERSE_SUBTRACT => wgpu::BlendOperation::ReverseSubtract,
        gl::MIN => wgpu::BlendOperation::Min,
        gl::MAX => wgpu::BlendOperation::Max,
        _ => wgpu::BlendOperation::Add,
    };
    let (src, dst) = if matches!(eq, gl::MIN | gl::MAX) {
        (wgpu::BlendFactor::One, wgpu::BlendFactor::One)
    } else {
        (blend_factor(src), blend_factor(dst))
    };
    wgpu::BlendComponent {
        src_factor: src,
        dst_factor: dst,
        operation,
    }
}

fn write_mask(m: [bool; 4]) -> wgpu::ColorWrites {
    let mut w = wgpu::ColorWrites::empty();
    for (on, bit) in m.iter().zip([
        wgpu::ColorWrites::RED,
        wgpu::ColorWrites::GREEN,
        wgpu::ColorWrites::BLUE,
        wgpu::ColorWrites::ALPHA,
    ]) {
        if *on {
            w |= bit;
        }
    }
    w
}

pub(super) fn vertex_format(f: VFormat) -> Option<wgpu::VertexFormat> {
    use wgpu::VertexFormat as V;
    Some(match f {
        VFormat::Float32(1) => V::Float32,
        VFormat::Float32(2) => V::Float32x2,
        VFormat::Float32(3) => V::Float32x3,
        VFormat::Float32(4) => V::Float32x4,
        VFormat::Float16(1) => V::Float16,
        VFormat::Float16(2) => V::Float16x2,
        VFormat::Float16(4) => V::Float16x4,
        VFormat::Unorm8(1) => V::Unorm8,
        VFormat::Unorm8(2) => V::Unorm8x2,
        VFormat::Unorm8(4) => V::Unorm8x4,
        VFormat::Snorm8(1) => V::Snorm8,
        VFormat::Snorm8(2) => V::Snorm8x2,
        VFormat::Snorm8(4) => V::Snorm8x4,
        VFormat::Unorm16(1) => V::Unorm16,
        VFormat::Unorm16(2) => V::Unorm16x2,
        VFormat::Unorm16(4) => V::Unorm16x4,
        VFormat::Snorm16(1) => V::Snorm16,
        VFormat::Snorm16(2) => V::Snorm16x2,
        VFormat::Snorm16(4) => V::Snorm16x4,
        VFormat::Uint8(1) => V::Uint8,
        VFormat::Uint8(2) => V::Uint8x2,
        VFormat::Uint8(4) => V::Uint8x4,
        VFormat::Sint8(1) => V::Sint8,
        VFormat::Sint8(2) => V::Sint8x2,
        VFormat::Sint8(4) => V::Sint8x4,
        VFormat::Uint16(1) => V::Uint16,
        VFormat::Uint16(2) => V::Uint16x2,
        VFormat::Uint16(4) => V::Uint16x4,
        VFormat::Sint16(1) => V::Sint16,
        VFormat::Sint16(2) => V::Sint16x2,
        VFormat::Sint16(4) => V::Sint16x4,
        VFormat::Uint32(1) => V::Uint32,
        VFormat::Uint32(2) => V::Uint32x2,
        VFormat::Uint32(3) => V::Uint32x3,
        VFormat::Uint32(4) => V::Uint32x4,
        VFormat::Sint32(1) => V::Sint32,
        VFormat::Sint32(2) => V::Sint32x2,
        VFormat::Sint32(3) => V::Sint32x3,
        VFormat::Sint32(4) => V::Sint32x4,
        _ => return None,
    })
}

fn address_mode(wrap: u32) -> wgpu::AddressMode {
    match wrap {
        gl::REPEAT => wgpu::AddressMode::Repeat,
        gl::MIRRORED_REPEAT => wgpu::AddressMode::MirrorRepeat,
        _ => wgpu::AddressMode::ClampToEdge,
    }
}

fn filter(f: u32) -> wgpu::FilterMode {
    match f {
        gl::LINEAR | gl::LINEAR_MIPMAP_NEAREST | gl::LINEAR_MIPMAP_LINEAR => wgpu::FilterMode::Linear,
        _ => wgpu::FilterMode::Nearest,
    }
}

fn mipmap_filter(f: u32) -> wgpu::MipmapFilterMode {
    match f {
        gl::NEAREST_MIPMAP_LINEAR | gl::LINEAR_MIPMAP_LINEAR => wgpu::MipmapFilterMode::Linear,
        _ => wgpu::MipmapFilterMode::Nearest,
    }
}

impl Gpu {
    fn internal(&mut self) -> &mut InternalPipelines {
        if self.internal.is_none() {
            let device = &self.dev.device;
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gl-wgpu internal"),
                source: wgpu::ShaderSource::Wgsl(INTERNAL_WGSL.into()),
            });
            let clear_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[bgl_entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                )],
            });
            let clear_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&clear_layout)],
                immediate_size: 0,
            });
            let filterable = wgpu::TextureSampleType::Float { filterable: true };
            let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[
                    texture_entry(0, filterable, wgpu::TextureViewDimension::D2),
                    bgl_entry(1, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                ],
            });
            let blit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&blit_layout)],
                immediate_size: 0,
            });
            let blit3d_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[
                    texture_entry(0, filterable, wgpu::TextureViewDimension::D3),
                    bgl_entry(1, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                    uniform_entry(2),
                ],
            });
            let blit3d_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&blit3d_layout)],
                immediate_size: 0,
            });
            let depth_layouts = [
                wgpu::TextureSampleType::Float { filterable: false },
                wgpu::TextureSampleType::Depth,
            ]
            .map(|t| {
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[uniform_entry(0), texture_entry(1, t, wgpu::TextureViewDimension::D2)],
                })
            });
            let depth_pipeline_layouts = [0, 1].map(|i| {
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[Some(&depth_layouts[i])],
                    immediate_size: 0,
                })
            });
            let linear = device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            });
            self.internal = Some(InternalPipelines {
                module,
                clear_layout,
                clear_pipeline_layout,
                clear: Default::default(),
                blit_layout,
                blit_pipeline_layout,
                blit: Default::default(),
                blit3d_layout,
                blit3d_pipeline_layout,
                depth_layouts,
                depth_pipeline_layouts,
                depth: Default::default(),
                linear,
            });
        }
        self.internal.as_mut().unwrap()
    }

    /// The sampler for `key` and the id that identifies it in bind group
    /// keys.
    fn sampler(&mut self, key: SamplerKey, non_filtering: bool) -> &(wgpu::Sampler, u64) {
        let key = if non_filtering {
            SamplerKey {
                min_filter: gl::NEAREST,
                mag_filter: gl::NEAREST,
                ..key
            }
        } else {
            key
        };
        if !self.samplers.contains_key(&key) {
            let id = self.alloc_id();
            let sampler = {
                let device = &self.dev.device;
                let min_lod = f32::from_bits(key.min_lod_bits).clamp(0.0, 32.0);
                let max_lod = f32::from_bits(key.max_lod_bits).clamp(min_lod, 32.0);
                device.create_sampler(&wgpu::SamplerDescriptor {
                    label: None,
                    address_mode_u: address_mode(key.wrap_s),
                    address_mode_v: address_mode(key.wrap_t),
                    address_mode_w: address_mode(key.wrap_r),
                    mag_filter: filter(key.mag_filter),
                    min_filter: filter(key.min_filter),
                    mipmap_filter: mipmap_filter(key.min_filter),
                    lod_min_clamp: min_lod,
                    lod_max_clamp: max_lod,
                    compare: (key.compare != 0).then(|| compare(key.compare)),
                    ..Default::default()
                })
            };
            self.samplers.insert(key, (sampler, id));
        }
        &self.samplers[&key]
    }

    /// The program's layouts with the texture bindings in `unfilterable`
    /// (and their samplers) switched to unfilterable float.
    fn layout_variant(&mut self, program: &super::GpuProgram, unfilterable: &[(u32, u32)]) -> &LayoutVariant {
        let key = (program.id, unfilterable.to_vec());
        if !self.layout_variants.contains_key(&key) {
            let device = &self.dev.device;
            let mut groups = Vec::new();
            for (g, entries) in program.group_entries.iter().enumerate() {
                let g = g as u32;
                let mut entries = entries.clone();
                for e in &mut entries {
                    if !unfilterable.contains(&(g, e.binding)) {
                        continue;
                    }
                    match &mut e.ty {
                        wgpu::BindingType::Texture { sample_type, .. } => {
                            *sample_type = wgpu::TextureSampleType::Float { filterable: false };
                        }
                        wgpu::BindingType::Sampler(t) => *t = wgpu::SamplerBindingType::NonFiltering,
                        _ => {}
                    }
                }
                groups.push(entries);
            }
            let layouts: Vec<wgpu::BindGroupLayout> = groups
                .iter()
                .map(|entries| device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries }))
                .collect();
            let refs: Vec<_> = layouts.iter().map(Some).collect();
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &refs,
                immediate_size: 0,
            });
            self.layout_variants.insert(key.clone(), LayoutVariant { groups: layouts, layout });
        }
        &self.layout_variants[&key]
    }

    fn layouts_id(&mut self, layouts: &VertexLayouts) -> u32 {
        let cache = &mut self.draw_cache;
        if let Some((l, id)) = &cache.last_layouts {
            if l == layouts {
                return *id;
            }
        }
        let id = match cache.layout_ids.get(layouts) {
            Some(&id) => id,
            None => {
                let id = cache.layout_ids.len() as u32;
                cache.layout_ids.insert(layouts.clone(), id);
                id
            }
        };
        match &mut cache.last_layouts {
            Some((l, i)) => {
                l.clone_from(layouts);
                *i = id;
            }
            None => cache.last_layouts = Some((layouts.clone(), id)),
        }
        id
    }

    fn unfilterable_id(&mut self, unfilterable: &[(u32, u32)]) -> u32 {
        if unfilterable.is_empty() {
            return 0;
        }
        let ids = &mut self.draw_cache.unfilterable_ids;
        if let Some(&id) = ids.get(unfilterable) {
            return id;
        }
        let id = ids.len() as u32 + 1;
        ids.insert(unfilterable.to_vec(), id);
        id
    }

    /// Makes the pipeline for `call` `draw_cache.current`.
    fn pipeline(&mut self, call: &DrawCall, unfilterable: &[(u32, u32)]) -> Option<()> {
        if call.target.colors.len() > MAX_TARGETS {
            self.internal_error("too many colour targets".into());
            return None;
        }
        let mut colors = [None; MAX_TARGETS];
        for (c, a) in colors.iter_mut().zip(call.target.colors.iter()) {
            *c = a.map(|a| (a.texture.format, a.alpha_masked));
        }
        let key = PipelineKey {
            program: call.program.id,
            layouts: self.layouts_id(call.vertex_layouts),
            unfilterable: self.unfilterable_id(unfilterable),
            raster: call.raster,
            colors,
            color_count: call.target.colors.len() as u8,
            depth_stencil: call.target.depth_stencil_format(),
            samples: call.target.samples,
        };
        if self.draw_cache.current.as_ref().is_some_and(|(k, _)| *k == key) {
            return Some(());
        }
        if let Some(p) = self.pipelines.get(&key) {
            self.draw_cache.current = Some((key, p.clone()));
            return Some(());
        }
        let pipeline_layout = if unfilterable.is_empty() {
            call.program.layout.clone()
        } else {
            self.layout_variant(call.program, unfilterable).layout.clone()
        };
        let r = &call.raster;
        let attributes: Vec<Vec<wgpu::VertexAttribute>> = call
            .vertex_layouts
            .iter()
            .map(|(_, attributes)| {
                attributes
                    .iter()
                    .map(|a| wgpu::VertexAttribute {
                        format: vertex_format(a.format).unwrap_or(wgpu::VertexFormat::Float32x4),
                        offset: a.offset as u64,
                        shader_location: a.location,
                    })
                    .collect()
            })
            .collect();
        let buffers: Vec<Option<wgpu::VertexBufferLayout>> = call
            .vertex_layouts
            .iter()
            .zip(&attributes)
            .map(|((l, _), a)| Some(wgpu::VertexBufferLayout {
                array_stride: l.stride as u64,
                step_mode: if l.instance {
                    wgpu::VertexStepMode::Instance
                } else {
                    wgpu::VertexStepMode::Vertex
                },
                attributes: a,
            }))
            .collect();
        let topology = match r.topology {
            _ if r.point_sprites => wgpu::PrimitiveTopology::TriangleStrip,
            Topology::Points => wgpu::PrimitiveTopology::PointList,
            Topology::Lines => wgpu::PrimitiveTopology::LineList,
            Topology::LineStrip => wgpu::PrimitiveTopology::LineStrip,
            Topology::Triangles => wgpu::PrimitiveTopology::TriangleList,
            Topology::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
        };
        let depth_stencil = key.depth_stencil.map(|format| {
            let (depth_compare, depth_write) = match r.depth {
                Some((func, write)) if format.has_depth() => (compare(func), write),
                _ => (wgpu::CompareFunction::Always, false),
            };
            let stencil = match r.stencil {
                Some(s) if format.has_stencil() => {
                    let face = |f: StencilFaceKey| wgpu::StencilFaceState {
                        compare: compare(f.func),
                        fail_op: stencil_op(f.fail),
                        depth_fail_op: stencil_op(f.zfail),
                        pass_op: stencil_op(f.zpass),
                    };
                    wgpu::StencilState {
                        front: face(s.front),
                        back: face(s.back),
                        read_mask: s.read_mask,
                        write_mask: s.write_mask,
                    }
                }
                _ => wgpu::StencilState::default(),
            };
            wgpu::DepthStencilState {
                format: wgpu_format(format),
                depth_write_enabled: Some(depth_write),
                depth_compare: Some(depth_compare),
                stencil,
                bias: wgpu::DepthBiasState {
                    constant: r.depth_bias,
                    slope_scale: f32::from_bits(r.depth_bias_slope_bits),
                    clamp: 0.0,
                },
            }
        });
        let targets: Vec<Option<wgpu::ColorTargetState>> = key.colors[..key.color_count as usize]
            .iter()
            .enumerate()
            .map(|(i, format)| {
                let (format, alpha_masked) = (*format)?;
                let output = call.program.outputs.iter().find(|o| o.0 == i as u32);
                if output.is_some_and(|o| !output_matches(o.1, format)) {
                    return None;
                }
                Some(wgpu::ColorTargetState {
                    format: wgpu_format(format),
                    blend: r.blend.filter(|_| blendable(format)).map(|b| wgpu::BlendState {
                        color: blend_component(b.eq_rgb, b.src_rgb, b.dst_rgb),
                        alpha: blend_component(b.eq_alpha, b.src_alpha, b.dst_alpha),
                    }),
                    write_mask: if output.is_some() {
                        let mut m = r.color_write;
                        if alpha_masked {
                            m[3] = false;
                        }
                        write_mask(m)
                    } else {
                        wgpu::ColorWrites::empty()
                    },
                })
            })
            .collect();
        let device = self.dev.device.clone();
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let reversed_depth = [(gl_wgpu_glsl::DEPTH_SIGN_CONSTANT, -1.0f64)];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &call.program.vertex,
                entry_point: Some(match (&call.program.point_entry, &call.program.tf_entry) {
                    (Some(e), _) if r.point_sprites => e,
                    (_, Some(e)) if r.tf_capture => e,
                    _ => &call.program.vertex_entry,
                }),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: if call.raster.depth_reversed && call.program.has_depth_sign { &reversed_depth } else { &[] },
                    ..Default::default()
                },
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState {
                topology,
                strip_index_format: r.strip_index_format.map(|f| match f {
                    IndexFormat::U16 => wgpu::IndexFormat::Uint16,
                    IndexFormat::U32 => wgpu::IndexFormat::Uint32,
                }),
                front_face: if r.front_ccw {
                    wgpu::FrontFace::Cw
                } else {
                    wgpu::FrontFace::Ccw
                },
                cull_mode: match r.cull {
                    gl::FRONT => Some(wgpu::Face::Front),
                    gl::BACK => Some(wgpu::Face::Back),
                    _ => None,
                },
                ..Default::default()
            },
            depth_stencil,
            multisample: wgpu::MultisampleState {
                count: key.samples,
                mask: r.sample_mask as u64,
                alpha_to_coverage_enabled: r.alpha_to_coverage && key.samples > 1,
            },
            fragment: Some(wgpu::FragmentState {
                module: &call.program.fragment,
                entry_point: Some(&call.program.fragment_entry),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });
        if let Some(err) = block_on(scope.pop()) {
            self.internal_error(format!("pipeline creation failed: {err}"));
            return None;
        }
        self.pipelines.insert(key, pipeline.clone());
        self.draw_cache.current = Some((key, pipeline));
        Some(())
    }

    fn buffer_slice<'a>(&'a self, r: &'a BufferRef) -> (&'a wgpu::Buffer, u64, u64) {
        slice_of(&self.chunks, r)
    }

    /// Mirrors wgpu's draw-time vertex and index range validation, which
    /// would otherwise invalidate the whole command encoder.
    fn draw_in_bounds(&self, call: &DrawCall) -> bool {
        let mut vertex_limit = u64::MAX;
        let mut instance_limit = u64::MAX;
        for ((layout, attributes), buf) in call.vertex_layouts.iter().zip(&call.vertex_buffers) {
            let (_, _, size) = self.buffer_slice(buf);
            let last = attributes
                .iter()
                .map(|a| a.offset as u64 + vertex_format(a.format).map_or(16, |f| f.size()))
                .max()
                .unwrap_or(0);
            let limit = if size < last {
                0
            } else if layout.stride == 0 {
                continue;
            } else {
                (size - last) / layout.stride as u64 + 1
            };
            if layout.instance {
                instance_limit = instance_limit.min(limit);
            } else {
                vertex_limit = vertex_limit.min(limit);
            }
        }
        if instance_limit < call.instance_count as u64 {
            return false;
        }
        match call.range {
            DrawRange::Vertices { first, count } => first as u64 + count as u64 <= vertex_limit,
            DrawRange::Indexed { first, count, .. } => {
                let Some((buf, format)) = &call.index else {
                    return false;
                };
                let (_, _, size) = self.buffer_slice(buf);
                let isize = match format {
                    IndexFormat::U16 => 2,
                    IndexFormat::U32 => 4,
                };
                (first as u64 + count as u64) * isize <= size
            }
        }
    }

    fn sampled_view_key(&self, source: &TexSource) -> ViewKey {
        match source {
            TexSource::Texture {
                dim,
                base_level,
                mip_count,
                swizzle,
                ..
            } => ViewKey {
                dim: Some(*dim),
                base_level: *base_level,
                levels: *mip_count,
                base_layer: 0,
                swizzle: if self.features.contains(wgpu::Features::TEXTURE_COMPONENT_SWIZZLE) {
                    *swizzle
                } else {
                    IDENTITY_SWIZZLE
                },
            },
            TexSource::Incomplete(dim, _) => ViewKey {
                dim: Some(*dim),
                base_level: 0,
                levels: 1,
                base_layer: 0,
                swizzle: IDENTITY_SWIZZLE,
            },
        }
    }

    fn sampler_for(&mut self, t: &TextureBinding) -> &(wgpu::Sampler, u64) {
        let non_filtering = t.unfilterable || matches!(t.source, TexSource::Incomplete(_, IncompleteKind::Sint | IncompleteKind::Uint));
        self.sampler(t.sampler, non_filtering)
    }

    /// Builds the cache key and resource ids of group `g` of `call` into
    /// `self.bind_groups`, and appends its dynamic offsets to `offsets`.
    fn bind_group_key(&mut self, call: &DrawCall, g: u32, unfilterable: &[(u32, u32)], offsets: &mut Vec<u32>) -> Result<(), &'static str> {
        let mut key = std::mem::take(&mut self.bind_groups.key);
        let mut refs = std::mem::take(&mut self.bind_groups.refs);
        key.clear();
        refs.clear();
        let result = self.fill_bind_group_key(call, g, unfilterable, offsets, &mut key, &mut refs);
        self.bind_groups.key = key;
        self.bind_groups.refs = refs;
        result
    }

    fn fill_bind_group_key(
        &mut self,
        call: &DrawCall,
        g: u32,
        unfilterable: &[(u32, u32)],
        offsets: &mut Vec<u32>,
        key: &mut Vec<u64>,
        refs: &mut Vec<u64>,
    ) -> Result<(), &'static str> {
        let align = self.limits.min_uniform_buffer_offset_alignment as u64;
        key.push(call.program.id);
        key.push(g as u64);
        key.push(unfilterable.len() as u64);
        key.extend(unfilterable.iter().map(|&(a, b)| (a as u64) << 32 | b as u64));
        let chunks = &self.chunks;
        let transient = |t: &Transient, size: u64, dynamic: bool, key: &mut Vec<u64>, refs: &mut Vec<u64>, offsets: &mut Vec<u32>| {
            let chunk = &chunks[t.chunk];
            if t.offset + size > chunk.buffer.size() {
                return Err("uniform data past the end of its buffer");
            }
            key.push(chunk.id);
            key.push(size);
            refs.push(chunk.id);
            if dynamic {
                if t.offset % align != 0 || t.offset > u32::MAX as u64 {
                    return Err("unaligned uniform data");
                }
                offsets.push(t.offset as u32);
            } else {
                key.push(t.offset);
            }
            Ok(())
        };
        let mut texture_ids: SmallVec<(usize, usize), 16> = SmallVec::new();
        let mut sampler_ids: SmallVec<(usize, usize), 16> = SmallVec::new();
        for &(binding, kind, dynamic) in &call.program.groups[g as usize].1 {
            match kind {
                BindingKind::DefaultBlock { size } => {
                    let u = call.uniforms.as_ref().ok_or("missing default uniform block")?;
                    transient(u, size as u64, dynamic, key, refs, offsets)?;
                }
                BindingKind::UniformBlock { index, .. } => {
                    let u = call.uniform_blocks.get(index).ok_or("missing uniform block buffer")?;
                    transient(u, u.size, dynamic, key, refs, offsets)?;
                }
                BindingKind::PointParams => {
                    let u = call.point_params.as_ref().ok_or("missing point parameters")?;
                    transient(u, 32, dynamic, key, refs, offsets)?;
                }
                BindingKind::TfParams => match &call.tf {
                    Some(t) => transient(&t.params, 32, dynamic, key, refs, offsets)?,
                    None => {
                        key.extend([0, 0]);
                        if dynamic {
                            offsets.push(0);
                        } else {
                            key.push(0);
                        }
                    }
                },
                BindingKind::TfBuffer { index } => match call.tf.as_ref().and_then(|t| t.buffers.get(index)) {
                    Some(b) => {
                        key.extend([b.id, b.size]);
                        refs.push(b.id);
                    }
                    None => key.extend([0, 0]),
                },
                BindingKind::Texture => {
                    let t = call
                        .textures
                        .iter()
                        .position(|t| t.texture_slot == (g, binding))
                        .ok_or("unbound texture slot")?;
                    texture_ids.push((key.len(), t));
                    key.extend([0, 0, 0]);
                }
                BindingKind::Sampler => {
                    let t = call
                        .textures
                        .iter()
                        .position(|t| t.sampler_slot == (g, binding))
                        .ok_or("unbound sampler slot")?;
                    sampler_ids.push((key.len(), t));
                    key.push(0);
                }
            }
        }
        for &(at, i) in &texture_ids {
            let t = &call.textures[i];
            let id = match &t.source {
                TexSource::Texture { texture, .. } => {
                    refs.push(texture.id);
                    texture.id
                }
                TexSource::Incomplete(dim, kind) => self.incomplete_texture(*dim, *kind).id,
            };
            let v = self.sampled_view_key(&t.source);
            let dim = match v.dim {
                None => 0,
                Some(TexDim::D2) => 1,
                Some(TexDim::Cube) => 2,
                Some(TexDim::D3) => 3,
                Some(TexDim::D2Array) => 4,
            };
            let swizzle = v.swizzle.iter().enumerate().fold(0u64, |s, (i, c)| s | (*c as u64) << (3 * i));
            key[at] = id;
            key[at + 1] = v.base_level as u64 | (v.levels as u64) << 32;
            key[at + 2] = dim | swizzle << 3 | (v.base_layer as u64) << 32;
        }
        for &(at, i) in &sampler_ids {
            key[at] = self.sampler_for(&call.textures[i]).1;
        }
        Ok(())
    }

    /// Creates group `g` for `call`, recording an internal error on failure.
    fn create_draw_group(&mut self, call: &DrawCall, g: u32, unfilterable: &[(u32, u32)]) -> Option<wgpu::BindGroup> {
        let (layout, kinds) = &call.program.groups[g as usize];
        let layout = if unfilterable.is_empty() {
            layout.clone()
        } else {
            self.layout_variant(call.program, unfilterable).groups[g as usize].clone()
        };
        let mut views = Vec::new();
        let mut samplers = Vec::new();
        for &(binding, kind, _) in kinds {
            match kind {
                BindingKind::Texture => {
                    let t = call.textures.iter().find(|t| t.texture_slot == (g, binding))?;
                    let key = self.sampled_view_key(&t.source);
                    views.push(match &t.source {
                        TexSource::Texture { texture, .. } => texture.view(key),
                        TexSource::Incomplete(dim, kind) => self.incomplete_texture(*dim, *kind).view(key),
                    });
                }
                BindingKind::Sampler => {
                    let t = call.textures.iter().find(|t| t.sampler_slot == (g, binding))?;
                    samplers.push(self.sampler_for(t).0.clone());
                }
                _ => {}
            }
        }
        let (tf_storage, tf_uniform) = self.tf_placeholders();
        let (mut views_left, mut samplers_left) = (views.iter(), samplers.iter());
        let mut entries = Vec::new();
        for &(binding, kind, dynamic) in kinds {
            let transient = |t: &Transient, size: u64| {
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.chunks[t.chunk].buffer,
                    offset: if dynamic { 0 } else { t.offset },
                    size: std::num::NonZeroU64::new(size),
                })
            };
            let resource = match kind {
                BindingKind::DefaultBlock { size } => transient(call.uniforms.as_ref()?, size as u64),
                BindingKind::UniformBlock { index, .. } => {
                    let u = call.uniform_blocks.get(index)?;
                    transient(u, u.size)
                }
                BindingKind::PointParams => transient(call.point_params.as_ref()?, 32),
                BindingKind::TfBuffer { index } => match call.tf.as_ref().and_then(|t| t.buffers.get(index)) {
                    Some(b) => wgpu::BindingResource::Buffer(b.buffer.as_entire_buffer_binding()),
                    None => wgpu::BindingResource::Buffer(tf_storage.as_entire_buffer_binding()),
                },
                BindingKind::TfParams => match &call.tf {
                    Some(t) => transient(&t.params, 32),
                    None => wgpu::BindingResource::Buffer(tf_uniform.as_entire_buffer_binding()),
                },
                BindingKind::Texture => wgpu::BindingResource::TextureView(views_left.next()?),
                BindingKind::Sampler => wgpu::BindingResource::Sampler(samplers_left.next()?),
            };
            entries.push(wgpu::BindGroupEntry { binding, resource });
        }
        let device = &self.dev.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &entries,
        });
        if let Some(err) = block_on(scope.pop()) {
            self.internal_error(format!("bind group creation failed: {err}"));
            return None;
        }
        Some(group)
    }

    /// Bind groups created, cache hits, and groups currently cached.
    pub fn bind_group_stats(&self) -> (u64, u64, usize) {
        (self.bind_groups.created, self.bind_groups.hits, self.bind_groups.len())
    }

    pub fn draw(&mut self, call: &DrawCall) {
        if call.vertex_buffers.len() as u32 > self.limits.max_vertex_buffers {
            return self.internal_error("too many vertex buffers".into());
        }
        if !self.draw_in_bounds(call) {
            return;
        }
        let mut unfilterable = std::mem::take(&mut self.draw_cache.unfilterable);
        unfilterable.clear();
        unfilterable.extend(call.textures.iter().filter(|t| t.unfilterable).flat_map(|t| [t.texture_slot, t.sampler_slot]));
        unfilterable.sort();
        unfilterable.dedup();
        let drawn = self.draw_with(call, &unfilterable);
        self.draw_cache.unfilterable = unfilterable;
        drawn
    }

    fn draw_with(&mut self, call: &DrawCall, unfilterable: &[(u32, u32)]) {
        if self.pipeline(call, unfilterable).is_none() {
            return;
        }

        for t in &call.textures {
            if let TexSource::Texture { texture, .. } = &t.source {
                self.used.insert(texture.id);
            }
        }
        let mut groups = std::mem::take(&mut self.draw_cache.groups);
        let mut offsets = std::mem::take(&mut self.draw_cache.offsets);
        let mut offset_ends = std::mem::take(&mut self.draw_cache.offset_ends);
        groups.clear();
        offsets.clear();
        offset_ends.clear();
        let ok = self.draw_groups(call, unfilterable, &mut groups, &mut offsets, &mut offset_ends);
        if ok {
            self.record_draw(call, &groups, &offsets, &offset_ends);
            let p = &mut self.draw_cache.pass;
            std::mem::swap(&mut p.groups, &mut groups);
            std::mem::swap(&mut p.offsets, &mut offsets);
            std::mem::swap(&mut p.offset_ends, &mut offset_ends);
        }
        self.draw_cache.groups = groups;
        self.draw_cache.offsets = offsets;
        self.draw_cache.offset_ends = offset_ends;
    }

    /// The bind groups of `call` and their dynamic offsets, `offset_ends`
    /// giving the end of each group's offsets.
    fn draw_groups(
        &mut self,
        call: &DrawCall,
        unfilterable: &[(u32, u32)],
        groups: &mut Vec<wgpu::BindGroup>,
        offsets: &mut Vec<u32>,
        offset_ends: &mut Vec<usize>,
    ) -> bool {
        for g in 0..call.program.groups.len() as u32 {
            if let Err(msg) = self.bind_group_key(call, g, unfilterable, offsets) {
                self.internal_error(msg.into());
                return false;
            }
            offset_ends.push(offsets.len());
            let group = match self.bind_groups.get() {
                Some(group) => group,
                None => {
                    let Some(group) = self.create_draw_group(call, g, unfilterable) else {
                        return false;
                    };
                    self.bind_groups.insert(&group);
                    group
                }
            };
            groups.push(group);
        }
        true
    }

    fn record_draw(&mut self, call: &DrawCall, groups: &[wgpu::BindGroup], offsets: &[u32], offset_ends: &[usize]) {

        for b in &call.vertex_buffers {
            if let BufferRef::Gpu(b, _) = b {
                self.used.insert(b.id);
            }
        }
        if let Some((BufferRef::Gpu(b, _), _)) = &call.index {
            self.used.insert(b.id);
        }

        if let Some(tf) = &call.tf {
            // A buffer written as storage must not be used otherwise in the
            // same pass.
            self.end_pass();
            for b in &tf.buffers {
                self.used.insert(b.id);
            }
        }
        self.set_target(&call.target);
        let query = self.prepare_occlusion_draw().filter(|_| !call.raster.discard);
        let max = self.limits.max_texture_dimension_2d as f32;
        let [vx, vy, vw, vh] = call.viewport;
        let vw = vw.clamp(0.0, max);
        let vh = vh.clamp(0.0, max);
        let vx = vx.clamp(-2.0 * max, 2.0 * max - 1.0 - vw);
        let vy = vy.clamp(-2.0 * max, 2.0 * max - 1.0 - vh);
        let [near, far] = call.depth_range;
        let chunks = &self.chunks;
        let pass = self.pass.as_mut().unwrap();
        let (current, state) = (&self.draw_cache.current, &mut self.draw_cache.pass);
        let (key, pipeline) = current.as_ref().unwrap();
        if state.pipeline != Some(*key) {
            pass.set_pipeline(pipeline);
            state.pipeline = Some(*key);
        }
        let mut start = 0;
        for (i, (g, &end)) in groups.iter().zip(offset_ends).enumerate() {
            let group_offsets = &offsets[start..end];
            let bound = state.groups.get(i).is_some_and(|b| b == g) && {
                let bound_start = if i == 0 { 0 } else { state.offset_ends[i - 1] };
                state.offsets[bound_start..state.offset_ends[i]] == *group_offsets
            };
            if !bound {
                pass.set_bind_group(i as u32, g, group_offsets);
            }
            start = end;
        }
        for (i, b) in call.vertex_buffers.iter().enumerate() {
            let id = buffer_id(chunks, b);
            if state.vertex_buffers.get(i).copied().flatten() != Some(id) {
                let (buf, off, size) = slice_of(chunks, b);
                pass.set_vertex_buffer(i as u32, buf.slice(off..off + size));
                while state.vertex_buffers.len() <= i {
                    state.vertex_buffers.push(None);
                }
                state.vertex_buffers[i] = Some(id);
            }
        }
        let viewport = [vx, vy, vw, vh, near.min(far), far.max(near)];
        if state.viewport != Some(viewport) {
            pass.set_viewport(vx, vy, vw, vh, near.min(far), far.max(near));
            state.viewport = Some(viewport);
        }
        if state.scissor != Some(call.scissor) {
            let [sx, sy, sw, sh] = call.scissor;
            pass.set_scissor_rect(sx, sy, sw, sh);
            state.scissor = Some(call.scissor);
        }
        if state.stencil_reference != Some(call.stencil_reference) {
            pass.set_stencil_reference(call.stencil_reference);
            state.stencil_reference = Some(call.stencil_reference);
        }
        if state.blend_constant != Some(call.blend_constant) {
            let [r, g, b, a] = call.blend_constant;
            pass.set_blend_constant(wgpu::Color {
                r: r as f64,
                g: g as f64,
                b: b as f64,
                a: a as f64,
            });
            state.blend_constant = Some(call.blend_constant);
        }
        if let Some(q) = query {
            pass.begin_occlusion_query(q);
        }
        match call.range {
            DrawRange::Vertices { first, count } => {
                pass.draw(first..first + count, call.first_instance..call.first_instance + call.instance_count)
            }
            DrawRange::Indexed {
                first,
                count,
                base_vertex,
            } => {
                let (b, format) = call.index.as_ref().unwrap();
                let (id, off, size) = buffer_id(chunks, b);
                if state.index != Some((id, off, size, *format)) {
                    let (buf, off, size) = slice_of(chunks, b);
                    pass.set_index_buffer(
                        buf.slice(off..off + size),
                        match format {
                            IndexFormat::U16 => wgpu::IndexFormat::Uint16,
                            IndexFormat::U32 => wgpu::IndexFormat::Uint32,
                        },
                    );
                    state.index = Some((id, off, size, *format));
                }
                pass.draw_indexed(first..first + count, base_vertex, 0..call.instance_count);
            }
        }
        if query.is_some() {
            pass.end_occlusion_query();
        }
        self.batch_draws += 1;
        if call.tf.is_some() {
            self.end_pass();
        }
    }

    pub(super) fn clear_by_draw(&mut self, target: &Target, ops: &ClearOps, partial: &PartialClear) {
        let colors: Vec<Option<(StorageFormat, [bool; 4])>> = target
            .colors
            .iter()
            .enumerate()
            .map(|(i, c)| {
                c.map(|a| {
                    let mut mask = if partial.colors.get(i).copied().flatten().is_some() {
                        ops.color_mask
                    } else {
                        [false; 4]
                    };
                    if a.alpha_masked {
                        mask[3] = false;
                    }
                    (a.texture.format, mask)
                })
            })
            .collect();
        let ds_format = target.depth_stencil_format();
        let key = ClearKey {
            colors,
            depth_stencil: ds_format,
            depth_write: partial.depth.is_some() && ds_format.is_some_and(|f| f.has_depth()),
            stencil_write_mask: if partial.stencil.is_some() && ds_format.is_some_and(|f| f.has_stencil()) {
                ops.stencil_write_mask & 0xff
            } else {
                0
            },
            samples: target.samples,
        };
        let c = partial.colors.iter().flatten().next().copied().unwrap_or_default();
        let mut data = [0u8; 64];
        for (i, v) in c.iter().enumerate() {
            data[i * 4..i * 4 + 4].copy_from_slice(&(*v as f32).to_ne_bytes());
            data[32 + i * 4..36 + i * 4].copy_from_slice(&(*v as i64 as i32).to_ne_bytes());
            data[48 + i * 4..52 + i * 4].copy_from_slice(&(*v as i64 as u32).to_ne_bytes());
        }
        data[16..20].copy_from_slice(&partial.depth.unwrap_or(0.0).to_ne_bytes());
        let uniforms = self.transient(&data, self.limits.min_uniform_buffer_offset_alignment as u64);
        let device = self.dev.device.clone();
        let internal = self.internal();
        let pipeline = match internal.clear.get(&key) {
            Some(p) => p.clone(),
            None => {
                let targets: Vec<_> = key
                    .colors
                    .iter()
                    .map(|c| {
                        c.map(|(f, m)| wgpu::ColorTargetState {
                            format: wgpu_format(f),
                            blend: None,
                            write_mask: write_mask(m),
                        })
                    })
                    .collect();
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("gl-wgpu clear"),
                    source: wgpu::ShaderSource::Wgsl(clear_wgsl(&key).into()),
                });
                let p = clear_pipeline(&device, &module, &internal.clear_pipeline_layout, &targets, &key);
                internal.clear.insert(key, p.clone());
                p
            }
        };
        let layout = internal.clear_layout.clone();
        let chunk_id = self.chunks[uniforms.chunk].id;
        self.bind_groups.begin();
        self.bind_groups.key.extend([0, chunk_id]);
        self.bind_groups.refs.push(chunk_id);
        let group = match self.bind_groups.get() {
            Some(group) => group,
            None => {
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.chunks[uniforms.chunk].buffer,
                            offset: 0,
                            size: std::num::NonZeroU64::new(64),
                        }),
                    }],
                });
                self.bind_groups.insert(&group);
                group
            }
        };
        self.set_target(target);
        self.ensure_pass();
        self.draw_cache.new_pass();
        let pass = self.pass.as_mut().unwrap();
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[uniforms.offset as u32]);
        pass.set_viewport(0.0, 0.0, target.width as f32, target.height as f32, 0.0, 1.0);
        let [x, y, w, h] = ops.scissor;
        pass.set_scissor_rect(x, y, w, h);
        pass.set_stencil_reference(partial.stencil.unwrap_or(0));
        pass.draw(0..3, 0..1);
    }

    fn depth_pipeline(&mut self, format: StorageFormat, from_depth: bool) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout) {
        let device = self.dev.device.clone();
        let internal = self.internal();
        let i = from_depth as usize;
        let layout = internal.depth_layouts[i].clone();
        let pipeline = internal
            .depth
            .entry((format, from_depth))
            .or_insert_with(|| {
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("gl-wgpu depth write"),
                    source: wgpu::ShaderSource::Wgsl(if from_depth { DEPTH_COPY_WGSL } else { DEPTH_WGSL }.into()),
                });
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("gl-wgpu depth write"),
                    layout: Some(&internal.depth_pipeline_layouts[i]),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("full_vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: Default::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu_format(format),
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Always),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("depth_fs"),
                        compilation_options: Default::default(),
                        targets: &[],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            })
            .clone();
        (pipeline, layout)
    }

    /// Draws `src` (2D views per layer) into the depth aspect of `dst`.
    #[allow(clippy::too_many_arguments)]
    fn depth_draw(
        &mut self,
        dst: &GpuTexture,
        level: u32,
        origin: (u32, u32, u32),
        size: (u32, u32, u32),
        sources: &[wgpu::TextureView],
        src_origin: (u32, u32),
        from_depth: bool,
    ) {
        self.settle();
        let (pipeline, layout) = self.depth_pipeline(dst.format, from_depth);
        let offset: [i32; 4] = [src_origin.0 as i32 - origin.0 as i32, src_origin.1 as i32 - origin.1 as i32, 0, 0];
        let bytes: Vec<u8> = offset.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let uniforms = self.transient(&bytes, self.limits.min_uniform_buffer_offset_alignment as u64);
        let buffer = self.chunks[uniforms.chunk].buffer.clone();
        self.used.insert(dst.id);
        for (z, src) in sources.iter().enumerate().take(size.2 as usize) {
            let group = self.dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &buffer,
                            offset: uniforms.offset,
                            size: std::num::NonZeroU64::new(16),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                ],
            });
            let (view, _) = dst.attachment_view(level, origin.2 + z as u32);
            let keep_depth = wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            };
            let keep_stencil = wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            };
            let mut pass = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view,
                    depth_ops: Some(keep_depth),
                    stencil_ops: dst.format.has_stencil().then_some(keep_stencil),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.set_scissor_rect(origin.0, origin.1, size.0, size.1);
            pass.draw(0..3, 0..1);
        }
    }

    /// Writes depth values (one f32 per texel) to formats whose depth
    /// aspect cannot be a copy destination.
    pub(super) fn write_depth_by_draw(
        &mut self,
        dst: &GpuTexture,
        level: u32,
        origin: (u32, u32, u32),
        size: (u32, u32, u32),
        depth: &[f32],
    ) {
        let staging = self.create_texture_ext(StorageFormat::R32Float, size.0, size.1, size.2, 1, false, 1);
        let bytes: Vec<u8> = depth.iter().flat_map(|d| d.to_le_bytes()).collect();
        self.queue_write(&staging, 0, (0, 0, 0), size, wgpu::TextureAspect::All, 4, &bytes);
        let views: Vec<_> = (0..size.2).map(|z| staging.layer_view(0, z)).collect();
        self.depth_draw(dst, level, origin, size, &views, (0, 0), false);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_depth_by_draw(
        &mut self,
        src: &GpuTexture,
        src_level: u32,
        src_origin: (u32, u32, u32),
        dst: &GpuTexture,
        dst_level: u32,
        dst_origin: (u32, u32, u32),
        size: (u32, u32, u32),
    ) {
        self.used.insert(src.id);
        let views: Vec<_> = (0..size.2).map(|z| src.layer_view(src_level, src_origin.2 + z)).collect();
        self.depth_draw(dst, dst_level, dst_origin, size, &views, (src_origin.0, src_origin.1), true);
    }

    /// Fills levels `base + 1..levels` of `layer` from level `base` by
    /// linear downsampling. 3D textures downsample all slices.
    pub fn generate_mipmaps(&mut self, texture: &GpuTexture, layer: u32, base: u32, levels: u32) {
        self.release_texture(texture.id);
        self.settle();
        let pipeline = self.blit_pipeline(if texture.d3 { "blit3d" } else { "blit_vs" }, texture.format);
        let (layout, sampler) = {
            let i = self.internal.as_ref().unwrap();
            (if texture.d3 { i.blit3d_layout.clone() } else { i.blit_layout.clone() }, i.linear.clone())
        };
        for level in base + 1..levels.min(texture.levels) {
            if texture.d3 {
                let src = texture.layer_view(level - 1, 0);
                let depth = texture.level_extent(level).2;
                for z in 0..depth {
                    let w = [(z as f32 + 0.5) / depth as f32, 0.0, 0.0, 0.0];
                    let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_ne_bytes()).collect();
                    let u = self.transient(&bytes, self.limits.min_uniform_buffer_offset_alignment as u64);
                    let buffer = self.chunks[u.chunk].buffer.clone();
                    let group = self.dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&src),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &buffer,
                                    offset: u.offset,
                                    size: std::num::NonZeroU64::new(16),
                                }),
                            },
                        ],
                    });
                    let dst = texture.attachment_view(level, z);
                    self.blit_pass(&pipeline, &group, &dst);
                }
            } else {
                let src = texture.layer_view(level - 1, layer);
                let dst = texture.attachment_view(level, layer);
                let group = self.blit_group(&layout, &sampler, &src);
                self.blit_pass(&pipeline, &group, &dst);
            }
        }
        self.used.insert(texture.id);
    }

    /// Copies level 0 of `src` to `dst` upside down.
    pub fn blit_flipped(&mut self, src: &GpuTexture, dst: &GpuTexture) {
        self.settle();
        let pipeline = self.blit_pipeline("blit_flip_vs", dst.format);
        let (layout, sampler) = {
            let i = self.internal.as_ref().unwrap();
            (i.blit_layout.clone(), i.linear.clone())
        };
        let s = src.layer_view(0, 0);
        let d = dst.attachment_view(0, 0);
        let group = self.blit_group(&layout, &sampler, &s);
        self.blit_pass(&pipeline, &group, &d);
        self.used.insert(src.id);
        self.used.insert(dst.id);
    }

    fn blit_pipeline(&mut self, vs: &'static str, format: StorageFormat) -> wgpu::RenderPipeline {
        let device = self.dev.device.clone();
        let internal = self.internal();
        internal
            .blit
            .entry((vs, format))
            .or_insert_with(|| {
                let three_d = vs == "blit3d";
                let module3d;
                let (module, layout, vs, fs) = if three_d {
                    module3d = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("gl-wgpu blit3d"),
                        source: wgpu::ShaderSource::Wgsl(BLIT3D_WGSL.into()),
                    });
                    (&module3d, &internal.blit3d_pipeline_layout, "blit_vs", "blit3d_fs")
                } else {
                    (&internal.module, &internal.blit_pipeline_layout, vs, "blit_fs")
                };
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("gl-wgpu blit"),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module,
                        entry_point: Some(vs),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module,
                        entry_point: Some(fs),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu_format(format),
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            })
            .clone()
    }

    fn blit_group(&self, layout: &wgpu::BindGroupLayout, sampler: &wgpu::Sampler, src: &wgpu::TextureView) -> wgpu::BindGroup {
        self.dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        })
    }

    fn blit_pass(&mut self, pipeline: &wgpu::RenderPipeline, group: &wgpu::BindGroup, dst: &(wgpu::TextureView, Option<u32>)) {
        let mut pass = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &dst.0,
                depth_slice: dst.1,
                resolve_target: None,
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
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn clear_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    targets: &[Option<wgpu::ColorTargetState>],
    key: &ClearKey,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("gl-wgpu clear"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("clear_vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: key.depth_stencil.map(|f| wgpu::DepthStencilState {
            format: wgpu_format(f),
            depth_write_enabled: Some(key.depth_write),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: if f.has_stencil() {
                let face = wgpu::StencilFaceState {
                    compare: wgpu::CompareFunction::Always,
                    fail_op: wgpu::StencilOperation::Keep,
                    depth_fail_op: wgpu::StencilOperation::Keep,
                    pass_op: wgpu::StencilOperation::Replace,
                };
                wgpu::StencilState {
                    front: face,
                    back: face,
                    read_mask: 0xff,
                    write_mask: key.stencil_write_mask,
                }
            } else {
                Default::default()
            },
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: key.samples,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("clear_fs"),
            compilation_options: Default::default(),
            targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}
