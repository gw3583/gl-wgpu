use crate::hash::FxHashMap;

use super::{wgpu_format, GpuTexture, Gpu};
use crate::format::StorageFormat;

const DS_BLIT_WGSL: &str = r#"
struct Params { src: vec4<f32>, dst: vec4<f32>, bit: vec4<u32> }
@group(0) @binding(0) var<uniform> p: Params;

fn corner(i: u32) -> vec2<f32> {
    return vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
}
@vertex fn full_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(corner(i), 0.0, 1.0);
}
fn src_coord(pos: vec2<f32>, size: vec2<u32>) -> vec2<i32> {
    let t = (pos - p.dst.xy) / (p.dst.zw - p.dst.xy);
    let s = floor(p.src.xy + t * (p.src.zw - p.src.xy));
    if any(s < vec2<f32>(0.0)) || any(s >= vec2<f32>(size)) {
        discard;
    }
    return vec2<i32>(s);
}
"#;

const DEPTH_FS: &str = r#"
@group(0) @binding(1) var src: texture_depth_2d;
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    return textureLoad(src, src_coord(pos.xy, textureDimensions(src)), 0);
}
"#;

const DEPTH_MS_FS: &str = r#"
@group(0) @binding(1) var src: texture_depth_multisampled_2d;
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    return textureLoad(src, src_coord(pos.xy, textureDimensions(src)), 0);
}
"#;

const STENCIL_FS: &str = r#"
@group(0) @binding(1) var src: texture_2d<u32>;
@fragment fn fs(@builtin(position) pos: vec4<f32>) {
    let s = textureLoad(src, src_coord(pos.xy, textureDimensions(src)), 0).r;
    if p.bit.y == 0u && ((s >> p.bit.x) & 1u) == 0u {
        discard;
    }
}
"#;

const STENCIL_MS_FS: &str = r#"
@group(0) @binding(1) var src: texture_multisampled_2d<u32>;
@fragment fn fs(@builtin(position) pos: vec4<f32>) {
    let s = textureLoad(src, src_coord(pos.xy, textureDimensions(src)), 0).r;
    if p.bit.y == 0u && ((s >> p.bit.x) & 1u) == 0u {
        discard;
    }
}
"#;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    dst: StorageFormat,
    stencil: bool,
    multisampled: bool,
    /// Stencil write mask (stencil pipelines only).
    write_mask: u32,
}

#[derive(Default)]
pub(super) struct DsBlitPipelines {
    layouts: FxHashMap<(bool, bool), (wgpu::BindGroupLayout, wgpu::PipelineLayout, wgpu::ShaderModule)>,
    pipelines: FxHashMap<Key, wgpu::RenderPipeline>,
}

/// One depth/stencil blit: rectangles in GL window coordinates, unordered
/// (a reversed pair flips), and the destination scissor.
pub struct DsBlit {
    pub src_rect: [f32; 4],
    pub dst_rect: [f32; 4],
    pub scissor: [u32; 4],
    pub depth: bool,
    pub stencil: bool,
}

impl Gpu {
    fn ds_blit_layout(&mut self, stencil: bool, multisampled: bool) -> (wgpu::BindGroupLayout, wgpu::PipelineLayout, wgpu::ShaderModule) {
        let device = self.dev.device.clone();
        self.ds_blit
            .layouts
            .entry((stencil, multisampled))
            .or_insert_with(|| {
                let sample_type = if stencil { wgpu::TextureSampleType::Uint } else { wgpu::TextureSampleType::Depth };
                let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled,
                            },
                            count: None,
                        },
                    ],
                });
                let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[Some(&layout)],
                    immediate_size: 0,
                });
                let fs = match (stencil, multisampled) {
                    (false, false) => DEPTH_FS,
                    (false, true) => DEPTH_MS_FS,
                    (true, false) => STENCIL_FS,
                    (true, true) => STENCIL_MS_FS,
                };
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("gl-wgpu depth/stencil blit"),
                    source: wgpu::ShaderSource::Wgsl(format!("{DS_BLIT_WGSL}{fs}").into()),
                });
                (layout, pipeline_layout, module)
            })
            .clone()
    }

    fn ds_blit_pipeline(&mut self, key: Key) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout) {
        let (layout, pipeline_layout, module) = self.ds_blit_layout(key.stencil, key.multisampled);
        let device = self.dev.device.clone();
        let pipeline = self
            .ds_blit
            .pipelines
            .entry(key)
            .or_insert_with(|| {
                let face = wgpu::StencilFaceState {
                    compare: wgpu::CompareFunction::Always,
                    fail_op: wgpu::StencilOperation::Keep,
                    depth_fail_op: wgpu::StencilOperation::Keep,
                    pass_op: wgpu::StencilOperation::Replace,
                };
                let stencil = if key.stencil {
                    wgpu::StencilState {
                        front: face,
                        back: face,
                        read_mask: 0xff,
                        write_mask: key.write_mask,
                    }
                } else {
                    Default::default()
                };
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("gl-wgpu depth/stencil blit"),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("full_vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: Default::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu_format(key.dst),
                        depth_write_enabled: Some(!key.stencil && key.dst.has_depth()),
                        depth_compare: Some(wgpu::CompareFunction::Always),
                        stencil,
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs"),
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

    /// Writes stencil values (one byte per texel) by drawing, for regions
    /// that are not a whole subresource (which wgpu cannot copy).
    pub(super) fn write_stencil_by_draw(&mut self, dst: &GpuTexture, level: u32, origin: (u32, u32, u32), size: (u32, u32, u32), stencil: &[u8]) {
        let staging = self.create_texture_ext(StorageFormat::R8Uint, size.0, size.1, size.2, 1, false, 1);
        self.queue_write(&staging, 0, (0, 0, 0), size, wgpu::TextureAspect::All, 1, stencil);
        let (x, y) = (origin.0 as f32, origin.1 as f32);
        for z in 0..size.2 {
            let blit = DsBlit {
                src_rect: [0.0, 0.0, size.0 as f32, size.1 as f32],
                dst_rect: [x, y, x + size.0 as f32, y + size.1 as f32],
                scissor: [origin.0, origin.1, size.0, size.1],
                depth: false,
                stencil: true,
            };
            self.blit_depth_stencil(&staging, 0, z, dst, level, origin.2 + z, &blit);
        }
    }

    /// Blits depth and/or stencil from `src` into `dst` with nearest
    /// filtering, scaling and flipping as the rectangles say. Multisampled
    /// sources contribute sample 0. Stencil is written one bit per draw,
    /// since a fragment shader cannot output stencil.
    #[allow(clippy::too_many_arguments)]
    pub fn blit_depth_stencil(
        &mut self,
        src: &GpuTexture,
        src_level: u32,
        src_layer: u32,
        dst: &GpuTexture,
        dst_level: u32,
        dst_layer: u32,
        blit: &DsBlit,
    ) {
        let [sx, sy, sw, sh] = blit.scissor;
        if sw == 0 || sh == 0 || dst.samples > 1 {
            return;
        }
        self.settle();
        self.used.insert(src.id);
        self.used.insert(dst.id);
        let multisampled = src.samples > 1;
        let src_view = |aspect: wgpu::TextureAspect| {
            src.texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                aspect,
                base_mip_level: src_level,
                mip_level_count: Some(1),
                base_array_layer: src_layer,
                array_layer_count: Some(1),
                ..Default::default()
            })
        };
        let mut draws: Vec<(Key, wgpu::TextureView, u32, [u32; 2])> = Vec::new();
        if blit.depth && src.format.has_depth() && dst.format.has_depth() {
            let key = Key { dst: dst.format, stencil: false, multisampled, write_mask: 0 };
            draws.push((key, src_view(wgpu::TextureAspect::DepthOnly), 0, [0, 0]));
        }
        let stencil_source = src.format.has_stencil() || src.format == StorageFormat::R8Uint;
        if blit.stencil && stencil_source && dst.format.has_stencil() {
            let aspect = if src.format.has_stencil() { wgpu::TextureAspect::StencilOnly } else { wgpu::TextureAspect::All };
            let view = src_view(aspect);
            let key = Key { dst: dst.format, stencil: true, multisampled, write_mask: 0xff };
            draws.push((key, view.clone(), 0, [0, 1]));
            for bit in 0..8 {
                let key = Key { write_mask: 1 << bit, ..key };
                draws.push((key, view.clone(), 0xff, [bit, 0]));
            }
        }
        let (dst_view, _) = dst.attachment_view(dst_level, dst_layer);
        let align = self.limits.min_uniform_buffer_offset_alignment as u64;
        let mut prepared = Vec::new();
        for (key, view, reference, bit) in draws {
            let (pipeline, layout) = self.ds_blit_pipeline(key);
            let mut bytes = Vec::with_capacity(48);
            for v in blit.src_rect.iter().chain(&blit.dst_rect) {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
            for v in [bit[0], bit[1], 0, 0] {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
            let u = self.transient(&bytes, align);
            let group = self.dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.chunks[u.chunk].buffer,
                            offset: u.offset,
                            size: std::num::NonZeroU64::new(48),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                ],
            });
            prepared.push((pipeline, group, reference));
        }
        if prepared.is_empty() {
            return;
        }
        let keep_depth = wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store };
        let keep_stencil = wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store };
        let mut pass = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &dst_view,
                depth_ops: dst.format.has_depth().then_some(keep_depth),
                stencil_ops: dst.format.has_stencil().then_some(keep_stencil),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_scissor_rect(sx, sy, sw, sh);
        for (pipeline, group, reference) in &prepared {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.set_stencil_reference(*reference);
            pass.draw(0..3, 0..1);
        }
    }
}
