use std::collections::BTreeMap;

use gl_wgpu_glsl::{LinkedProgram, SamplerDim, ScalarKind, StageMask, UniformStorage};

use super::{block_on, Gpu};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BindingKind {
    DefaultBlock { size: u32 },
    UniformBlock { index: usize, size: u32 },
    Texture,
    Sampler,
    PointParams,
    TfBuffer { index: usize },
    TfParams,
}

/// wgpu objects for a linked program.
pub(crate) struct GpuProgram {
    pub id: u64,
    pub vertex: wgpu::ShaderModule,
    pub fragment: wgpu::ShaderModule,
    pub vertex_entry: String,
    pub fragment_entry: String,
    /// The point-sprite vertex entry point.
    pub point_entry: Option<String>,
    /// The capturing vertex entry point, when the device can run it.
    pub tf_entry: Option<String>,
    pub layout: wgpu::PipelineLayout,
    /// Per group: the layout and, per binding, its kind and whether it is a
    /// uniform buffer with a dynamic offset.
    pub groups: Vec<(wgpu::BindGroupLayout, Vec<(u32, BindingKind, bool)>)>,
    /// The layout entries of `groups`, for layout variants.
    pub group_entries: Vec<Vec<wgpu::BindGroupLayoutEntry>>,
    /// Fragment output locations the shader writes, with their scalar kind.
    pub outputs: Vec<(u32, ScalarKind)>,
    /// The vertex module declares the depth sign override.
    pub has_depth_sign: bool,
}

fn visibility(stages: StageMask) -> wgpu::ShaderStages {
    let mut v = wgpu::ShaderStages::empty();
    if stages.contains(gl_wgpu_glsl::Stage::Vertex) {
        v |= wgpu::ShaderStages::VERTEX;
    }
    if stages.contains(gl_wgpu_glsl::Stage::Fragment) {
        v |= wgpu::ShaderStages::FRAGMENT;
    }
    v
}

impl Gpu {
    /// Creates shader modules and layouts. Fails with a message if wgpu
    /// rejects the frontend's output, which is reported as a link failure.
    pub fn create_program(&mut self, linked: &LinkedProgram) -> Result<GpuProgram, String> {
        let mut groups: BTreeMap<u32, BTreeMap<u32, (wgpu::BindGroupLayoutEntry, BindingKind)>> =
            BTreeMap::new();
        let mut add = |group: u32, binding: u32, stages: StageMask, ty: wgpu::BindingType, kind| {
            let entry = groups.entry(group).or_default().entry(binding).or_insert((
                wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::empty(),
                    ty,
                    count: None,
                },
                kind,
            ));
            entry.0.visibility |= visibility(stages);
        };
        if let Some(block) = &linked.default_block {
            let size = block.size.max(16).next_multiple_of(16);
            add(
                block.binding.group,
                block.binding.binding,
                block.stages,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                BindingKind::DefaultBlock { size },
            );
        }
        for (index, block) in linked.uniform_blocks.iter().enumerate() {
            add(
                block.binding.group,
                block.binding.binding,
                block.stages,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                BindingKind::UniformBlock {
                    index,
                    size: block.data_size,
                },
            );
        }
        for uniform in &linked.uniforms {
            let UniformStorage::Sampler { slots } = &uniform.storage else {
                continue;
            };
            let Some(info) = uniform.ty.sampler_info() else {
                continue;
            };
            let integer = matches!(info.kind, ScalarKind::Int | ScalarKind::Uint) && !info.shadow;
            let view_dimension = match info.dim {
                SamplerDim::D2 => wgpu::TextureViewDimension::D2,
                SamplerDim::D3 => wgpu::TextureViewDimension::D3,
                // Integer cube maps are sampled as the array of their faces.
                SamplerDim::Cube if integer => wgpu::TextureViewDimension::D2Array,
                SamplerDim::Cube => wgpu::TextureViewDimension::Cube,
                SamplerDim::D2Array => wgpu::TextureViewDimension::D2Array,
            };
            let (sample_type, sampler_type) = match (info.kind, info.shadow) {
                (_, true) => (
                    wgpu::TextureSampleType::Depth,
                    wgpu::SamplerBindingType::Comparison,
                ),
                (ScalarKind::Int, _) => (
                    wgpu::TextureSampleType::Sint,
                    wgpu::SamplerBindingType::NonFiltering,
                ),
                (ScalarKind::Uint, _) => (
                    wgpu::TextureSampleType::Uint,
                    wgpu::SamplerBindingType::NonFiltering,
                ),
                _ => (
                    wgpu::TextureSampleType::Float { filterable: true },
                    wgpu::SamplerBindingType::Filtering,
                ),
            };
            for slot in slots {
                add(
                    slot.texture.group,
                    slot.texture.binding,
                    uniform.stages,
                    wgpu::BindingType::Texture {
                        sample_type,
                        view_dimension,
                        multisampled: false,
                    },
                    BindingKind::Texture,
                );
                add(
                    slot.sampler.group,
                    slot.sampler.binding,
                    uniform.stages,
                    wgpu::BindingType::Sampler(sampler_type),
                    BindingKind::Sampler,
                );
            }
        }
 
        if let Some(p) = &linked.point {
            add(
                p.params.group,
                p.params.binding,
                StageMask::VERTEX,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                BindingKind::PointParams,
            );
        }
        let tf = linked
            .transform_feedback
            .as_ref()
            .filter(|_| self.features.contains(wgpu::Features::VERTEX_WRITABLE_STORAGE));
        if let Some(tf) = tf {
            for (index, b) in tf.buffers.iter().enumerate() {
                add(
                    b.binding.group,
                    b.binding.binding,
                    StageMask::VERTEX,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    BindingKind::TfBuffer { index },
                );
            }
            add(
                tf.params.group,
                tf.params.binding,
                StageMask::VERTEX,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                BindingKind::TfParams,
            );
        }

        // Per-draw uniform data lives in the transient arena at a different
        // offset for every draw; dynamic offsets keep the bind group the same.
        let mut dynamic_left = self.limits.max_dynamic_uniform_buffers_per_pipeline_layout;
        for (entry, _) in groups.values_mut().flat_map(|g| g.values_mut()) {
            if let wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset,
                ..
            } = &mut entry.ty
            {
                if dynamic_left > 0 {
                    *has_dynamic_offset = true;
                    dynamic_left -= 1;
                }
            }
        }

        let device = self.dev.device.clone();
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let vertex = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gl vertex"),
            source: super::shader_source(linked.vertex.clone()),
        });
        let fragment = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gl fragment"),
            source: super::shader_source(linked.fragment.clone()),
        });
        let group_count = groups.keys().next_back().map_or(0, |g| g + 1);
        if group_count > self.limits.max_bind_groups {
            drop(scope);
            return Err(format!(
                "program needs {group_count} bind groups; the device has {}",
                self.limits.max_bind_groups
            ));
        }
        let mut out_groups = Vec::new();
        let mut group_entries = Vec::new();
        for g in 0..group_count {
            let entries = groups.remove(&g).unwrap_or_default();
            let layout_entries: Vec<_> = entries.values().map(|(e, _)| *e).collect();
            group_entries.push(layout_entries.clone());
            let kinds = entries
                .iter()
                .map(|(b, (e, k))| {
                    let dynamic = matches!(e.ty, wgpu::BindingType::Buffer { has_dynamic_offset: true, .. });
                    (*b, *k, dynamic)
                })
                .collect();
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &layout_entries,
            });
            out_groups.push((layout, kinds));
        }
        let layout_refs: Vec<_> = out_groups.iter().map(|(l, _)| Some(l)).collect();
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &layout_refs,
            immediate_size: 0,
        });
        if let Some(err) = block_on(scope.pop()) {
            return Err(format!("wgpu rejected the program: {err}"));
        }
        let mut outputs: Vec<(u32, ScalarKind)> = linked
            .fragment_outputs
            .iter()
            .flat_map(|o| {
                let kind = o.ty.scalar_kind().unwrap_or(ScalarKind::Float);
                (o.location..o.location + o.array_size.max(1)).map(move |l| (l, kind))
            })
            .collect();
        outputs.sort_by_key(|o| o.0);
        Ok(GpuProgram {
            id: self.alloc_id(),
            vertex,
            fragment,
            vertex_entry: linked.vertex_entry.clone(),
            fragment_entry: linked.fragment_entry.clone(),
            point_entry: linked.point.as_ref().map(|p| p.vertex_entry.clone()),
            tf_entry: tf.map(|t| t.vertex_entry.clone()),
            layout,
            groups: out_groups,
            group_entries,
            outputs,
            has_depth_sign: linked
                .vertex
                .overrides
                .iter()
                .any(|(_, o)| o.name.as_deref() == Some(gl_wgpu_glsl::DEPTH_SIGN_CONSTANT)),
        })
    }
}
