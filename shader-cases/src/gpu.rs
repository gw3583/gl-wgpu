//! Draws a `LinkedProgram` with wgpu directly, the way the dEQP shader-library
//! runner draws through GL: one full-viewport quad into an RGBA8 target that is
//! read back.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gl_wgpu_glsl::{LinkedProgram, SamplerDim, ScalarKind, StageMask, UniformStorage};

/// `min(canvas, VIEWPORT)` in the reference: the canvas is 200x100 and the
/// viewport limit 128x128.
pub const WIDTH: u32 = 128;
pub const HEIGHT: u32 = 100;
pub const CLEAR_COLOR: [f64; 4] = [0.125, 0.25, 0.5, 1.0];

/// A [`Gpu`] created on first use.
pub struct LazyGpu {
    filter: Option<String>,
    cell: std::sync::OnceLock<Result<Gpu, String>>,
}

impl LazyGpu {
    pub fn new(filter: Option<String>) -> LazyGpu {
        LazyGpu {
            filter,
            cell: std::sync::OnceLock::new(),
        }
    }

    pub fn get(&self) -> Result<&Gpu, &str> {
        self.cell
            .get_or_init(|| Gpu::new(self.filter.as_deref()))
            .as_ref()
            .map_err(|e| e.as_str())
    }

    pub fn initialized(&self) -> Option<&Result<Gpu, String>> {
        self.cell.get()
    }
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    uncaptured: Arc<Mutex<Vec<String>>>,
    lost: Arc<AtomicBool>,
}

fn instance() -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN.with_env();
    desc.flags = wgpu::InstanceFlags::empty().with_env();
    wgpu::Instance::new(desc)
}

pub fn adapters() -> Vec<wgpu::AdapterInfo> {
    pollster::block_on(instance().enumerate_adapters(wgpu::Backends::all()))
        .iter()
        .map(|a| a.get_info())
        .collect()
}

pub fn describe(info: &wgpu::AdapterInfo) -> String {
    format!(
        "{} ({:?}, {:?}, driver {} {})",
        info.name, info.device_type, info.backend, info.driver, info.driver_info
    )
}

fn type_rank(t: wgpu::DeviceType) -> u32 {
    match t {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Cpu => 3,
        wgpu::DeviceType::Other => 4,
    }
}

/// A `wgpu::Error` with its source chain, on one line.
pub fn format_error(e: &(dyn std::error::Error + 'static)) -> String {
    let mut s = e.to_string();
    let mut source = e.source();
    while let Some(inner) = source {
        let text = inner.to_string();
        if !s.contains(&text) {
            s += ": ";
            s += &text;
        }
        source = inner.source();
    }
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexInput {
    pub location: u32,
    pub kind: ScalarKind,
    pub components: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FragmentOutput {
    pub location: u32,
    pub kind: ScalarKind,
}

fn io_type(module: &naga::Module, ty: naga::Handle<naga::Type>) -> Option<(ScalarKind, u32)> {
    let (scalar, n) = match module.types[ty].inner {
        naga::TypeInner::Scalar(s) => (s, 1),
        naga::TypeInner::Vector { size, scalar } => (scalar, size as u32),
        _ => return None,
    };
    let kind = match scalar.kind {
        naga::ScalarKind::Float => ScalarKind::Float,
        naga::ScalarKind::Sint => ScalarKind::Int,
        naga::ScalarKind::Uint => ScalarKind::Uint,
        _ => return None,
    };
    Some((kind, n))
}

fn located(
    module: &naga::Module,
    binding: Option<&naga::Binding>,
    ty: naga::Handle<naga::Type>,
    out: &mut Vec<(u32, naga::Handle<naga::Type>)>,
) {
    match binding {
        Some(naga::Binding::Location { location, .. }) => out.push((*location, ty)),
        Some(naga::Binding::BuiltIn(_)) => {}
        None => {
            if let naga::TypeInner::Struct { members, .. } = &module.types[ty].inner {
                for m in members {
                    located(module, m.binding.as_ref(), m.ty, out);
                }
            }
        }
    }
}

fn entry_point<'a>(
    module: &'a naga::Module,
    name: &str,
    stage: naga::ShaderStage,
) -> Result<&'a naga::EntryPoint, String> {
    module
        .entry_points
        .iter()
        .find(|e| e.name == name && e.stage == stage)
        .ok_or_else(|| format!("module has no {stage:?} entry point named {name:?}"))
}

/// The `@location` inputs of the vertex entry point.
pub fn vertex_inputs(p: &LinkedProgram) -> Result<Vec<VertexInput>, String> {
    let ep = entry_point(&p.vertex, &p.vertex_entry, naga::ShaderStage::Vertex)?;
    let mut locs = Vec::new();
    for arg in &ep.function.arguments {
        located(&p.vertex, arg.binding.as_ref(), arg.ty, &mut locs);
    }
    let mut out = Vec::new();
    for (location, ty) in locs {
        let (kind, components) = io_type(&p.vertex, ty)
            .ok_or_else(|| format!("vertex input @location({location}) has an unsupported type"))?;
        out.push(VertexInput {
            location,
            kind,
            components,
        });
    }
    out.sort_by_key(|i| i.location);
    Ok(out)
}

/// The `@location` outputs of the fragment entry point.
pub fn fragment_outputs(p: &LinkedProgram) -> Result<Vec<FragmentOutput>, String> {
    let ep = entry_point(&p.fragment, &p.fragment_entry, naga::ShaderStage::Fragment)?;
    let mut locs = Vec::new();
    if let Some(r) = &ep.function.result {
        located(&p.fragment, r.binding.as_ref(), r.ty, &mut locs);
    }
    let mut out = Vec::new();
    for (location, ty) in locs {
        let (kind, _) = io_type(&p.fragment, ty).ok_or_else(|| {
            format!("fragment output @location({location}) has an unsupported type")
        })?;
        out.push(FragmentOutput { location, kind });
    }
    out.sort_by_key(|o| o.location);
    Ok(out)
}

fn visibility(stages: StageMask) -> wgpu::ShaderStages {
    let mut v = wgpu::ShaderStages::empty();
    if stages.contains(gl_wgpu_glsl::Stage::Vertex) {
        v |= wgpu::ShaderStages::VERTEX;
    }
    if stages.contains(gl_wgpu_glsl::Stage::Fragment) {
        v |= wgpu::ShaderStages::FRAGMENT;
    }
    if v.is_empty() {
        wgpu::ShaderStages::VERTEX_FRAGMENT
    } else {
        v
    }
}

fn color_format(kind: ScalarKind) -> wgpu::TextureFormat {
    match kind {
        ScalarKind::Int => wgpu::TextureFormat::Rgba8Sint,
        ScalarKind::Uint => wgpu::TextureFormat::Rgba8Uint,
        _ => wgpu::TextureFormat::Rgba8Unorm,
    }
}

/// A program turned into a wgpu pipeline plus the resources its bindings need.
pub struct Prepared {
    pipeline: wgpu::RenderPipeline,
    bind_groups: Vec<(u32, wgpu::BindGroup)>,
    default_block: Option<wgpu::Buffer>,
    uniform_blocks: Vec<wgpu::Buffer>,
    inputs: Vec<VertexInput>,
    targets: Vec<Option<wgpu::TextureFormat>>,
}

impl Prepared {
    pub fn inputs(&self) -> &[VertexInput] {
        &self.inputs
    }
}

/// One vertex attribute's value at each of the four quad vertices, padded to
/// four components.
pub type AttribData = [[f32; 4]; 4];

/// Generic vertex attribute default, `(0, 0, 0, 1)`.
pub const DEFAULT_ATTRIB: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

impl Gpu {
    /// `filter` selects the first adapter whose name contains it (case
    /// insensitive), or `cpu`/`gpu` for the device type; otherwise a hardware
    /// adapter is preferred over a software one.
    pub fn new(filter: Option<&str>) -> Result<Gpu, String> {
        let instance = instance();
        let mut adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
        if adapters.is_empty() {
            return Err("wgpu found no adapters".into());
        }
        adapters.sort_by_key(|a| type_rank(a.get_info().device_type));
        let adapter = match filter {
            None => adapters.into_iter().next().unwrap(),
            Some(f) => {
                let f = f.to_lowercase();
                adapters
                    .into_iter()
                    .find(|a| {
                        let info = a.get_info();
                        match f.as_str() {
                            "cpu" => info.device_type == wgpu::DeviceType::Cpu,
                            "gpu" => info.device_type != wgpu::DeviceType::Cpu,
                            _ => info.name.to_lowercase().contains(&f),
                        }
                    })
                    .ok_or_else(|| format!("no adapter matches {f:?}"))?
            }
        };
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("shader-cases"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            default_queue: wgpu::QueueDescriptor { label: None },
        }))
        .map_err(|e| format!("request_device failed: {e}"))?;
        let uncaptured = Arc::new(Mutex::new(Vec::new()));
        let sink = uncaptured.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            sink.lock().unwrap().push(format_error(&e));
        }));
        let lost = Arc::new(AtomicBool::new(false));
        let flag = lost.clone();
        device.set_device_lost_callback(move |_, _| flag.store(true, Ordering::SeqCst));
        Ok(Gpu {
            device,
            queue,
            info,
            uncaptured,
            lost,
        })
    }

    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::SeqCst)
    }

    /// Runs `f` inside validation, internal and out-of-memory error scopes and
    /// returns the first error any of them caught.
    fn scoped<T>(&self, f: impl FnOnce() -> T) -> (T, Option<String>) {
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let value = f();
        let errors = [
            pollster::block_on(oom.pop()),
            pollster::block_on(internal.pop()),
            pollster::block_on(validation.pop()),
        ];
        let first = errors.into_iter().flatten().next();
        let mut err = first.map(|e| format_error(&e));
        if err.is_none() {
            err = self.uncaptured.lock().unwrap().drain(..).next();
        }
        (value, err)
    }

    pub fn prepare(&self, p: &LinkedProgram) -> Result<Prepared, String> {
        let inputs = vertex_inputs(p)?;
        let outputs = fragment_outputs(p)?;

        let (modules, err) = self.scoped(|| {
            let vs = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("vertex"),
                source: wgpu::ShaderSource::Naga(Cow::Owned(p.vertex.clone())),
            });
            let fs = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("fragment"),
                source: wgpu::ShaderSource::Naga(Cow::Owned(p.fragment.clone())),
            });
            (vs, fs)
        });
        if let Some(e) = err {
            return Err(format!("create_shader_module: {e}"));
        }
        let (vs, fs) = modules;

        let (result, err) = self.scoped(|| self.build_pipeline(p, &vs, &fs, inputs, &outputs));
        if let Some(e) = err {
            return Err(format!("pipeline: {e}"));
        }
        result
    }

    fn build_pipeline(
        &self,
        p: &LinkedProgram,
        vs: &wgpu::ShaderModule,
        fs: &wgpu::ShaderModule,
        inputs: Vec<VertexInput>,
        outputs: &[FragmentOutput],
    ) -> Result<Prepared, String> {
        let mut groups: BTreeMap<u32, Vec<(wgpu::BindGroupLayoutEntry, wgpu::BindingResource)>> =
            BTreeMap::new();
        let mut owned_buffers = Vec::new();
        let mut owned_views = Vec::new();
        let mut owned_samplers = Vec::new();

        let default_block = p.default_block.map(|b| {
            let size = (b.size.max(16) as u64).next_multiple_of(16);
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("default uniform block"),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (b, buffer)
        });

        struct Entry {
            group: u32,
            binding: u32,
            ty: wgpu::BindingType,
            visibility: wgpu::ShaderStages,
            resource: usize,
            kind: u8,
        }
        let mut entries: Vec<Entry> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut check = |group: u32, binding: u32| -> Result<(), String> {
            if !seen.insert((group, binding)) {
                return Err(format!("reflection assigns @group({group}) @binding({binding}) twice"));
            }
            Ok(())
        };

        if let Some((b, _)) = &default_block {
            check(b.binding.group, b.binding.binding)?;
            entries.push(Entry {
                group: b.binding.group,
                binding: b.binding.binding,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                visibility: visibility(b.stages),
                resource: usize::MAX,
                kind: 0,
            });
        }
        for block in &p.uniform_blocks {
            check(block.binding.group, block.binding.binding)?;
            let size = (block.data_size.max(16) as u64).next_multiple_of(16);
            owned_buffers.push(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&block.name),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            entries.push(Entry {
                group: block.binding.group,
                binding: block.binding.binding,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                visibility: visibility(block.stages),
                resource: owned_buffers.len() - 1,
                kind: 1,
            });
        }
        for u in &p.uniforms {
            let UniformStorage::Sampler { slots } = &u.storage else {
                continue;
            };
            let info = u
                .ty
                .sampler_info()
                .ok_or_else(|| format!("uniform {} has sampler storage but type {:?}", u.name, u.ty))?;
            for slot in slots {
                check(slot.texture.group, slot.texture.binding)?;
                check(slot.sampler.group, slot.sampler.binding)?;
                let (view, sample_type, view_dim) = self.dummy_texture(info.dim, info.kind, info.shadow, owned_views.len() as u32);
                owned_views.push(view);
                let sampler_type = if info.shadow {
                    wgpu::SamplerBindingType::Comparison
                } else if info.kind == ScalarKind::Float {
                    wgpu::SamplerBindingType::Filtering
                } else {
                    wgpu::SamplerBindingType::NonFiltering
                };
                owned_samplers.push(self.device.create_sampler(&wgpu::SamplerDescriptor {
                    compare: info.shadow.then_some(wgpu::CompareFunction::LessEqual),
                    ..Default::default()
                }));
                entries.push(Entry {
                    group: slot.texture.group,
                    binding: slot.texture.binding,
                    ty: wgpu::BindingType::Texture {
                        sample_type,
                        view_dimension: view_dim,
                        multisampled: false,
                    },
                    visibility: visibility(u.stages),
                    resource: owned_views.len() - 1,
                    kind: 2,
                });
                entries.push(Entry {
                    group: slot.sampler.group,
                    binding: slot.sampler.binding,
                    ty: wgpu::BindingType::Sampler(sampler_type),
                    visibility: visibility(u.stages),
                    resource: owned_samplers.len() - 1,
                    kind: 3,
                });
            }
        }

        for e in &entries {
            let resource = match e.kind {
                0 => default_block.as_ref().unwrap().1.as_entire_binding(),
                1 => owned_buffers[e.resource].as_entire_binding(),
                2 => wgpu::BindingResource::TextureView(&owned_views[e.resource]),
                _ => wgpu::BindingResource::Sampler(&owned_samplers[e.resource]),
            };
            groups.entry(e.group).or_default().push((
                wgpu::BindGroupLayoutEntry {
                    binding: e.binding,
                    visibility: e.visibility,
                    ty: e.ty,
                    count: None,
                },
                resource,
            ));
        }

        let max_group = groups.keys().next_back().copied();
        let mut layouts: Vec<Option<wgpu::BindGroupLayout>> = Vec::new();
        let mut bind_groups = Vec::new();
        if let Some(max) = max_group {
            for g in 0..=max {
                let Some(list) = groups.get(&g) else {
                    layouts.push(None);
                    continue;
                };
                let layout_entries: Vec<_> = list.iter().map(|(l, _)| *l).collect();
                let layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &layout_entries,
                });
                let group_entries: Vec<_> = list
                    .iter()
                    .map(|(l, r)| wgpu::BindGroupEntry {
                        binding: l.binding,
                        resource: r.clone(),
                    })
                    .collect();
                bind_groups.push((
                    g,
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &layout,
                        entries: &group_entries,
                    }),
                ));
                layouts.push(Some(layout));
            }
        }
        let layout_refs: Vec<Option<&wgpu::BindGroupLayout>> =
            layouts.iter().map(|l| l.as_ref()).collect();
        let pipeline_layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &layout_refs,
            immediate_size: 0,
        });

        let mut attributes = Vec::new();
        let mut offset = 0;
        for i in &inputs {
            let format = vertex_format(i.kind, i.components);
            attributes.push(wgpu::VertexAttribute {
                format,
                offset,
                shader_location: i.location,
            });
            offset += format.size();
        }
        let buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: offset.max(4),
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attributes,
        })];

        let max_loc = outputs.iter().map(|o| o.location).max().unwrap_or(0);
        let mut targets: Vec<Option<wgpu::TextureFormat>> = vec![None; max_loc as usize + 1];
        for o in outputs {
            targets[o.location as usize] = Some(color_format(o.kind));
        }
        let has_output0 = targets[0].is_some();
        if !has_output0 {
            targets[0] = Some(wgpu::TextureFormat::Rgba8Unorm);
        }
        let color_targets: Vec<Option<wgpu::ColorTargetState>> = targets
            .iter()
            .enumerate()
            .map(|(i, t)| {
                t.map(|format| wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: if i == 0 && !has_output0 {
                        wgpu::ColorWrites::empty()
                    } else {
                        wgpu::ColorWrites::ALL
                    },
                })
            })
            .collect();

        let pipeline = self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: vs,
                entry_point: Some(&p.vertex_entry),
                compilation_options: Default::default(),
                buffers: if inputs.is_empty() { &[] } else { &buffers },
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: fs,
                entry_point: Some(&p.fragment_entry),
                compilation_options: Default::default(),
                targets: &color_targets,
            }),
            multiview_mask: None,
            cache: None,
        });

        Ok(Prepared {
            pipeline,
            bind_groups,
            default_block: default_block.map(|(_, b)| b),
            uniform_blocks: owned_buffers.clone(),
            inputs,
            targets,
        })
    }

    /// A 2x2 texture with a 1x1 second level whose texels encode their
    /// position and `slot`, so value tests can check which texel, level,
    /// layer, face and sampler slot was read. Level 0 texel (x, y) of layer,
    /// face or slice `l` is RGBA8 (255x, 255y, 16 slot, 255 - 32 l); level 1 is
    /// (128, 128, 16 slot, 255 - 32 l). Integer textures store (x, y, slot,
    /// 1 + l) and (5, 5, slot, 1 + l). Depth16Unorm textures store 0.25 + 0.5x at
    /// level 0 and 0.5 at level 1.
    fn dummy_texture(
        &self,
        dim: SamplerDim,
        kind: ScalarKind,
        shadow: bool,
        slot: u32,
    ) -> (wgpu::TextureView, wgpu::TextureSampleType, wgpu::TextureViewDimension) {
        let (format, sample_type) = if shadow {
            (wgpu::TextureFormat::Depth16Unorm, wgpu::TextureSampleType::Depth)
        } else {
            match kind {
                ScalarKind::Int => (wgpu::TextureFormat::Rgba8Sint, wgpu::TextureSampleType::Sint),
                ScalarKind::Uint => (wgpu::TextureFormat::Rgba8Uint, wgpu::TextureSampleType::Uint),
                _ => (
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
            }
        };
        let (dimension, layers, view_dim) = match dim {
            SamplerDim::D2 => (wgpu::TextureDimension::D2, 1, wgpu::TextureViewDimension::D2),
            SamplerDim::D2Array => (wgpu::TextureDimension::D2, 2, wgpu::TextureViewDimension::D2Array),
            SamplerDim::Cube if kind != ScalarKind::Float && !shadow => {
                (wgpu::TextureDimension::D2, 6, wgpu::TextureViewDimension::D2Array)
            }
            SamplerDim::Cube => (wgpu::TextureDimension::D2, 6, wgpu::TextureViewDimension::Cube),
            SamplerDim::D3 => (wgpu::TextureDimension::D3, 2, wgpu::TextureViewDimension::D3),
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test texture"),
            size: wgpu::Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: layers,
            },
            mip_level_count: 2,
            sample_count: 1,
            dimension,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let int = kind != ScalarKind::Float;
        for level in 0..2u32 {
            let size = 2 >> level;
            let depth = if dim == SamplerDim::D3 { size } else { layers };
            let mut bytes = Vec::new();
            for l in 0..depth {
                for y in 0..size {
                    for x in 0..size {
                        if shadow {
                            let d: f32 = if level == 0 { 0.25 + 0.5 * x as f32 } else { 0.5 };
                            bytes.extend_from_slice(&((d * 65535.0).round() as u16).to_le_bytes());
                        } else if int {
                            let (a, b) = if level == 0 { (x as u8, y as u8) } else { (5, 5) };
                            bytes.extend_from_slice(&[a, b, slot as u8, 1 + l as u8]);
                        } else {
                            let (a, b) = if level == 0 { ((x * 255) as u8, (y * 255) as u8) } else { (128, 128) };
                            bytes.extend_from_slice(&[a, b, (16 * slot) as u8, (255 - 32 * l) as u8]);
                        }
                    }
                }
            }
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(if shadow { 2 } else { 4 } * size),
                    rows_per_image: Some(size),
                },
                wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: depth,
                },
            );
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(view_dim),
            ..Default::default()
        });
        (view, sample_type, view_dim)
    }

    /// Clears to [`CLEAR_COLOR`], draws the quad and returns the RGBA8 pixels
    /// of draw buffer 0, `WIDTH * HEIGHT * 4` bytes with texture row 0 first.
    /// `attribs` maps a vertex input location to its per-vertex values; other
    /// inputs get [`DEFAULT_ATTRIB`].
    pub fn draw(
        &self,
        prep: &Prepared,
        attribs: &BTreeMap<u32, AttribData>,
        default_block: &[u8],
        uniform_blocks: &[Vec<u8>],
    ) -> Result<Vec<u8>, String> {
        if prep.targets[0] != Some(wgpu::TextureFormat::Rgba8Unorm) {
            return Err("fragment output 0 is not a float output".into());
        }
        let (result, err) = self.scoped(|| self.draw_inner(prep, attribs, default_block, uniform_blocks));
        if let Some(e) = err {
            return Err(e);
        }
        if self.is_lost() {
            return Err("device lost".into());
        }
        result
    }

    fn draw_inner(
        &self,
        prep: &Prepared,
        attribs: &BTreeMap<u32, AttribData>,
        default_block: &[u8],
        uniform_blocks: &[Vec<u8>],
    ) -> Result<Vec<u8>, String> {
        for (buffer, data) in prep.uniform_blocks.iter().zip(uniform_blocks) {
            let mut bytes = data.clone();
            bytes.resize(buffer.size() as usize, 0);
            self.queue.write_buffer(buffer, 0, &bytes);
        }
        let mut vertices: Vec<u8> = Vec::new();
        for v in 0..4 {
            for input in &prep.inputs {
                let value = attribs.get(&input.location).map_or(DEFAULT_ATTRIB, |a| a[v]);
                for c in &value[..input.components as usize] {
                    let bytes = match input.kind {
                        ScalarKind::Int => (*c as i32).to_le_bytes(),
                        ScalarKind::Uint => (*c as u32).to_le_bytes(),
                        _ => c.to_le_bytes(),
                    };
                    vertices.extend_from_slice(&bytes);
                }
            }
        }
        if vertices.is_empty() {
            vertices.resize(16, 0);
        }
        let vertex_buffer = self.buffer_with(&vertices, wgpu::BufferUsages::VERTEX);
        let indices: [u16; 6] = [0, 1, 2, 1, 3, 2];
        let index_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let index_buffer = self.buffer_with(&index_bytes, wgpu::BufferUsages::INDEX);

        if let Some(buffer) = &prep.default_block {
            let mut bytes = default_block.to_vec();
            bytes.resize(buffer.size() as usize, 0);
            self.queue.write_buffer(buffer, 0, &bytes);
        }

        let textures: Vec<Option<wgpu::Texture>> = prep
            .targets
            .iter()
            .map(|t| {
                t.map(|format| {
                    self.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("target"),
                        size: wgpu::Extent3d {
                            width: WIDTH,
                            height: HEIGHT,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                        view_formats: &[],
                        texture_binding_view_dimension: None,
                    })
                })
            })
            .collect();
        let views: Vec<Option<wgpu::TextureView>> = textures
            .iter()
            .map(|t| t.as_ref().map(|t| t.create_view(&Default::default())))
            .collect();
        let [r, g, b, a] = CLEAR_COLOR;
        let attachments: Vec<Option<wgpu::RenderPassColorAttachment>> = views
            .iter()
            .map(|v| {
                v.as_ref().map(|view| wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
                        store: wgpu::StoreOp::Store,
                    },
                })
            })
            .collect();

        let bytes_per_row = WIDTH * 4;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (bytes_per_row * HEIGHT) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &attachments,
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&prep.pipeline);
            for (g, group) in &prep.bind_groups {
                pass.set_bind_group(*g, group, &[]);
            }
            if !prep.inputs.is_empty() {
                pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            }
            pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..6, 0, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: textures[0].as_ref().unwrap(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(HEIGHT),
                },
            },
            wgpu::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let mapped = Arc::new(Mutex::new(None));
        let m = mapped.clone();
        slice.map_async(wgpu::MapMode::Read, move |r| *m.lock().unwrap() = Some(r));
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(10)),
            })
            .map_err(|e| format!("poll: {e}"))?;
        match mapped.lock().unwrap().take() {
            Some(Ok(())) => {}
            Some(Err(e)) => return Err(format!("map_async: {e}")),
            None => return Err("map_async did not complete".into()),
        }
        let data = slice
            .get_mapped_range()
            .map_err(|e| format!("get_mapped_range: {e:?}"))?
            .to_vec();
        readback.unmap();
        Ok(data)
    }

    fn buffer_with(&self, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = (bytes.len() as u64).next_multiple_of(4).max(4);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut padded = bytes.to_vec();
        padded.resize(size as usize, 0);
        self.queue.write_buffer(&buffer, 0, &padded);
        buffer
    }
}

fn vertex_format(kind: ScalarKind, n: u32) -> wgpu::VertexFormat {
    use wgpu::VertexFormat::*;
    match (kind, n) {
        (ScalarKind::Int, 1) => Sint32,
        (ScalarKind::Int, 2) => Sint32x2,
        (ScalarKind::Int, 3) => Sint32x3,
        (ScalarKind::Int, _) => Sint32x4,
        (ScalarKind::Uint, 1) => Uint32,
        (ScalarKind::Uint, 2) => Uint32x2,
        (ScalarKind::Uint, 3) => Uint32x3,
        (ScalarKind::Uint, _) => Uint32x4,
        (_, 1) => Float32,
        (_, 2) => Float32x2,
        (_, 3) => Float32x3,
        _ => Float32x4,
    }
}
