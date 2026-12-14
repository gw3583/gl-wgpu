//! Runs the point and transform feedback entry points of linked programs.

use std::borrow::Cow;

use gl_wgpu_glsl::*;

const SIZE: u32 = 64;

struct Dev {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn dev() -> Option<Dev> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN.with_env();
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    if !adapter.features().contains(wgpu::Features::VERTEX_WRITABLE_STORAGE) {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: None,
        required_features: wgpu::Features::VERTEX_WRITABLE_STORAGE,
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        default_queue: wgpu::QueueDescriptor { label: None },
    }))
    .ok()?;
    Some(Dev { device, queue })
}

fn program(vs: &str, fs: &str, tf: &[&str], mode: TransformFeedbackMode) -> LinkedProgram {
    let o = CompileOptions::default();
    let v = compile(Stage::Vertex, vs, &o).unwrap();
    let f = compile(Stage::Fragment, fs, &o).unwrap();
    let varyings: Vec<String> = tf.iter().map(|s| s.to_string()).collect();
    let lo = LinkOptions {
        transform_feedback: (!tf.is_empty()).then_some(TransformFeedbackSpec { varyings: &varyings, mode }),
        ..Default::default()
    };
    link(&v, &f, &lo).unwrap()
}

fn buffer(d: &Dev, usage: wgpu::BufferUsages, data: &[u32]) -> wgpu::Buffer {
    let b = d.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (data.len() * 4) as u64,
        usage: usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let bytes: Vec<u8> = data.iter().flat_map(|w| w.to_le_bytes()).collect();
    d.queue.write_buffer(&b, 0, &bytes);
    b
}

fn read(d: &Dev, encoder: wgpu::CommandEncoder, src: Option<(&wgpu::Buffer, u64)>, tex: Option<&wgpu::Texture>) -> Vec<u8> {
    let mut encoder = encoder;
    let size = src.map_or((SIZE * SIZE * 4) as u64, |s| s.1);
    let rb = d.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    if let Some((b, n)) = src {
        encoder.copy_buffer_to_buffer(b, 0, &rb, 0, n);
    }
    if let Some(t) = tex {
        encoder.copy_texture_to_buffer(
            t.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &rb,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(SIZE * 4),
                    rows_per_image: Some(SIZE),
                },
            },
            wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
        );
    }
    d.queue.submit([encoder.finish()]);
    let slice = rb.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
    d.device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(10)),
        })
        .unwrap();
    slice.get_mapped_range().unwrap().to_vec()
}

fn draw(
    d: &Dev,
    p: &LinkedProgram,
    entry: &str,
    topology: wgpu::PrimitiveTopology,
    resources: &[(ResourceBinding, &wgpu::Buffer)],
    vertices: std::ops::Range<u32>,
    instances: std::ops::Range<u32>,
    viewport: Option<[f32; 4]>,
) -> (wgpu::CommandEncoder, wgpu::Texture) {
    let vs = d.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Naga(Cow::Owned(p.vertex.clone())),
    });
    let fs = d.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Naga(Cow::Owned(p.fragment.clone())),
    });
    let pipeline = d.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &vs,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &fs,
            entry_point: Some(&p.fragment_entry),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let entries: Vec<_> = resources
        .iter()
        .map(|(b, buf)| wgpu::BindGroupEntry {
            binding: b.binding,
            resource: buf.as_entire_binding(),
        })
        .collect();
    let group = d.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let tex = d.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&Default::default());
    let mut encoder = d.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        if let Some([x, y, w, h]) = viewport {
            pass.set_viewport(x, y, w, h, 0.0, 1.0);
        }
        pass.draw(vertices, instances);
    }
    (encoder, tex)
}

#[test]
fn transform_feedback_capture() {
    let Some(d) = dev() else { return };
    let p = program(
        "#version 300 es\nout vec2 a; flat out int b;\n\
         void main() { a = vec2(float(gl_VertexID), float(gl_InstanceID)); b = gl_VertexID * 10 + gl_InstanceID; gl_Position = vec4(0.5, 0.25, -1.0, 1.0); }",
        "#version 300 es\nprecision highp float;\nout vec4 o; void main() { o = vec4(1.0); }",
        &["b", "a", "gl_Position"],
        TransformFeedbackMode::Interleaved,
    );
    let tf = p.transform_feedback.clone().unwrap();
    assert_eq!(tf.buffers[0].stride, 28);
    let (first, count, base, limit) = (2u32, 3u32, 5u32, 5u32);
    let params = buffer(&d, wgpu::BufferUsages::UNIFORM, &[first, count, 0, limit, base, 0, 0, 0]);
    let words = 64usize;
    let out = buffer(&d, wgpu::BufferUsages::STORAGE, &vec![0xdeadbeef; words]);
    let res = [(tf.params, &params), (tf.buffers[0].binding, &out)];
    let (enc, _) = draw(&d, &p, &tf.vertex_entry, wgpu::PrimitiveTopology::PointList, &res, first..first + count, 0..2, None);
    let data = read(&d, enc, Some((&out, (words * 4) as u64)), None);
    let w: Vec<u32> = data.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut expect = vec![0xdeadbeefu32; words];
    for i in 0..limit {
        let (inst, v) = (i / count, first + i % count);
        let rec = [
            v * 10 + inst,
            (v as f32).to_bits(),
            (inst as f32).to_bits(),
            0.5f32.to_bits(),
            0.25f32.to_bits(),
            (-1.0f32).to_bits(),
            1.0f32.to_bits(),
        ];
        let at = (base + i * 7) as usize;
        expect[at..at + 7].copy_from_slice(&rec);
    }
    assert_eq!(w, expect);
}

#[test]
fn point_expansion() {
    let Some(d) = dev() else { return };
    let p = program(
        "#version 300 es\nvoid main() { gl_PointSize = gl_VertexID == 0 ? 8.0 : 64.0; gl_Position = vec4(gl_VertexID == 0 ? 0.0 : 0.5, 0.0, gl_VertexID == 0 ? 0.0 : 1.5, 1.0); }",
        "#version 300 es\nprecision highp float;\nout vec4 o; void main() { o = vec4(gl_PointCoord, 0.0, 1.0); }",
        &[],
        TransformFeedbackMode::Interleaved,
    );
    let pt = p.point.clone().unwrap();
    assert!(pt.point_coord_location.is_some());
    let inv = (1.0f32 / SIZE as f32).to_bits();
    let one = 1.0f32.to_bits();
    let params = buffer(&d, wgpu::BufferUsages::UNIFORM, &[inv, inv, one, 128.0f32.to_bits(), one, one, 0, 0]);
    let (enc, tex) = draw(
        &d,
        &p,
        &pt.vertex_entry,
        wgpu::PrimitiveTopology::TriangleStrip,
        &[(pt.params, &params)],
        0..4,
        0..2,
        None,
    );
    let px = read(&d, enc, None, Some(&tex));
    let at = |x: u32, y: u32| {
        let i = ((y * SIZE + x) * 4) as usize;
        [px[i], px[i + 1], px[i + 2], px[i + 3]]
    };
    let c = SIZE / 2;
    assert_eq!(at(c - 5, c - 5), [0, 0, 0, 0]);
    // Row y of the target is GL window y, so row c - 4 is the bottom of the point.
    assert_eq!(at(c - 4, c - 4), [16, 239, 0, 255]);
    assert_eq!(at(c + 3, c - 4), [239, 239, 0, 255]);
    assert_eq!(at(c - 4, c + 3), [16, 16, 0, 255]);
    assert_eq!(at(c + 4, c), [0, 0, 0, 0]);
    assert_eq!(at(SIZE - 1, c), [0, 0, 0, 0]);
}

/// Points whose centre is inside the GL viewport but whose quad crosses its
/// edge are drawn whole through the grown wgpu viewport, both when the grown
/// viewport is clamped by the target and when it is not.
#[test]
fn point_guard_band() {
    let Some(d) = dev() else { return };
    let p = program(
        "#version 300 es\nuniform vec2 c; void main() { gl_PointSize = 16.0; gl_Position = vec4(c, 0.0, 1.0); }",
        "#version 300 es\nprecision highp float;\nout vec4 o; void main() { o = vec4(1.0); }",
        &[],
        TransformFeedbackMode::Interleaved,
    );
    let pt = p.point.clone().unwrap();
    let db = p.default_block.unwrap();
    let f = |x: f32| x.to_bits();
    // GL viewport (x, y, w, h), point centre in NDC, grown viewport, pixels drawn and not drawn.
    let cases: [([f32; 4], [f32; 2], [f32; 4], [(u32, u32); 2], [(u32, u32); 2]); 2] = [
        ([16.0, 16.0, 32.0, 32.0], [0.9, 0.0], [8.0, 8.0, 48.0, 48.0], [(53, 32), (39, 25)], [(55, 32), (37, 32)]),
        ([0.0, 0.0, 32.0, 32.0], [-0.9, -0.9], [0.0, 0.0, 40.0, 40.0], [(0, 0), (9, 9)], [(10, 5), (5, 10)]),
    ];
    for (gl, c, vp, inside, outside) in cases {
        let sx = gl[2] / vp[2];
        let sy = gl[3] / vp[3];
        let ox = 2.0 * ((gl[0] + gl[2] / 2.0) - (vp[0] + vp[2] / 2.0)) / vp[2];
        let oy = 2.0 * ((gl[1] + gl[3] / 2.0) - (vp[1] + vp[3] / 2.0)) / vp[3];
        let params = buffer(
            &d,
            wgpu::BufferUsages::UNIFORM,
            &[f(1.0 / gl[2]), f(1.0 / gl[3]), f(1.0), f(64.0), f(sx), f(sy), f(ox), f(oy)],
        );
        let ub = buffer(&d, wgpu::BufferUsages::UNIFORM, &[f(c[0]), f(c[1]), 0, 0]);
        let (enc, tex) = draw(
            &d,
            &p,
            &pt.vertex_entry,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[(pt.params, &params), (db.binding, &ub)],
            0..4,
            0..1,
            Some(vp),
        );
        let px = read(&d, enc, None, Some(&tex));
        let at = |x: u32, y: u32| px[((y * SIZE + x) * 4) as usize];
        for (x, y) in inside {
            assert_eq!(at(x, y), 255, "{gl:?} ({x}, {y}) should be drawn");
        }
        for (x, y) in outside {
            assert_eq!(at(x, y), 0, "{gl:?} ({x}, {y}) should not be drawn");
        }
    }
}
