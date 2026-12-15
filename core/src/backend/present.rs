//! Presenting the default framebuffer to a window surface.
//!
//! The default framebuffer stays an ordinary texture in GL row order (row 0
//! at the bottom). `present` acquires the surface texture and draws the
//! default framebuffer into it upside down, converting to the surface format.
//! Rendering straight into the surface texture would need a per-draw Y flip
//! for framebuffer 0 and is not done.

use std::path::PathBuf;

use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use super::{block_on, wgpu, ContextError, Gpu, GpuTexture};

/// Raw handles of the native window a context presents to.
#[derive(Clone, Copy, Debug)]
pub struct WindowHandles {
    pub display: RawDisplayHandle,
    pub window: RawWindowHandle,
}

// SAFETY: the handles are only used to create wgpu surfaces; whoever created
// the context guaranteed they stay valid for its lifetime.
unsafe impl Send for WindowHandles {}

/// Result of [`crate::Context::present`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentOutcome {
    Presented,
    /// The context has no window surface.
    NoSurface,
    /// The window has a zero width or height; nothing was presented.
    ZeroSize,
    /// The window is occluded; nothing was presented.
    Occluded,
    /// No surface texture became available in time; nothing was presented.
    Timeout,
    /// wgpu could not present; the reason is in `Context::internal_errors`.
    Failed,
}

/// # Safety
///
/// As [`super::device::create_device_for_window`].
pub(crate) unsafe fn create_surface(
    instance: &wgpu::Instance,
    window: &WindowHandles,
) -> Result<wgpu::Surface<'static>, ContextError> {
    // SAFETY: forwarded to the caller.
    unsafe {
        instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(window.display),
            raw_window_handle: window.window,
        })
    }
    .map_err(|e| ContextError::Surface(e.to_string()))
}

const PRESENT_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;

@vertex fn present_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

fn fetch(p: vec4<f32>) -> vec4<f32> {
    let size = textureDimensions(src);
    let c = vec2<u32>(p.xy);
    if (c.x >= size.x || c.y >= size.y) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return textureLoad(src, vec2<u32>(c.x, size.y - 1u - c.y), 0);
}

@fragment fn present_fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return fetch(p);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

@fragment fn present_srgb_fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let c = fetch(p);
    return vec4<f32>(srgb_to_linear(c.rgb), c.a);
}
"#;

struct PresentPipeline {
    format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
}

/// What a configuration was chosen from, to log changes only.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Choice {
    format: wgpu::TextureFormat,
    present_mode: wgpu::PresentMode,
    alpha_mode: wgpu::CompositeAlphaMode,
}

pub(crate) struct Presenter {
    surface: wgpu::Surface<'static>,
    instance: wgpu::Instance,
    window: WindowHandles,
    size: (u32, u32),
    swap_interval: u32,
    /// The default framebuffer has no alpha channel.
    opaque: bool,
    config: Option<wgpu::SurfaceConfiguration>,
    logged: Option<Choice>,
    pipeline: Option<PresentPipeline>,
    /// `GL_WGPU_PRESENT_CAPTURE`: a PPM file that receives every presented
    /// frame as read back from the surface texture.
    capture: Option<PathBuf>,
    capture_warned: bool,
}

/// The present modes to try in order: `GL_WGPU_PRESENT_MODE` if set,
/// otherwise as chosen by the swap interval (`eglSwapInterval`): 0 prefers
/// a mode that never waits for the display, anything else is `Fifo`.
fn requested_present_modes(swap_interval: u32) -> Vec<wgpu::PresentMode> {
    use wgpu::PresentMode as M;
    match std::env::var("GL_WGPU_PRESENT_MODE") {
        Err(_) if swap_interval == 0 => vec![M::Mailbox, M::Immediate],
        Err(_) => vec![M::Fifo],
        Ok(_) => vec![env_present_mode()],
    }
}

fn env_present_mode() -> wgpu::PresentMode {
    match std::env::var("GL_WGPU_PRESENT_MODE") {
        Err(_) => wgpu::PresentMode::Fifo,
        Ok(v) => match v.to_lowercase().as_str() {
            "fifo" => wgpu::PresentMode::Fifo,
            "mailbox" => wgpu::PresentMode::Mailbox,
            "immediate" => wgpu::PresentMode::Immediate,
            _ => {
                eprintln!("gl-wgpu: unknown GL_WGPU_PRESENT_MODE {v:?} (expected fifo, mailbox or immediate); using fifo");
                wgpu::PresentMode::Fifo
            }
        },
    }
}

/// A surface format the default framebuffer's bytes can be written to
/// unchanged: plain 8-bit RGBA or BGRA first, their sRGB forms (written
/// through an sRGB decode) next, anything else last.
/// `GL_WGPU_SURFACE_FORMAT` (`rgba8unorm`, `bgra8unorm`, `rgba8unorm-srgb`,
/// `bgra8unorm-srgb`) overrides the choice when the surface supports it.
fn choose_format(formats: &[wgpu::TextureFormat]) -> wgpu::TextureFormat {
    use wgpu::TextureFormat as F;
    let preferred = [F::Rgba8Unorm, F::Bgra8Unorm, F::Rgba8UnormSrgb, F::Bgra8UnormSrgb];
    if let Ok(v) = std::env::var("GL_WGPU_SURFACE_FORMAT") {
        let names = ["rgba8unorm", "bgra8unorm", "rgba8unorm-srgb", "bgra8unorm-srgb"];
        match names.iter().position(|n| v.eq_ignore_ascii_case(n)).map(|i| preferred[i]) {
            Some(f) if formats.contains(&f) => return f,
            _ => eprintln!("gl-wgpu: GL_WGPU_SURFACE_FORMAT {v:?} is unknown or not supported by the surface; ignored"),
        }
    }
    preferred.into_iter().find(|f| formats.contains(f)).unwrap_or(formats[0])
}

impl Presenter {
    pub(crate) fn new(instance: wgpu::Instance, surface: wgpu::Surface<'static>, window: WindowHandles) -> Self {
        Presenter {
            surface,
            instance,
            window,
            size: (0, 0),
            swap_interval: 1,
            opaque: false,
            config: None,
            logged: None,
            pipeline: None,
            capture: std::env::var_os("GL_WGPU_PRESENT_CAPTURE").map(PathBuf::from),
            capture_warned: false,
        }
    }

    fn configure(&mut self, adapter: &wgpu::Adapter, device: &wgpu::Device) -> Result<(), String> {
        let caps = self.surface.get_capabilities(adapter);
        if caps.formats.is_empty() {
            return Err("the surface is not supported by the adapter".into());
        }
        let format = choose_format(&caps.formats);
        let requested = requested_present_modes(self.swap_interval);
        let present_mode = requested
            .iter()
            .copied()
            .find(|m| caps.present_modes.contains(m))
            .unwrap_or(wgpu::PresentMode::Fifo);
        let alpha_preference = if self.opaque {
            [wgpu::CompositeAlphaMode::Opaque, wgpu::CompositeAlphaMode::Auto]
        } else {
            [wgpu::CompositeAlphaMode::PreMultiplied, wgpu::CompositeAlphaMode::Auto]
        };
        let alpha_mode = alpha_preference
            .into_iter()
            .find(|m| caps.alpha_modes.contains(m))
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        if self.capture.is_some() {
            if caps.usages.contains(wgpu::TextureUsages::COPY_SRC) {
                usage |= wgpu::TextureUsages::COPY_SRC;
            } else if !self.capture_warned {
                self.capture_warned = true;
                eprintln!("gl-wgpu: GL_WGPU_PRESENT_CAPTURE ignored: the surface does not allow copies");
            }
        }
        let config = wgpu::SurfaceConfiguration {
            usage,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: self.size.0,
            height: self.size.1,
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        self.surface.configure(device, &config);
        if let Some(err) = block_on(scope.pop()) {
            return Err(format!("surface configuration failed: {err}"));
        }
        let choice = Choice { format, present_mode, alpha_mode };
        if self.logged != Some(choice) {
            self.logged = Some(choice);
            if !requested.contains(&present_mode) {
                eprintln!("gl-wgpu: present modes {requested:?} are not supported by the surface ({:?}); using Fifo", caps.present_modes);
            }
            eprintln!("gl-wgpu: presenting as {format:?}, {present_mode:?}, alpha {alpha_mode:?} (surface formats {:?})", caps.formats);
        }
        self.config = Some(config);
        Ok(())
    }

    fn recreate(&mut self) -> Result<(), String> {
        // SAFETY: the context's creator guaranteed the handles stay valid.
        self.surface = unsafe { create_surface(&self.instance, &self.window) }.map_err(|e| e.to_string())?;
        self.config = None;
        Ok(())
    }

    fn pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) -> &PresentPipeline {
        if self.pipeline.as_ref().is_none_or(|p| p.format != format) {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gl-wgpu present"),
                source: wgpu::ShaderSource::Wgsl(PRESENT_WGSL.into()),
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("gl-wgpu present"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("present_vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(if format.remove_srgb_suffix() != format { "present_srgb_fs" } else { "present_fs" }),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
            let layout = pipeline.get_bind_group_layout(0);
            self.pipeline = Some(PresentPipeline { format, pipeline, layout });
        }
        self.pipeline.as_ref().unwrap()
    }
}

impl Gpu {
    pub fn has_presenter(&self) -> bool {
        self.presenter.is_some()
    }

    /// Sets the size of the window surface; 0 is allowed and suspends
    /// presenting. `opaque` is whether the default framebuffer lacks alpha.
    pub fn resize_surface(&mut self, width: u32, height: u32, opaque: bool) {
        let Some(p) = &mut self.presenter else { return };
        if p.size != (width, height) || p.opaque != opaque {
            p.size = (width, height);
            p.opaque = opaque;
            p.config = None;
        }
    }

    /// `eglSwapInterval`: 0 presents without waiting for the display when the
    /// surface allows it; any other value waits (`Fifo`). The default is 1.
    pub fn set_swap_interval(&mut self, interval: u32) {
        let Some(p) = &mut self.presenter else { return };
        if p.swap_interval != interval {
            p.swap_interval = interval;
            p.config = None;
        }
    }

    /// Submits all work and presents level 0 of `src`, flipped from GL row
    /// order to top-down, on the window surface.
    pub fn present(&mut self, src: &GpuTexture) -> PresentOutcome {
        let Some(mut p) = self.presenter.take() else {
            return PresentOutcome::NoSurface;
        };
        let outcome = self.present_with(&mut p, src);
        self.presenter = Some(p);
        outcome
    }

    fn present_with(&mut self, p: &mut Presenter, src: &GpuTexture) -> PresentOutcome {
        if p.size.0 == 0 || p.size.1 == 0 {
            self.submit();
            return PresentOutcome::ZeroSize;
        }
        let mut retried = false;
        let frame = loop {
            if p.config.is_none() {
                if let Err(e) = p.configure(&self.dev.adapter, &self.dev.device) {
                    self.submit();
                    self.internal_error(e);
                    return PresentOutcome::Failed;
                }
            }
            match p.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(t) => break t,
                wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                    p.config = None;
                    break t;
                }
                wgpu::CurrentSurfaceTexture::Timeout => {
                    self.submit();
                    return PresentOutcome::Timeout;
                }
                wgpu::CurrentSurfaceTexture::Occluded => {
                    self.submit();
                    return PresentOutcome::Occluded;
                }
                wgpu::CurrentSurfaceTexture::Outdated if !retried => {
                    retried = true;
                    p.config = None;
                }
                wgpu::CurrentSurfaceTexture::Lost if !retried => {
                    retried = true;
                    if let Err(e) = p.recreate() {
                        self.submit();
                        self.internal_error(format!("recreating the lost surface failed: {e}"));
                        return PresentOutcome::Failed;
                    }
                }
                other => {
                    self.submit();
                    self.internal_error(format!("acquiring the surface texture failed: {other:?}"));
                    return PresentOutcome::Failed;
                }
            }
        };
        self.settle();
        let device = self.dev.device.clone();
        let format = frame.texture.format();
        let (pipeline, layout) = {
            let pp = p.pipeline(&device, format);
            (pp.pipeline.clone(), pp.layout.clone())
        };
        let source = src.layer_view(0, 0);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&source),
            }],
        });
        let target = frame.texture.create_view(&Default::default());
        {
            let mut pass = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gl-wgpu present"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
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
            pass.draw(0..3, 0..1);
        }
        self.used.insert(src.id);
        let capture = match &p.capture {
            Some(path) if frame.texture.usage().contains(wgpu::TextureUsages::COPY_SRC) => {
                Some((path.clone(), self.copy_surface_texture(&frame.texture)))
            }
            _ => None,
        };
        self.submit();
        self.dev.queue.present(frame);
        if let Some((path, (buffer, pitch))) = capture {
            self.write_capture(&path, &buffer, pitch, p.size, format);
        }
        PresentOutcome::Presented
    }

    fn copy_surface_texture(&mut self, texture: &wgpu::Texture) -> (wgpu::Buffer, u32) {
        let (w, h) = (texture.width(), texture.height());
        let pitch = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gl-wgpu present capture"),
            size: pitch as u64 * h as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.encoder().copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: Some(h),
                },
            },
            texture.size(),
        );
        (buffer, pitch)
    }

    /// Writes a captured surface texture as a binary PPM, top row first.
    fn write_capture(&mut self, path: &std::path::Path, buffer: &wgpu::Buffer, pitch: u32, size: (u32, u32), format: wgpu::TextureFormat) {
        use wgpu::TextureFormat as F;
        let swap = match format {
            F::Rgba8Unorm | F::Rgba8UnormSrgb => false,
            F::Bgra8Unorm | F::Bgra8UnormSrgb => true,
            other => {
                self.internal_error(format!("present capture does not support {other:?}"));
                return;
            }
        };
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.poll_device(wgpu::PollType::wait_indefinitely());
        let Ok(mapped) = slice.get_mapped_range() else {
            self.internal_error("present capture mapping failed".into());
            return;
        };
        let mut out = format!("P6\n{} {}\n255\n", size.0, size.1).into_bytes();
        for y in 0..size.1 as usize {
            let row = &mapped[y * pitch as usize..][..size.0 as usize * 4];
            for px in row.chunks_exact(4) {
                if swap {
                    out.extend_from_slice(&[px[2], px[1], px[0]]);
                } else {
                    out.extend_from_slice(&px[..3]);
                }
            }
        }
        drop(mapped);
        if let Err(e) = std::fs::write(path, out) {
            self.internal_error(format!("writing {}: {e}", path.display()));
        }
    }
}
