use std::future::Future;
use std::pin::pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context as TaskContext, Poll, Waker};

/// Drives a wgpu future to completion. Native wgpu futures resolve once the
/// device has been polled, so callers poll the device in between when needed.
pub fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let mut cx = TaskContext::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(v) = future.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// How [`crate::Context::new`] picks an adapter.
#[derive(Clone, Debug, Default)]
pub struct AdapterOptions {
    /// Prefer a software adapter (lavapipe on Linux).
    pub force_fallback_adapter: bool,
    pub high_performance: bool,
}

impl AdapterOptions {
    /// `GL_WGPU_ADAPTER=cpu` (or a value containing `llvmpipe`/`lavapipe`)
    /// forces the fallback adapter; otherwise the high-performance one.
    pub fn from_env() -> Self {
        let fallback = std::env::var("GL_WGPU_ADAPTER").is_ok_and(|v| {
            let v = v.to_lowercase();
            v == "cpu" || v.contains("llvmpipe") || v.contains("lavapipe")
        });
        AdapterOptions {
            force_fallback_adapter: fallback,
            high_performance: !fallback,
        }
    }
}

#[derive(Clone, Debug)]
pub enum ContextError {
    NoAdapter(String),
    RequestDevice(String),
    UnsupportedConfig(String),
    Surface(String),
}

impl std::fmt::Display for ContextError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            ContextError::NoAdapter(s) => write!(f, "no wgpu adapter: {s}"),
            ContextError::RequestDevice(s) => write!(f, "wgpu device request failed: {s}"),
            ContextError::UnsupportedConfig(s) => write!(f, "unsupported configuration: {s}"),
            ContextError::Surface(s) => write!(f, "window surface: {s}"),
        }
    }
}

impl std::error::Error for ContextError {}

/// Errors that wgpu reported outside any error scope. These are bugs in this
/// crate (a GL input reached wgpu without being validated); tests assert the
/// count stays zero.
#[derive(Default)]
pub struct UncapturedErrors {
    pub count: AtomicU64,
    pub last: Mutex<Option<String>>,
}

pub struct DeviceHandles {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub uncaptured: Arc<UncapturedErrors>,
}

/// Native features used when the adapter has them; each has a fallback
/// (docs/limitations.md).
fn wanted_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features()
        & (wgpu::Features::DEPTH32FLOAT_STENCIL8
            | wgpu::Features::VERTEX_WRITABLE_STORAGE
            | wgpu::Features::RG11B10UFLOAT_RENDERABLE
            | wgpu::Features::TEXTURE_COMPONENT_SWIZZLE
            | wgpu::Features::DUAL_SOURCE_BLENDING
            | wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES)
}

fn wanted_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let a = adapter.limits();
    let mut l = wgpu::Limits::default();
    l.max_texture_dimension_1d = a.max_texture_dimension_1d;
    l.max_texture_dimension_2d = a.max_texture_dimension_2d;
    l.max_texture_dimension_3d = a.max_texture_dimension_3d;
    l.max_texture_array_layers = a.max_texture_array_layers;
    l.max_vertex_attributes = a.max_vertex_attributes.min(32);
    l.max_vertex_buffers = a.max_vertex_buffers.min(16);
    l.max_sampled_textures_per_shader_stage = a.max_sampled_textures_per_shader_stage.min(32);
    l.max_samplers_per_shader_stage = a.max_samplers_per_shader_stage.min(32);
    l.max_uniform_buffer_binding_size = a.max_uniform_buffer_binding_size;
    l.max_uniform_buffers_per_shader_stage = a.max_uniform_buffers_per_shader_stage.min(16);
    l.max_dynamic_uniform_buffers_per_pipeline_layout = a.max_dynamic_uniform_buffers_per_pipeline_layout.min(16);
    l.max_bind_groups = a.max_bind_groups.min(8);
    l.max_inter_stage_shader_variables = a.max_inter_stage_shader_variables;
    l.max_color_attachments = a.max_color_attachments.min(8);
    l.max_color_attachment_bytes_per_sample = a.max_color_attachment_bytes_per_sample;
    l
}

pub fn install_error_handler(device: &wgpu::Device) -> Arc<UncapturedErrors> {
    let errors = Arc::new(UncapturedErrors::default());
    let e = errors.clone();
    device.on_uncaptured_error(Arc::new(move |err: wgpu::Error| {
        e.count.fetch_add(1, Ordering::Relaxed);
        let msg = err.to_string();
        if std::env::var_os("GL_WGPU_LOG_ERRORS").is_some() {
            eprintln!("gl-wgpu: uncaptured wgpu error: {msg}");
        }
        *e.last.lock().unwrap() = Some(msg);
    }));
    errors
}

/// Serializes Vulkan instance and device creation across threads.
static CREATE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn create_instance() -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    desc.backends = wgpu::Backends::VULKAN;
    // VK_EXT_debug_utils object naming crashes inside the Vulkan loader when
    // another thread creates or destroys an instance, so it is opt-in.
    if std::env::var_os("GL_WGPU_VK_DEBUG").is_none() {
        desc.flags.remove(wgpu::InstanceFlags::DEBUG);
    }
    wgpu::Instance::new(desc)
}

pub fn create_device(options: &AdapterOptions) -> Result<DeviceHandles, ContextError> {
    let _guard = CREATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let instance = create_instance();
    request_device(&instance, options, None)
}

/// Creates a device on an adapter that can present to the window, and the
/// window's surface.
///
/// # Safety
///
/// The handles must be valid and stay valid until the returned surface, and
/// any surface later created from `window` by [`super::present::Presenter`],
/// are dropped.
pub(crate) unsafe fn create_device_for_window(
    options: &AdapterOptions,
    window: &super::present::WindowHandles,
) -> Result<(DeviceHandles, super::present::Presenter), ContextError> {
    let _guard = CREATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let instance = create_instance();
    // SAFETY: forwarded to the caller.
    let surface = unsafe { super::present::create_surface(&instance, window)? };
    let dev = request_device(&instance, options, Some(&surface))?;
    Ok((dev, super::present::Presenter::new(instance, surface, *window)))
}

fn request_device(
    instance: &wgpu::Instance,
    options: &AdapterOptions,
    surface: Option<&wgpu::Surface<'static>>,
) -> Result<DeviceHandles, ContextError> {
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: if options.high_performance {
            wgpu::PowerPreference::HighPerformance
        } else {
            wgpu::PowerPreference::None
        },
        force_fallback_adapter: options.force_fallback_adapter,
        compatible_surface: surface,
        apply_limit_buckets: false,
    }))
    .map_err(|e| ContextError::NoAdapter(e.to_string()))?;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gl-wgpu"),
        required_features: wanted_features(&adapter),
        required_limits: wanted_limits(&adapter),
        ..Default::default()
    }))
    .map_err(|e| ContextError::RequestDevice(e.to_string()))?;
    let uncaptured = install_error_handler(&device);
    Ok(DeviceHandles {
        adapter,
        device,
        queue,
        uncaptured,
    })
}
