//! Test harness: contexts on a Vulkan adapter, wgpu error scopes around each
//! test, and programs built from WGSL with hand-written reflection that
//! follows the frontend's conventions (clip-space Y negated and depth
//! remapped at the end of the vertex shader; default uniform block at group
//! 0 binding 0).

#![allow(dead_code)]

use gl_wgpu_core::backend::{block_on, wgpu};
use gl_wgpu_core::{gl, AdapterOptions, ApiVersion, Context, FramebufferConfig};
use gl_wgpu_glsl::{
    Attribute, BufferBinding, FragmentOutput, GlType, LinkedProgram, ResourceBinding, SamplerSlot,
    StageMask, Uniform, UniformStorage,
};

pub struct Harness {
    pub ctx: Context,
    scope: Option<wgpu::ErrorScopeGuard>,
}

pub fn options() -> AdapterOptions {
    AdapterOptions {
        force_fallback_adapter: std::env::var_os("GL_WGPU_TEST_FALLBACK").is_some(),
        ..Default::default()
    }
}

impl Harness {
    pub fn new(w: u32, h: u32) -> Harness {
        Self::with_config(FramebufferConfig::rgba8(w, h))
    }

    pub fn with_config(config: FramebufferConfig) -> Harness {
        Self::with_version(config, ApiVersion::Es2)
    }

    pub fn es3(w: u32, h: u32) -> Harness {
        Self::with_version(FramebufferConfig::rgba8(w, h), ApiVersion::Es3)
    }

    pub fn with_version(config: FramebufferConfig, version: ApiVersion) -> Harness {
        let ctx = Context::new_with_version(&options(), Some(&config), version).expect("no Vulkan adapter");
        Self::from_context(ctx)
    }

    pub fn from_context(ctx: Context) -> Harness {
        let scope = ctx.wgpu_device().push_error_scope(wgpu::ErrorFilter::Validation);
        Harness {
            ctx,
            scope: Some(scope),
        }
    }

    /// Asserts that no GL error is pending and that wgpu saw no validation
    /// error, neither inside the test's error scope nor uncaptured.
    pub fn finish(mut self) {
        self.ctx.finish();
        assert_eq!(self.ctx.get_error(), gl::NO_ERROR);
        let err = block_on(self.scope.take().unwrap().pop());
        assert!(err.is_none(), "wgpu validation error: {err:?}");
        assert_eq!(
            self.ctx.uncaptured_wgpu_errors(),
            0,
            "{:?}",
            self.ctx.last_uncaptured_wgpu_error()
        );
        assert_eq!(self.ctx.internal_errors().0, 0, "{:?}", self.ctx.internal_errors().1);
    }
}

pub fn uniform(name: &str, ty: GlType, location: u32, offset: u32) -> Uniform {
    Uniform {
        name: name.into(),
        ty,
        array_size: 1,
        location,
        storage: UniformStorage::DefaultBlock {
            offset,
            array_stride: 0,
            matrix_stride: 16,
        },
        stages: StageMask::BOTH,
        ..Default::default()
    }
}

pub fn sampler(name: &str, ty: GlType, location: u32, texture: u32, sampler: u32) -> Uniform {
    Uniform {
        name: name.into(),
        ty,
        array_size: 1,
        location,
        storage: UniformStorage::Sampler {
            slots: vec![SamplerSlot {
                texture: ResourceBinding { group: 0, binding: texture },
                sampler: ResourceBinding { group: 0, binding: sampler },
            }],
        },
        stages: StageMask::FRAGMENT,
        ..Default::default()
    }
}

pub fn attribute(name: &str, ty: GlType, location: u32) -> Attribute {
    Attribute {
        name: name.into(),
        ty,
        array_size: 1,
        location,
        ..Default::default()
    }
}

pub fn linked(wgsl: &str, attributes: Vec<Attribute>, uniforms: Vec<Uniform>, block_size: u32) -> LinkedProgram {
    let module = match naga::front::wgsl::parse_str(wgsl) {
        Ok(m) => m,
        Err(e) => panic!("{}", e.emit_to_string(wgsl)),
    };
    LinkedProgram {
        vertex: module.clone(),
        fragment: module,
        vertex_entry: "vs".into(),
        fragment_entry: "fs".into(),
        attributes,
        uniforms,
        uniform_blocks: Vec::new(),
        default_block: (block_size > 0).then_some(BufferBinding {
            binding: ResourceBinding { group: 0, binding: 0 },
            size: block_size,
            stages: StageMask::BOTH,
        }),
        fragment_outputs: vec![FragmentOutput {
            name: "gl_FragColor".into(),
            ty: GlType::FloatVec4,
            array_size: 1,
            location: 0,
            index: 0,
            ..Default::default()
        }],
        ..Default::default()
    }
}

pub fn install(ctx: &mut Context, program: LinkedProgram) -> u32 {
    let p = ctx.create_program();
    ctx.install_linked_program(p, program);
    if ctx.get_programiv(p, gl::LINK_STATUS) != Some(1) {
        panic!("link failed: {:?}", ctx.get_program_info_log(p));
    }
    ctx.use_program(p);
    p
}

pub const FIXUP: &str = r#"
fn fixup(p: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(p.x, -p.y, (p.z + p.w) * 0.5, p.w);
}
"#;

/// `attribute vec4 a_position; uniform vec4 u_color;` drawing `u_color`.
pub fn solid_program(ctx: &mut Context) -> u32 {
    let src = format!(
        "{FIXUP}
struct U {{ color: vec4<f32> }}
@group(0) @binding(0) var<uniform> u: U;
@vertex fn vs(@location(0) pos: vec4<f32>) -> @builtin(position) vec4<f32> {{ return fixup(pos); }}
@fragment fn fs() -> @location(0) vec4<f32> {{ return u.color; }}
"
    );
    install(
        ctx,
        linked(
            &src,
            vec![attribute("a_position", GlType::FloatVec4, 0)],
            vec![uniform("u_color", GlType::FloatVec4, 0, 0)],
            16,
        ),
    )
}

/// `attribute vec4 a_position; attribute vec4 a_color;` drawing the
/// interpolated colour.
pub fn color_program(ctx: &mut Context) -> u32 {
    let src = format!(
        "{FIXUP}
struct V {{ @builtin(position) pos: vec4<f32>, @location(0) color: vec4<f32> }}
@vertex fn vs(@location(0) pos: vec4<f32>, @location(1) color: vec4<f32>) -> V {{ return V(fixup(pos), color); }}
@fragment fn fs(v: V) -> @location(0) vec4<f32> {{ return v.color; }}
"
    );
    install(
        ctx,
        linked(
            &src,
            vec![
                attribute("a_position", GlType::FloatVec4, 0),
                attribute("a_color", GlType::FloatVec4, 1),
            ],
            Vec::new(),
            0,
        ),
    )
}

/// `attribute vec4 a_position; attribute vec2 a_uv; uniform sampler2D u_tex;`
pub fn texture_program(ctx: &mut Context) -> u32 {
    let src = format!(
        "{FIXUP}
struct V {{ @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }}
@group(0) @binding(1) var t: texture_2d<f32>;
@group(0) @binding(2) var s: sampler;
@vertex fn vs(@location(0) pos: vec4<f32>, @location(1) uv: vec2<f32>) -> V {{ return V(fixup(pos), uv); }}
@fragment fn fs(v: V) -> @location(0) vec4<f32> {{ return textureSample(t, s, v.uv); }}
"
    );
    install(
        ctx,
        linked(
            &src,
            vec![
                attribute("a_position", GlType::FloatVec4, 0),
                attribute("a_uv", GlType::FloatVec2, 1),
            ],
            vec![sampler("u_tex", GlType::Sampler2D, 0, 1, 2)],
            0,
        ),
    )
}

/// Full-viewport quad as a triangle strip: x, y, u, v.
pub const QUAD: [f32; 16] = [
    -1.0, -1.0, 0.0, 0.0, //
    1.0, -1.0, 1.0, 0.0, //
    -1.0, 1.0, 0.0, 1.0, //
    1.0, 1.0, 1.0, 1.0,
];

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_ne_bytes()).collect()
}

/// Creates an ARRAY_BUFFER with `data` and leaves it bound.
pub fn array_buffer(ctx: &mut Context, data: &[f32]) -> u32 {
    let mut b = [0];
    ctx.gen_buffers(1, &mut b);
    ctx.bind_buffer(gl::ARRAY_BUFFER, b[0]);
    let bytes = f32_bytes(data);
    ctx.buffer_data(gl::ARRAY_BUFFER, bytes.len() as isize, Some(&bytes), gl::STATIC_DRAW);
    b[0]
}

/// Draws `QUAD` with position at location 0 and uv at location 1.
pub fn draw_quad(ctx: &mut Context) {
    array_buffer(ctx, &QUAD);
    ctx.enable_vertex_attrib_array(0);
    ctx.vertex_attrib_pointer(0, 2, gl::FLOAT, false, 16, 0);
    ctx.enable_vertex_attrib_array(1);
    ctx.vertex_attrib_pointer(1, 2, gl::FLOAT, false, 16, 8);
    ctx.draw_arrays(gl::TRIANGLE_STRIP, 0, 4);
}

pub fn pixel(ctx: &mut Context, x: i32, y: i32) -> [u8; 4] {
    let mut p = [0u8; 4];
    ctx.read_pixels(x, y, 1, 1, gl::RGBA, gl::UNSIGNED_BYTE, &mut p);
    p
}

pub fn read_all(ctx: &mut Context, w: i32, h: i32) -> Vec<u8> {
    let mut p = vec![0u8; (w * h * 4) as usize];
    ctx.read_pixels(0, 0, w, h, gl::RGBA, gl::UNSIGNED_BYTE, &mut p);
    p
}

pub fn close(a: [u8; 4], b: [u8; 4], tol: u8) -> bool {
    a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= tol)
}

#[track_caller]
pub fn assert_px(ctx: &mut Context, x: i32, y: i32, expected: [u8; 4], tol: u8) {
    let p = pixel(ctx, x, y);
    assert!(close(p, expected, tol), "pixel ({x}, {y}) = {p:?}, expected {expected:?}");
}

/// Compiles and links GLSL ES through the real frontend (`gl-wgpu-glsl`),
/// binding `attribs` in order from location 0, and makes it current.
pub fn glsl_program(ctx: &mut Context, vs: &str, fs: &str, attribs: &[&str]) -> u32 {
    let p = ctx.create_program();
    for (ty, src) in [(gl::VERTEX_SHADER, vs), (gl::FRAGMENT_SHADER, fs)] {
        let s = ctx.create_shader(ty);
        ctx.shader_source(s, 1, &[src.as_bytes()]);
        ctx.compile_shader(s);
        if ctx.get_shaderiv(s, gl::COMPILE_STATUS) != Some(1) {
            panic!("compile failed: {:?}", ctx.get_shader_info_log(s));
        }
        ctx.attach_shader(p, s);
        ctx.delete_shader(s);
    }
    for (i, a) in attribs.iter().enumerate() {
        ctx.bind_attrib_location(p, i as u32, a);
    }
    ctx.link_program(p);
    if ctx.get_programiv(p, gl::LINK_STATUS) != Some(1) {
        panic!("link failed: {:?}", ctx.get_program_info_log(p));
    }
    ctx.use_program(p);
    p
}
