# Design

How gl-wgpu is put together, and the decisions behind it. What wgpu and naga
cannot express, and how each gap is handled, is in
[limitations.md](limitations.md).

## Goal

Firefox runs WebRender and WebGL through ANGLE, which translates OpenGL ES and
GLSL ES to D3D11. This prototype asks whether a Rust implementation of
OpenGL ES on top of wgpu could take ANGLE's place.

The prototype has two halves:

- An **API layer** that implements the OpenGL ES state machine and object model
  and translates it to wgpu.
- A **shader pipeline** with a new GLSL ES frontend that lowers to naga IR. We
  are deliberately not using naga's existing `glsl-in` frontend.

The first success criterion is **conformance**. Performance against ANGLE is a
later milestone and must not shape early design beyond avoiding obvious dead
ends.

## Decisions

| Topic | Decision |
|---|---|
| Target spec | OpenGL ES 3.0 with GLSL ES 3.00 and 1.00 (the WebGL2 and WebGL1 base). Designed for the complete spec from the start. |
| WebRender | One conformant ES 3.0 client among others. Nothing specific to WebRender, its shader preprocessing, desktop GLSL (`#version 150`) or SWGL's dialect goes into the implementation. |
| Extensions | Only registered Khronos/ANGLE extensions, each implemented to its spec and advertised through `GL_EXTENSIONS`. Unimplemented extensions are simply not advertised. |
| wgpu surface | The `wgpu` crate and `naga` from git, pinned to rev `bce463b5194ae1b28e05c1b7afc90af586df9210` of https://github.com/gfx-rs/wgpu, the revision Firefox vendors (`gfx/wgpu_bindings/Cargo.toml` there), so that findings about wgpu limitations hold for what Firefox ships. All wgpu calls sit behind one internal module so a later port to `wgpu-core` is mechanical. |
| Native wgpu features | Allowed. The baseline is the WebGPU spec; each native-only feature is checked on the adapter at context creation and has a fallback (emulate, or do not advertise the GL extension). Every one used is recorded in [limitations.md](limitations.md). |
| Shader output | A `naga::Module` handed straight to wgpu. No WGSL text round trip. |
| Security transforms | ANGLE's WebGL hardening passes (loop limits, index clamping, variable initialisation) are out of scope, but the frontend must have a pass slot between semantic analysis and lowering where they would go. |
| Success | Conformance pass rates. Performance is deferred. |

## Non-goals for the prototype

- Integration into Gecko's `GLContext`, the GPU process or the Firefox build.
- Desktop OpenGL, GLSL above ES 3.00, and OpenGL ES 3.1+ (compute, SSBOs).
- Running on a browser's WebGPU from wasm.
- Performance tuning and frame-time parity with ANGLE.
- Presenting to a native window. Offscreen (pbuffer or FBO) rendering is enough.

## Architecture

```
  dEQP / wrench / (later) Gecko GLContext
              |
   +----------v-----------+
   | gl-wgpu-egl          |  C ABI: GLES2/3 entry points + minimal EGL
   +----------+-----------+
              |
   +----------v-----------+     +---------------------+
   | gl-wgpu-core         |---->| gl-wgpu-glsl        |
   | contexts, objects,   |     | preprocess, parse,  |
   | state, validation,   |     | check, link, lower  |
   | translation to wgpu  |     | to naga IR          |
   +----------+-----------+     +---------------------+
              |
       wgpu (git bce463b)
```

Crates:

| Crate | Contents |
|---|---|
| `gl-wgpu-glsl` | GLSL ES frontend and linker. Depends on `naga` only, not on `wgpu`. |
| `gl-wgpu-core` | GL contexts, object model, state tracking, validation and error generation, translation to wgpu. Safe Rust API mirroring the GL entry points. |
| `gl-wgpu-egl` | `cdylib` exporting the GLES C ABI and a minimal EGL. Thin over `gl-wgpu-core`. |
| `gl-wgpu-gleam` | Optional adapter implementing `gleam::Gl`, for wrench. Thin over `gl-wgpu-core`. |
| `shader-cases` | Test tool: parses dEQP `.test` files and runs them against `gl-wgpu-glsl` on wgpu directly. |

### Shader pipeline (`gl-wgpu-glsl`)

Stages:

1. **Preprocessor.** `#version`, `#extension`, `#define`, conditionals,
   `#line`, `#pragma`, per the GLSL ES spec.
2. **Parser.** GLSL ES 1.00 and 3.00 grammars to an AST with source spans.
3. **Semantic analysis.** Types, scoping, overload resolution, constant
   expressions, precision qualifiers, l-value rules, built-ins per version and
   stage, and the spec's compile-time errors. Produces a typed IR.
4. **Pass slot.** Typed IR to typed IR. Empty in the prototype; this is where
   WebGL hardening would go.
5. **Link.** Operates on one vertex and one fragment shader:
   - match varyings by name, type and qualifiers, and assign locations
   - merge uniforms across stages and check they agree
   - assign attribute locations, honouring `glBindAttribLocation` and
     `layout(location)`
   - pack loose (non-block) uniforms into a generated uniform buffer and record
     each uniform's offset
   - split each GLSL combined sampler into a texture binding and a sampler
     binding
   - assign bind groups and binding numbers
   - produce reflection data and the link info log
6. **Lowering.** Typed IR plus link result to one `naga::Module` per stage.
   Emits the clip-space fix-up (GL's -1..1 depth to wgpu's 0..1, and the Y
   convention described under the API layer) at the end of the vertex entry point.

Requirements that differ from naga's `glsl-in`:

- GLSL ES 1.00 and 3.00 are the primary dialects, not Vulkan-flavoured GLSL.
- Errors must be spec-accurate enough to pass dEQP's negative cases; a shader
  the spec rejects must be rejected with an info log.
- Linking and reflection are part of the frontend.

### API layer (`gl-wgpu-core`)

GL is a mutable state machine with no render passes; wgpu has immutable
pipelines, bind groups and explicit passes. The layer tracks GL state eagerly
and converts lazily at draw, clear, read and flush points.

The design problems, roughly in order of risk:

- **Render pass inference.** Open a pass on the first draw or clear to a
  framebuffer; close it on framebuffer change, readback, texture use as a
  source, `glFlush`/`glFinish` and swap. Fold `glClear` into load ops where
  possible. Scissored or masked clears become draws.
- **Pipeline cache.** Key on program, vertex layout, primitive type, blend,
  depth/stencil, cull, colour mask, attachment formats and sample count.
- **Uniforms.** `glUniform*` writes into the program's CPU-side copy of the
  generated uniform buffer; upload dirty ranges before draw.
- **Textures.** `glTexImage2D` can redefine any level at any time; wgpu
  textures are immutable in shape. Needs completeness tracking and lazy
  (re)allocation. Formats with no wgpu equivalent (RGB8, luminance, alpha,
  luminance-alpha) are emulated with wider formats.
- **Synchronous operations.** `glReadPixels`, `glMapBufferRange` and
  `glFinish` are synchronous; implement by submitting and blocking on device
  poll.
- **Coordinate conventions.** GL's framebuffer origin is bottom-left and clip
  depth is -1..1. GL window row 0
  is stored as wgpu texture row 0 for every framebuffer, including the
  default one. The frontend always negates clip-space Y and remaps depth at
  the end of the vertex entry point; the API layer inverts the front-face
  winding and flips only at present. Viewport, scissor, `gl_FragCoord`,
  derivatives, `glReadPixels` and texture uploads then need no adjustment and
  no per-draw flip state crosses the contract.
- **Missing primitives and formats.** Triangle fans and line loops (rewrite
  index buffers), `GL_UNSIGNED_BYTE` indices (widen), vertex formats wgpu
  lacks (convert on upload), `gl_PointSize` (wgpu points are one pixel; needs
  instanced quads), wide lines.
- **Error semantics.** Every entry point validates and records `glGetError`
  codes per spec. No GL-visible error may surface as a wgpu validation error
  or panic.
- **ES 3.0 additions.** UBOs, instancing, MRT, 3D and array textures, integer
  formats, samplers, sync objects, occlusion queries, PBOs, and transform
  feedback. Transform feedback has no wgpu equivalent and needs emulation;
  design it last.

## The contract between the two crates

The `rev N` notes mark the revision in which a field was added. The real
definitions are in `glsl/src/lib.rs`, `glsl/src/options.rs` and
`glsl/src/reflect.rs`. Summary:

```rust
// gl-wgpu-glsl
pub enum Stage { Vertex, Fragment }
pub enum ShaderVersion { Es100, Es300 }

pub enum Extension { OesStandardDerivatives, ExtShaderTextureLod, ExtFragDepth,
    ExtDrawBuffers, OesEglImageExternal, OesEglImageExternalEssl3,
    ExtBlendFuncExtended }                  // name() / from_name() give GL_* names
pub struct ExtensionSet { .. }              // insert/remove/contains/iter
pub struct BuiltinLimits { max_vertex_attribs, .., min/max_program_texel_offset,
    max_dual_source_draw_buffers }          // gl_Max*; Default = ES 3.0 minimums

pub struct CompileOptions { pub extensions: ExtensionSet, pub limits: BuiltinLimits,
    pub mode: SpecMode }                    // rev 2
pub enum SpecMode { Es, WebGl }             // rev 2, default Es: which spec's rules apply
                                            // where ES and WebGL differ (see Design decisions)

/// glCompileShader. CompiledShader is opaque: stage(), version(), info_log().
pub fn compile(stage: Stage, source: &str, opts: &CompileOptions)
    -> Result<CompiledShader, CompileError>;

pub struct LinkLimits { max_*_uniform_blocks, max_uniform_block_size,
    max_transform_feedback_*,
    max_vertex_attribs, max_varying_vectors, max_draw_buffers, // rev 2: these three (16, 15, 4)
    max_dual_source_draw_buffers }          // rev 4 (1)
                                            // Default = ES 3.0 minimums
pub enum TransformFeedbackMode { Interleaved, Separate }
pub struct TransformFeedbackSpec<'a> { pub varyings: &'a [String], pub mode: TransformFeedbackMode }

pub struct LinkOptions<'a> {
    pub attrib_bindings: &'a [(String, u32)],     // glBindAttribLocation
    pub frag_data_bindings: &'a [(String, u32, u32)], // rev 4: (name, location, index),
                                                  // glBindFragDataLocationIndexedEXT
    pub transform_feedback: Option<TransformFeedbackSpec<'a>>,
    pub limits: LinkLimits,
    pub forbid_attribute_aliasing: bool,          // rev 2: true = WebGL rule; default false = ES
}

/// glLinkProgram.
pub fn link(vs: &CompiledShader, fs: &CompiledShader, opts: &LinkOptions)
    -> Result<LinkedProgram, LinkError>;

pub struct LinkedProgram {
    pub vertex: naga::Module,
    pub fragment: naga::Module,
    pub vertex_entry: String,
    pub fragment_entry: String,
    pub attributes: Vec<Attribute>,          // name, ty: GlType, array_size, location
    pub uniforms: Vec<Uniform>,              // default-block uniforms only
    pub uniform_blocks: Vec<UniformBlock>,   // name, data_size, members, binding, stages
    pub default_block: Option<BufferBinding>,// binding, size, stages
    pub fragment_outputs: Vec<FragmentOutput>, // name, ty, array_size, location, index
    pub transform_feedback_varyings: Vec<TransformFeedbackVarying>,
    pub writes_point_size: bool,
    pub internal: InternalInputs,            // rev 2
    pub has_flat_varyings: bool,             // rev 3
    pub point: Option<PointVariant>,         // rev 3, always Some from link()
    pub transform_feedback: Option<TfVariant>, // rev 3, Some when varyings are captured
    pub info_log: String,
}

// rev 3: extra vertex entry points in `vertex`, sharing `fragment`.
pub struct PointVariant {
    pub vertex_entry: String,              // "vs_point"
    pub params: ResourceBinding,           // uniform array<vec4<f32>, 2>, 32 bytes:
                                           // (1/vp_w, 1/vp_h, min_size, max_size), (sx, sy, ox, oy)
    pub point_coord_location: Option<u32>, // varying carrying gl_PointCoord, if the FS uses it
}
pub struct TfVariant {
    pub vertex_entry: String,              // "vs_tf"
    pub buffers: Vec<TfBuffer>,            // 1 (interleaved) or one per varying (separate)
    pub params: ResourceBinding,           // uniform array<vec4<u32>, 2>, 32 bytes:
                                           // (first, count, first_instance, limit), (base[0..4]) in words
}
pub struct TfBuffer { pub binding: ResourceBinding, pub stride: u32 } // storage array<u32>, rw;
                                           // stride in bytes per captured vertex

// rev 2: not GL uniforms; never in `uniforms`, take no GL locations.
pub struct InternalInputs {
    pub depth_range: Option<u32>,  // default-block byte offset of f32 near, far, far - near
}                                  // when a stage uses gl_DepthRange
pub const DEPTH_SIGN_CONSTANT: &str = "gl_wgpu_depth_sign"; // f32 naga Override, default 1.0

pub struct Uniform { pub name: String, pub ty: GlType, pub array_size: u32,
    pub location: u32,                       // element i at location + i
    pub storage: UniformStorage, pub stages: StageMask }
pub enum UniformStorage {
    DefaultBlock { offset: u32, array_stride: u32, matrix_stride: u32 },
    Sampler { slots: Vec<SamplerSlot> },     // one per array element
}
pub struct SamplerSlot { pub texture: ResourceBinding, pub sampler: ResourceBinding }
pub struct ResourceBinding { pub group: u32, pub binding: u32 }
pub struct UniformBlockMember { name, ty, array_size, offset, array_stride,
    matrix_stride, row_major }
pub enum GlType { Float, FloatVec2, .., SamplerExternalOes } // gl_enum(), glsl_name(),
                                             // shape(), scalar_kind(), sampler_info()
pub struct StageMask(..)                     // VERTEX, FRAGMENT, BOTH
```

Conventions the two sides rely on:

- An attribute's GL location is its naga `@location`; a matrix takes one
  location per column.
- Default-block uniforms are listed one entry per leaf (`s.f`, `s[1].f`);
  arrays of basic types are one entry named `a[0]`. Bools in the default block
  are 32-bit 0/1, and matrices are column major.
- Uniform-block members appear only under their block. The API layer merges
  them into the `glGetActiveUniform` list. Each element of a block array is
  its own `UniformBlock` named `B[i]`.
- `array_size` is 1 for non-arrays everywhere in the reflection (rev 2).
  Rev 3: `is_array: bool` beside every `array_size` (`Attribute`, `Uniform`,
  `UniformBlockMember`, `FragmentOutput`, `TransformFeedbackVarying`) is true
  for any declared array, `T x[1]` included; such uniforms and members are
  named `x[0]` and have their real `array_stride`, and `GL_UNIFORM_ARRAY_STRIDE`
  and the `[0]` naming rule must key on it, not on `array_size > 1`. All
  reflection records derive `Default`; build them with `..Default::default()`.
- Depth range (rev 2). Every vertex module ends with
  `z' = (w + s * z) / 2`, `s` = the pipeline-overridable constant
  `DEPTH_SIGN_CONSTANT` (default 1.0). For `glDepthRangef(n, f)` the API layer
  clamps n and f to [0, 1]; if `n <= f` it uses viewport depth `n..f` and
  `s = 1`; if `n > f` it uses viewport depth `f..n` and sets `s = -1.0` in
  `PipelineCompilationOptions::constants` (so the sign is a pipeline-key bit).
  Window z is then `n + (f - n)(z_ndc + 1)/2` in both cases, `gl_FragCoord.z`
  included. Clipping is unchanged: `0 <= z' <= w` is `-w <= z <= w` for either
  sign. Polygon offset needs no change: the bias is added to window z after the
  viewport in both GL and wgpu, and the slope term uses `|dz|`. When
  `internal.depth_range` is `Some(off)`, write the (clamped) `near, far,
  far - near` as three f32 at `off` in the default block buffer; this can make
  a default block exist for a program with no uniforms. A constant was chosen
  over a uniform for the sign so programs without uniforms need no buffer.
- Attribute aliasing (rev 2). Unless `forbid_attribute_aliasing`, several
  active attributes may share a location (ES 2.0 2.10.4); `attributes` then
  lists each with the shared location, and the vertex module has one input per
  location. The API layer needs nothing special.
- Flat varyings (rev 3). Flat inputs use `@interpolate(flat, first)`; GL
  takes the last vertex. `has_flat_varyings` is set when any varying the
  fragment shader reads is flat (explicitly or by being an integer); the API
  layer then needs last-vertex provoking or index rotation
  ([limitations.md](limitations.md)).
- Points (rev 3). `vs_point` draws a point as a quad: `TriangleStrip`,
  vertices `0..4`, instances `first..first + count`, every vertex buffer
  stepped per instance; `gl_VertexID` = instance index, `gl_InstanceID` = 0.
  The quad is `clamp(gl_PointSize, min, max)` pixels (1.0 when not written),
  built in GL clip space before the Y/depth fix-up and dropped entirely when
  the centre is outside the near/far planes only (x/y are not clipped by the
  centre; dEQP `clipping.point.*` expects points just outside the viewport to
  leave fragments inside it, and its reference renderer, `rrRenderer.cpp`
  `clipPrimitives`, clips points by z only and rasterises within the
  viewport). `gl_PointCoord` follows GL (s right,
  t down in window space, i.e. t = 0 at the point's top, which is the higher
  wgpu row index here since GL row 0 is wgpu row 0). Every vertex entry
  writes `point_coord_location` (`(0, 0)` outside `vs_point`), and the linker
  counts it against `max_varying_vectors`. `params` is used only by
  `vs_point`. `params[1]` remaps GL viewport clip space to the wgpu viewport
  actually set and is currently unused (always identity; cleanup: remove it
  and shrink `params` to 16 bytes at the next contract revision if nothing
  else needs it); it was added for a guard band (wgpu viewport = GL viewport
  grown by `max_size / 2` pixels on each side,
  clamped to the target (so generally asymmetric), and passes the remap from
  GL viewport clip space to it, computed from the clamped rectangle:
  `x' = x * sx + w * ox`, `sx = gl_w / vp_w`, `ox = 2 * (gl_cx - vp_cx) /
  vp_w`, likewise y in GL window orientation; identity `(1, 1, 0, 0)`), but
  dEQP's `*_viewport_center`/`*_viewport_corner` cases fail when fragments
  land outside the GL viewport, so the API layer sets the GL viewport and the
  identity remap. The wgpu scissor stays independent: the full target when
  the GL scissor test is off, the GL scissor box when on. The near/far test
  uses the GL position; depth range and `DEPTH_SIGN_CONSTANT` are
  unaffected.
- Transform feedback (rev 3). `vs_tf` has the same outputs as `vs_main` (use
  it with the fragment module, or with no fragment stage for
  `RASTERIZER_DISCARD`) and also stores the captured varyings, needing
  `Features::VERTEX_WRITABLE_STORAGE`. Non-indexed draws only. Capture index
  `i = (instance_index - first_instance) * count + (vertex_index - first)`;
  nothing is stored when `i >= limit`, so the API layer passes `limit` already rounded
  down to whole primitives and to the smallest buffer's remaining space.
  Buffer `b` gets the vertex record at word `base[b] + i * stride[b] / 4`;
  The API layer binds whole buffers and carries the GL offset (any multiple of 4,
  advancing per draw) in `base`, so storage offset alignment never applies.
  Records are GL tightly packed 32-bit words: varyings in the order given,
  matrices by column, arrays by element; `gl_Position` before the fix-up.
  Names may be `v`, `v[i]`, `s.f` and combinations; a whole struct is an
  error. `POINTS` with feedback: the API layer issues a capture-only `vs_tf` draw
  and then the `vs_point` draw, which keeps the variants independent.
- Fragment outputs (rev 3). Every `@location` output of `fs_main` is a
  4-component vector of the output's scalar kind, missing components `0, 0,
  1`, because wgpu rejects colour targets with more channels than the shader
  writes. `FragmentOutput.ty` keeps the GL type; core masks writes from GL
  state.
- Sampler uniforms carry no value. The API layer keeps the texture unit set
  with `glUniform1i` and, at draw time, binds that unit's texture and sampler
  at each `SamplerSlot`.

`CompileError` and `LinkError` carry the info log text. The API layer never
inspects GLSL source.

## Design decisions

| Decision | Reason |
|---|---|
| `wgpu` is built with `default-features = false` and `std`, `vulkan` and `naga-ir` (`parking_lot` until the move to git rev `bce463b`, where the feature no longer exists) | Linux/Vulkan only for now. `naga-ir` is needed for `ShaderSource::Naga`. Add `dx12`/`metal` when other platforms start. |
| `gl-wgpu-core::backend` is the only module that names `wgpu`, and re-exports it | This is the single wgpu choke point. |
| Contract: `default_block_size` is folded into `default_block: Option<BufferBinding>` (which has a `size`) | One source of truth for the generated buffer. |
| Contract: `LinkOptions` gains `limits: LinkLimits` and `transform_feedback` | Link must enforce block-count and size limits, and ES 3.0 requires `glTransformFeedbackVaryings` to take effect at link with link errors for unknown varyings. Adding these later would break the contract. |
| Contract: samplers are reported as one `SamplerSlot` (texture and sampler binding) per array element | Avoids binding arrays (a native-only wgpu feature) and leaves the frontend free to choose groups and bindings. |
| Contract: `LinkedProgram` gains `transform_feedback_varyings` and `writes_point_size` | The API layer needs both to emulate transform feedback and `gl_PointSize` without inspecting GLSL. |
| Contract: `FragmentOutput.index` | Dual-source blending (`GL_EXT_blend_func_extended`, wgpu `DUAL_SOURCE_BLENDING`). Rev 4 adds the index to `frag_data_bindings` and `LinkLimits::max_dual_source_draw_buffers`. |
| `shader-cases` has a hand-written parser with no dependencies, following `glsShaderLibrary.js` token for token | It is the reference for this dialect, and its grammar is small. |
| `shader-cases::specialize` reproduces `glsShaderLibraryCase.js` template expansion byte for byte, including the generated companion shaders for `both` cases | The frontend is tested against exactly what the WebGL runner compiles. Like the reference, expansion uses only the first `values` block, while rendering iterates over all blocks. `#extension` injection from requirements is not ported because no file in the corpus has requirements. |
| `gl-wgpu-egl` is built as `cdylib` and `rlib` | Workspace tests and other crates can link it. |
| `gl-wgpu-gleam` depends on `gleam = "0.16"` | The version wrench pins. |
| `gl-wgpu-core` API: one `Context` method per GL entry point (snake_case, no `gl` prefix), GL-typed arguments, count + slice for arrays, `Vec`/`Option` returns for `glGet*`, `usize` offsets or client addresses for pointers with client memory read through a `ClientMemory` trait. Conventions in `core/API.md`. | Safe Rust API that a C ABI layer maps one-to-one; all validation stays in core. |
| Core render pass inference: a pass is open per target (attachments + formats); a target switch, copy, readback or queue write to a resource in the open encoder ends it. Full-target clears (no scissor, full masks) become pending load ops; partial clears are drawn as quads in the current pass. | Few passes for clear-then-draw sequences without client hints. |
| Core state: GL state is stored eagerly; pipelines are created at draw time from a key (program, vertex layouts, raster/blend/depth-stencil state, target formats) and cached. Bind groups are built per draw; the default block is snapshotted into a per-submission transient arena. | Simple and correct first; per-draw bind groups are the known cost. |
| Core textures: per-level image definitions; one wgpu texture holds a full mip chain from level 0, levels that do not fit live in orphan textures and are consolidated when the texture is sampled while complete. All ES 2.0 colour formats are stored as RGBA8 (luminance/alpha swizzled on upload, RGB forced alpha 1 and alpha write-masked). Incomplete textures sample `(0,0,0,1)`. `copyTexImage` goes through a CPU readback; `generateMipmap` blits with a linear filter. | No native swizzle or format reinterpretation needed. |
| Core vertex input: float data with 4-byte aligned offset/stride is fetched directly; everything else (bytes, shorts, fixed, unaligned) is converted on the CPU to `Float32xN` for the referenced vertex range. Constant attributes use one stride-0 slot. Fans and loops are rewritten to lists/strips on the CPU. Client-side arrays are supported through `ClientMemory`. | Covers ES 2.0 without native features. |
| Core coordinates: GL row 0 is wgpu texture row 0; viewport, scissor and readPixels pass through unflipped; the frontend negates clip Y, so core inverts `front_face`. The default framebuffer is flipped only by `swap_buffers` into the front buffer. | One flip at present. Verified by orientation, `gl_FragCoord` and `gl_FrontFacing` tests. |
| Core errors: entry points never panic and never reach wgpu with invalid input; wgpu validation scopes around pipeline/bind-group creation turn residual failures into link failures or skipped draws counted in `internal_errors()`. Tests assert no GL error, no scope error and no uncaptured error. | GL error semantics without wgpu device loss. |
| Core `FRAMEBUFFER_UNSUPPORTED` when depth and stencil attachments are different objects | wgpu has a single depth-stencil attachment. |
| Core extensions: `GL_OES_packed_depth_stencil`, `GL_OES_rgb8_rgba8`, `GL_EXT_texture_format_BGRA8888`, `GL_EXT_debug_marker` (plus `GL_EXT_blend_func_extended` with `DUAL_SOURCE_BLENDING`) | All map to RGBA8/D24S8 storage or no-ops; dEQP's format tables only treat RGB/RGBA8 textures as colour-renderable with `OES_rgb8_rgba8`. |
| Core contract use: `CompileOptions`/`LinkOptions`/`LinkLimits` built with `..Default::default()`; link limits from the context's caps; `Context::set_compile_options_hook` lets an embedder change compile options (WebGL mode). Aliased attributes: one vertex input per location. Deleted objects still attached keep reporting their former name. | Additive contract fields do not break core; ES 2.0 object-lifetime and aliasing rules. |
| `shader-cases run` executes each case instance in worker subprocesses (per-case timeout, crash isolation) and draws with wgpu directly from `LinkedProgram`, not through `gl-wgpu-core` | Tests the frontend alone, matching `glsShaderLibraryCase.js` (128x100 viewport, exact white check on x 1..127, y 1..99). |
| `gl-wgpu-egl` exports EGL 1.4 plus client extension `EGL_KHR_client_get_all_proc_addresses` and display extensions `EGL_KHR_get_all_proc_addresses`, `EGL_KHR_create_context`, `EGL_KHR_surfaceless_context`; pbuffer configs only | What the dEQP surfaceless platform needs (see below). ES 3.0 entry points with no core method are exported and set `GL_INVALID_OPERATION`. |
| GLSL frontend: hand-written lexer, preprocessor and recursive-descent parser (no parser generator, no `pp-rs`/`glsl` crates) | The ES grammar is small; the hard parts (version-dependent keywords and reserved words, typename/identifier ambiguity with scoped struct names, `#line`/`__LINE__` semantics, exact error positions) are easier to get spec-accurate by hand, and it adds no dependencies to vendor. |
| GLSL frontend pipeline: preprocess -> parse (AST) -> sema (typed IR `tir`, constants folded) -> passes (identity, `passes::Pass` trait is the extension point) -> link -> lower to `naga::Module`. Compile keeps the typed IR; naga is only produced at link. | Lowering needs link results (locations, bindings, default block layout). |
| Default uniform block and uniform blocks use std140, realised with padded naga types: bool as u32, scalars/vec2/vec3 in arrays as vec4 elements, matCx2 as `array<vec4, C>`, row-major matrices stored transposed, structs with explicit member offsets; samplers take no space. Loads convert back to natural types. | One layout rule for both block kinds, naga `Uniform` space rules satisfied, and offsets in reflection come from the same function (`layout.rs`) the lowering uses. |
| Bindings: everything in group 0. Binding 0 is the default block (if any), then each uniform block element, then a texture binding and a sampler binding per sampler leaf (array elements and struct members expanded). Both stage modules use identical bindings. | Single bind group layout per program, no binding arrays. |
| Uniform GL locations: sequential over active leaves, an array of N basic elements takes N locations. Active = statically used in either stage. Uniform blocks: all declared blocks are reported. | |
| Varyings: matched by name; active when statically used by the fragment shader; flattened to one `@location` per scalar/vector (matrices per column, arrays per element, structs per field), assigned in fragment declaration order. At most 15 locations (no GL-style packing). | |
| Entry points (`vs_main`/`fs_main`) wrap GLSL `main`: inputs and built-ins are copied to private globals, global initialisers run, `main` is called, outputs are built from private globals. Vertex output position is `(x, -y, (z + w) / 2, w)`; invariance from `invariant gl_Position` or `STDGL invariant(all)`. | Keeps user functions free of IO plumbing; GL clip convention as described under the API layer. |
| `out`/`inout` arguments are passed as pointers to temporaries and written back after the call (copy-in/copy-out, so swizzled and indexed l-values work); sampler parameters become texture + sampler arguments. Short-circuit `&&`/`||` and `?:` with side effects become `If` + temporary. | GL semantics, and naga pointer rules. |
| `layout(packed)` uniform blocks are a compile error in `SpecMode::WebGl` only; in `Es` they are laid out as std140 and a packed/shared mismatch between stages fails at link. | WebGL 2 does not support `packed`; native dEQP expects the link failure. |
| ESSL 1.00 Appendix A is enforced in `SpecMode::WebGl` only: no `while`/`do`; `for` must be `for (int|float i = const; i relop const; i++ / i-- / i += const / i -= const)`; the index may not be assigned, incremented or passed as `out`/`inout` in the body; indexing must use constant-index-expressions (constants, loop indices and expressions of them) except uniform (non-sampler) arrays in vertex shaders. In `Es` mode general loops and dynamic indexing are accepted. Precision qualifiers are checked syntactically (default precision required for float in fragment shaders) and must match across stages for uniforms; they do not affect code. | Appendix A is optional for conformance. |
| Contract revision 2: `LinkLimits.max_vertex_attribs/max_varying_vectors/max_draw_buffers`; `LinkOptions.forbid_attribute_aliasing`; `LinkedProgram.internal: InternalInputs { depth_range }`; `DEPTH_SIGN_CONSTANT` override in every vertex module; `array_size` = 1 for non-arrays. The contract section says what the API layer must do. | Removes hard-coded limits, makes reversed depth ranges and `gl_DepthRange` work without inspecting GLSL, allows ES attribute aliasing. |
| Contract revision 2, second part: `CompileOptions.mode: SpecMode { Es, WebGl }` (default `Es`). Gated on `WebGl`, everything else follows ES: (1) `defined` produced by macro expansion in `#if` is an error (ES: evaluated, and the operand of `defined` and `defined` itself are never macro-expanded inside `#if`); (2) `#define defined`/`#undef defined` are errors (ES: allowed); (3) `layout(packed)` is a compile error (ES: link-time mismatch check); (4) `image1DShadow`, `image2DShadow`, `image1DArrayShadow`, `image2DArrayShadow` are reserved in ESSL 3.00 (ES: ordinary identifiers); (5) ESSL 1.00 Appendix A is enforced. Found by running the WebGL port and the VK-GL-CTS originals of the shader library side by side; no other expectation differs. Attribute aliasing is separate (`LinkOptions.forbid_attribute_aliasing`). | WebGL and native dEQP expect opposite results for these cases. |
| `shader-cases run --spec <es|webgl>` (default `webgl`, since the in-tree corpus is the WebGL port; workers inherit it through `SHADER_CASES_SPEC`). The runner parses VK-GL-CTS `require` lines (not checked), binds deterministic 2x2 two-level textures per sampler slot (texel contents documented on `Gpu::dummy_texture`), and sets `uniform` values on uniform-block members by name. Value cases for lowering, textures, sampler arrays and struct/array sampler arguments, uniform blocks and row-major matrices live in `shader-cases/cases/` (run them explicitly: `shader-cases run shader-cases/cases`). | Lets the VK-GL-CTS `.test` files run in ES mode, and lets value cases check texture sampling and uniform blocks. |
| Frontend details: attribute aliasing (one vertex input per location, vec4 when aliased, ES 1.00 only); `if` with a constant condition is folded before static use, so attributes used only in `if (0 != 0)` are inactive; `refract` folds; structs and arrays containing samplers can be function arguments (data part plus one texture/sampler argument pair per sampler leaf); in ESSL 1.00 a function body is a scope nested in the parameter scope; `#extension` after non-preprocessor tokens fails in both versions; `__FILE__` follows `#line`. | dEQP-GLES2 attribute_location and shaders failures. |
| Point clipping follows dEQP, not the ES spec text. ES 2.0/3.0 say a point outside the clip volume is discarded; dEQP's reference renderer (`framework/referencerenderer/rrRenderer.cpp`, `clipPrimitives` for points: "(Wide) point clipping is done in the rasterization phase") clips points only against near/far and rasterises within viewport ∩ buffer, and `modules/gles3/functional/es3fClippingTests.cpp` (`viewportTestPoints`: "outside the viewport, wide points have fragments in the viewport") expects wide points whose centres are outside the viewport to leave fragments inside it, while fragments outside the viewport count as faulty. So `vs_point` discards only outside near/far and the wgpu viewport equals the GL viewport. | dEQP conformance is the success criterion. A centre clip failed `wide_point_clip*`; a guard band failed `*_viewport_center/corner`. |
| Transform feedback via `vs_tf` (vertex shader writes storage, design (a)) rather than a compute pass | One draw both captures and rasterises; no second run of the vertex shader. Verified on RADV by `shader-cases/tests/variants.rs` (record layout, `base`, `limit`). ES 3.0 only allows `glDrawArrays[Instanced]` with a primitive mode matching `glBeginTransformFeedback` (`POINTS`, `LINES`, `TRIANGLES`) while feedback is active and not paused (ES 3.0 transform feedback primitive capture rules; the section number has not been checked against the spec), so the variant needs no index or strip handling. |
| Design (b), not built: `cs_tf` compute entry point for adapters without `VERTEX_WRITABLE_STORAGE` | A compute module generated from the same vertex `main` with vertex inputs read from storage buffers (one per GL vertex binding, with the attribute format, stride and offset passed in a params buffer and decoded in the shader), `gl_VertexID`/`gl_InstanceID` from the global invocation id over `count x instances`, same capture layout and `limit`/`base` rules as `vs_tf`. The draw then runs `vs_main` normally (or not at all under `RASTERIZER_DISCARD`). Cost: vertex format decoding in the shader and running the vertex shader twice. |
| Frontend constant folding and lowering details: constant folding of `mix` with bool selectors, the pack/unpack family, derivatives (0), `determinant`/`inverse` of any size and `outerProduct`; unsigned negation lowered as `0 - x` (naga rejects `Negate` on u32); the texel-offset constant check looked at the wrong argument (every `*Offset` call with a non-constant coordinate failed to compile). Value cases in `shader-cases/cases/es3_builtins.test` and `es3_constants.test`. | |

## How dEQP runs against the library

Verified in VK-GL-CTS `opengl-es-cts-3.2.14.1` (commit 067e8832). The stock
`surfaceless` target is enough; no custom dEQP platform is needed.

- Build: `targets/surfaceless/surfaceless.cmake` needs `GLES2/gl2.h`,
  `GLES3/gl3.h` (`find_path`), a `GLESv2` library (`find_library`) and
  `pkg-config egl`, and links all of them into the executable
  (`DEQP_PLATFORM_LIBRARIES`). This machine has no EGL/GLES dev files, so
  the build passes `GLES2_LIBRARIES`, the include paths, an `egl.pc` and
  `-L` pointing at our library and at Khronos headers fetched into
  `.deqp/khronos` (`scripts/deqp.py`).
- Linking: `framework/platform/surfaceless/tcuSurfacelessPlatform.cpp`
  calls `eglChooseConfig`, `eglGetConfigAttrib` and
  `eglCreatePbufferSurface` directly, so those are link-time symbols. The
  rest of EGL goes through `eglw::DefaultLibrary("libEGL.so")`
  (`framework/egl/wrapper/eglwLibrary.cpp`), which `dlopen`s the
  unversioned name `libEGL.so`. `GLES_ALLOW_DIRECT_LINK` is off by default,
  so `glwInitES20Direct` throws; GL core functions are therefore loaded with
  `eglGetProcAddress`, which the platform does only if EGL reports 1.5 or
  the client extension string (`eglQueryString(EGL_NO_DISPLAY,
  EGL_EXTENSIONS)`) contains `EGL_KHR_get_all_proc_addresses` or
  `EGL_KHR_client_get_all_proc_addresses`. Our one `cdylib` serves as
  `libEGL.so` and `libGLESv2.so` via symlinks and `LD_LIBRARY_PATH`;
  glibc maps it once because both names resolve to the same file.
- EGL calls made: `eglGetDisplay(EGL_DEFAULT_DISPLAY)`, `eglInitialize`,
  `eglChooseConfig` (`EGL_RENDERABLE_TYPE` ES2/ES3 bit, `EGL_SURFACE_TYPE`
  `EGL_PBUFFER_BIT` or `EGL_DONT_CARE`, R/G/B/A, depth, stencil and
  `EGL_SAMPLES` sizes, possibly `EGL_DONT_CARE`), `eglGetConfigAttrib` for
  those sizes (first exact match wins), `eglCreatePbufferSurface`
  (`EGL_WIDTH`, `EGL_HEIGHT`), `eglBindAPI(EGL_OPENGL_ES_API)`,
  `eglCreateContext` with `EGL_KHR_create_context` attributes (major,
  minor, flags), `eglMakeCurrent`, `eglGetProcAddress`, `eglGetError`,
  `eglQueryString`, `eglDestroyContext`, `eglTerminate`. No swap: the
  platform's `postIterate` only calls `glFinish`, and tests read back with
  `glReadPixels`.
- Surface types: window is refused by the platform; `pbuffer` (or
  `fbo`) creates a pbuffer; the default (`EGL_DONT_CARE`) makes the
  context current with `EGL_NO_SURFACE`, which needs
  `EGL_KHR_surfaceless_context`. Flags used: `--deqp-surface-type=pbuffer
  --deqp-gl-config-name=rgba8888d24s8ms0 --deqp-surface-width=256
  --deqp-surface-height=256` (without width/height the pbuffer size is -1).
- Shared contexts: only when a test passes a shared context; dEQP-GLES2
  does not in this path.

## Open questions

- How the eventual Gecko hook should look: a new `GLContextProvider`, or
  loading `gl-wgpu-egl` through the existing EGL provider as ANGLE is today.
- Whether the API layer should move from the `wgpu` crate to `wgpu-core`,
  which is what Firefox vendors.
- Windows (D3D12) and macOS (Metal) support. naga's Metal and HLSL backends
  lack `inverse` and `outerProduct`, which the frontend already emulates.
