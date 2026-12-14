# Limitations and test status

What wgpu and naga cannot express directly, how gl-wgpu handles each gap, and
where the conformance suites stand. Everything here was checked against wgpu
git revision `bce463b5194ae1b28e05c1b7afc90af586df9210` on 2026-12-14, on
Mesa 26.2.4 (RADV on an AMD Radeon Pro W7600, and lavapipe). Notes marked
"At bce463b" record a re-check after moving from the wgpu 30.0.2 release to
that revision.

## Native-only and optional wgpu features used

| Feature | GL behaviour it serves | Fallback without it |
|---|---|---|
| `DEPTH32FLOAT_STENCIL8`, requested only when the adapter has it (`device.rs` `wanted_features`) | ES 3.0 `DEPTH32F_STENCIL8` textures and renderbuffers | Stored as `Depth24PlusStencil8`: depth precision drops to 24 bits; `DEPTH_SIZE` still reports 32. At bce463b: unchanged (a WebGPU-spec optional feature, `WEBGPU_FEATURE_DEPTH32FLOAT_STENCIL8`). |
| `RG11B10UFLOAT_RENDERABLE`, requested when the adapter has it | `GL_EXT_color_buffer_float` (R11F_G11F_B10F must be renderable) | The extension is not advertised. The other float formats (R/RG/RGBA 16F and 32F) stay colour-renderable, which is a small deviation from core ES 3.0. 32F targets are never blended (no `EXT_float_blend`). At bce463b: unchanged (WebGPU-spec optional feature). |
| `VERTEX_WRITABLE_STORAGE` (needed by the `vs_tf` entry point) | ES 3.0 transform feedback | Compute variant `cs_tf`, designed, not built (see [design.md](design.md)). **Open:** until it exists, an adapter without the feature cannot offer a conformant ES 3.0 context. At bce463b: still native-only (`FeaturesWGPU`, bit 22, in `wgpu-types/src/features.rs`). |
| `TEXTURE_COMPONENT_SWIZZLE`, requested when the adapter has it (`device.rs` `wanted_features`); a WebGPU-spec optional feature, listed here like the two above. Exists from wgpu rev `bce463b`. | ES 3.0 `TEXTURE_SWIZZLE_R/G/B/A` (sampled views carry the swizzle) | State is stored and queried; sampling ignores it (as before the bump). Vulkan exposes it everywhere except `VK_KHR_portability_subset` without `imageViewFormatSwizzle`. |
| `DUAL_SOURCE_BLENDING`, requested when the adapter has it (WebGPU-spec optional feature) | `GL_EXT_blend_func_extended` | The extension is not advertised (WebRender then draws text with grayscale AA). |

New at bce463b and not used yet: `Features::UNRESTRICTED_BYTES_PER_ROW` (native-only) would let readbacks (`backend/mod.rs`, rows padded to `COPY_BYTES_PER_ROW_ALIGNMENT`) copy tightly packed rows; naga no longer gates `pack2x16float`/`unpack2x16float`, so the frontend's half-float emulation could become a plain `MathFunction` call. Neither workaround was removed. Also new: `DownlevelFlags::ARBITRARY_BINDING_VIEW_DIMENSIONS` (Vulkan has it, so core's 2D-array views of cube textures stay valid; `TextureDescriptor::texture_binding_view_dimension` is passed as `None`).

## wgpu and naga limitations

| Limitation | GL behaviour affected | Workaround or status |
|---|---|---|
| naga/WGSL flat interpolation only has `first`/`either` sampling; WebGPU has no last-vertex provoking convention | GL ES flat varyings take the value of the last (provoking) vertex | Frontend emits `Flat` + `First` and reports `LinkedProgram.has_flat_varyings` (rev 3). When it is set, the API layer draws through an index list in which each primitive's last vertex comes first: triangles `(a, b, c)` -> `(c, a, b)` (a rotation, so winding is kept), lines `(a, b)` -> `(b, a)`, strips/fans/loops expanded to lists first; points need nothing. Non-indexed draws get a generated index buffer. Programs without flat varyings (all of ES 2.0) pay nothing. No shader-side alternative exists in wgpu (no provoking-vertex control, barycentrics or primitive-relative vertex id). **At bce463b:** still present: no provoking-vertex control in `wgpu-types` (`render.rs` `PrimitiveState`) or wgpu-hal Vulkan; naga `Sampling` still has only `First`/`Either` for flat. |
| `Pack2x16float`/`Unpack2x16float` require `SHADER_FLOAT16_IN_FLOAT32`, not in `Capabilities::default()` | `packHalf2x16`/`unpackHalf2x16` | Emulated with integer bit manipulation (round to nearest even, denormals, inf/NaN). **At bce463b: no longer a limitation.** naga's validator no longer gates `pack2x16float`/`unpack2x16float` (the `SHADER_FLOAT16_IN_FLOAT32` check in `valid/expression.rs` is gone; CHANGELOG: "`DownlevelFlags::SHADER_F16_IN_F32` has been removed", #10957). The emulation is kept; it could now be replaced by `Mf::Pack2x16float`/`Unpack2x16float`. |
| `MathFunction::Modf` needs a predeclared result type | `modf` | Lowered as `i = trunc(x); return x - i`. **At bce463b:** still present: `Modf` still returns the predeclared `Modf` result (`proc/overloads/mathfunction.rs`). |
| `MathFunction::Outer` result type has columns and rows swapped in naga (SPIR-V output crashes RADV); `Inverse`/`Outer` have no MSL (and `Inverse` no HLSL) lowering | `outerProduct`, `inverse` | Both emulated: outer product as `C` column multiplies, inverse as adjugate / determinant from scalar cofactors. **At bce463b:** still present and the emulation is still needed: `proc/overloads/mathfunction.rs` `outer()` still types `Outer(vecC, vecR)` as `matCxR` (columns from the first argument), while the SPIR-V backend still emits `OpOuterProduct`, whose result has as many columns as the second argument; MSL still returns `UnsupportedCall` for both `Outer` and `Inverse` (`back/msl/writer.rs`), and HLSL still has both commented out (`back/hlsl/writer.rs`). |
| Integer textures cannot be sampled (only loaded); no sampler for integer formats; `textureLoad` has no cube form | `texture*()` on `isampler*`/`usampler*` | The frontend emulates nearest sampling with `textureLoad`: GL wrap modes (`CLAMP_TO_EDGE`, `REPEAT`, `MIRRORED_REPEAT`, offsets applied before wrapping), level selection per ES 3.0 3.8.10.4 for `NEAREST`/`NEAREST_MIPMAP_NEAREST` (implicit LOD from derivatives of the scaled coordinate in fragment shaders, 0 in vertex shaders, explicit for `textureLod`/`textureGrad`, bias, `MIN_LOD`/`MAX_LOD` clamp), array layer clamp, and integer cube maps through a 2D-array view of the faces with face selection per table 3.21 (only the face choice matters with nearest filtering). State comes from `InternalInputs.integer_samplers` (one `vec4<u32>` per integer slot, encoding on `IntegerSamplerParams`), present only when some stage samples an integer texture with a call other than `texelFetch*`/`textureSize`. Other min filters make integer textures incomplete in ES 3.0, so no blending is ever needed. **At bce463b:** still present: `ImageSample` on `Sint`/`Uint` images is only valid for gathers (`valid/expression.rs`), and `ImageLoad` coordinates still cannot be cube (`image_storage_coordinates`). |
| Depth-compare sampling only accepts `Auto`/`Zero` levels (`textureSampleCompareLevel` is level 0 only); `textureSampleLevel` on a depth texture takes an integer level, needs a non-comparison, non-filtering sampler and does no comparison | `textureLod`/`textureGrad`/bias/`textureProjLod`/`textureLodOffset` on shadow samplers (about 22 dEQP-GLES3 `texture_functions` cases) | Explicit LOD becomes level 0 (vertex or `Lod`), bias/grad become implicit in fragment shaders. Not fixed: a correct version must do the comparison and the filtering itself (compare function, `LINEAR` = 4 `textureLoad` taps compared then weighted, `*_MIPMAP_LINEAR` = two levels blended, wrap modes, LOD), i.e. the integer-sampler emulation plus PCF and trilinear blending, with the compare function and filters passed like `IntegerSamplerParams`. Left open as larger than the integer case. **At bce463b:** still present: `ImageSample` with `depth_ref` still requires `SampleLevel::Auto`/`Zero` (`InvalidDepthSampleLevel` in `valid/expression.rs`), so the 22 `shaders.texture_functions` shadow failures remain. |
| No equivalent of `gl_PointCoord`, `gl_PointSize` output (WebGPU points are 1px) | point sprites | `vs_point` expands points to quads (see the contract in [design.md](design.md)), `gl_PointCoord` is a varying. Clipping follows dEQP's reference: points are discarded only outside the near/far planes, and fragments are bounded by the GL viewport (a guard band that draws past the viewport made `clipping.point.*_viewport_center/corner` fail, so `params[1]` stays at identity). Gap: indexed, instanced and divisor point draws need API-layer work plus an instance-id input. Verified on RADV by `shader-cases/tests/variants.rs` (size, coordinate orientation, centre clipping, guard band with a viewport touching the target edge and one that does not). **At bce463b:** still present (no point size in `PrimitiveState`). |
| Dynamic `Access` on a matrix or array value (not behind a pointer) is invalid | `m[i]` on an rvalue | Value is spilled to a temporary local first. **At bce463b:** unchanged from 30.0.2: the validator's `Access` rule and the SPIR-V backend's spilling of indexed composites (`back/spv/mod.rs` `spilled_composites`) are the same in both; the frontend's spill is kept. |
| Viewport requires `min_depth <= max_depth` | `glDepthRangef(n, f)` with `n > f` | Viewport depth `f..n` and the vertex override `DEPTH_SIGN_CONSTANT` = -1, part of the pipeline key. Polygon offset keeps its GL sign under it (core test `reversed_depth_range`). `functional.depth_range` 28/28. **At bce463b:** still present (`set_viewport` takes `min_depth..max_depth`). |
| Stencil reference, read mask and write mask are shared by both faces (one `set_stencil_reference`, one `read_mask`/`write_mask` per pipeline); compare and ops are per face | `glStencilFuncSeparate`/`glStencilMaskSeparate` with different values per face (all of dEQP `depth_stencil.stencil_ops`, 593 failures) | When the stencil test is on, the primitive is a polygon and the faces' (ref, read mask, write mask) differ, the draw is issued twice: back faces culled with the front values, then front faces culled with the back values (one draw if `glCullFace` already removes a face). Cost: a second draw (and pipeline) for such draws; front- and back-facing primitives of one draw are no longer interleaved in primitive order. `fragment_ops` 1923/1923. **At bce463b:** still present: one `RenderPass::set_stencil_reference`, and `StencilState` has one `read_mask`/`write_mask` beside per-face `front`/`back` (`wgpu-types/src/render.rs`). |
| Blend constant is one RGBA value | Mixing `CONSTANT_COLOR` and `CONSTANT_ALPHA` factors (32 `blend` and 12 `random`/`interaction` failures) | In the alpha slot both factors give the constant alpha, so only an RGB source factor of one kind with an RGB destination factor of the other conflicts. That case is drawn twice: (1) RGB `dst * Fd` with source factor ZERO, alpha unchanged, no depth/stencil writes, constant for Fd; (2) the original blend with RGB destination factor ONE, constant for Fs. The source RGB factor is then a constant, so neither pass reads a value the other changed. Overlapping primitives in one draw blend per pass rather than per primitive. **At bce463b:** still present: one `RenderPass::set_blend_constant(Color)`. |
| Depth bias constant is an `i32`; on RADV one unit on `Depth16Unorm` at z = 0.5 is lost in rounding | `glPolygonOffset` units on 16-bit depth (`polygon_offset.fixed16_render_with_units`) | GL leaves r implementation-defined: core uses 2 hardware units per GL unit on Depth16 targets. Units rounded to integers. Bias only on triangle topologies (wgpu rejects it otherwise). **At bce463b:** still present: `DepthBiasState::constant: i32`; bias on non-triangle topologies is still a pipeline error (`pipeline.rs`). |
| Cube maps are always sampled seamlessly (Vulkan; wgpu has no `VK_EXT_non_seamless_cube_map` equivalent) | ES 2.0 cube filtering is per face with the wrap modes applied inside the face; dEQP's ES2 references use `seamlessCubeMap = isES3Compatible` (false for us). Causes `texture.mipmap.cube.*` (6), `texture.vertex.cube.*` (16) and `shaders.texture_functions.vertex.texturecubelod` (1): errors only along face edges and at small mips | Open. Proposed fix below the table. **At bce463b:** still present: no non-seamless cube option in `wgpu-types` or the Vulkan backend. |
| wgpu records render passes as command lists and encodes them to Vulkan at `CommandEncoder::finish` | `glFlush` cost grew with the draws since the last flush; one encoder held 500k draws (`flush_finish.*`: about 2 µs per draw, flush coefficient 0.31 vs < 0.2 expected) | Core submits after every 2048 draws (checked before a GL draw allocates transient data), bounding flush latency, GPU idle time and transient memory. The `*_wait` cases are not hangs: dEQP calibrates 1 s of work per sample, 25 samples plus a 1.2 s busy wait each, about 42 s per case. After batching, neither flush/finish nor readPixels time correlates with the draw count (CPU-bound, about 1 µs per draw, the GPU keeps up), so `flush`, `finish` and `finish_wait` stay CompatibilityWarnings: dEQP expects GPU-bound draws. **At bce463b:** not re-measured separately; `flush_finish` results are unchanged in both dEQP runs (2 pass, 3 CompatibilityWarning). |
| Indexed strip topologies require `strip_index_format`, and Vulkan then enables primitive restart | ES 2.0 has no restart: index `0xFFFF` in a 16-bit strip draw is a real vertex | Such draws are re-uploaded as 32-bit indices. **At bce463b:** still present: wgpu-hal Vulkan sets `primitive_restart_enable(strip_index_format.is_some())`. |
| Points and lines are 1 px | `gl_PointSize`, `glLineWidth > 1` | Points: core draws `vs_point` (`TriangleStrip`, 4 vertices, one instance per point, every vertex layout stepped per instance) when the program writes `gl_PointSize` or reads `gl_PointCoord`. This covers non-indexed, non-instanced draws without divisor attributes; the others stay 1 px. While transform feedback is active a point draw is issued twice: once through `vs_tf` with rasterisation off (capture only), then through `vs_point` without capture. `ALIASED_POINT_SIZE_RANGE` is `[1, 256]`. Lines are still 1 px (`ALIASED_LINE_WIDTH_RANGE` `[1, 1]`). **At bce463b:** still present. |
| Vulkan loader crashes in `vkSetDebugUtilsObjectNameEXT` when another thread creates or destroys an instance (RADV and lavapipe, seen as SIGSEGV in parallel tests) | none | Core removes `InstanceFlags::DEBUG` unless `GL_WGPU_VK_DEBUG` is set, and serialises instance/device creation. **At bce463b:** not re-tested (a loader issue); the workaround stays. |
| Depth formats (`Depth24Plus`, `Depth32Float` and the depth aspect of combined formats) cannot be copy destinations | Depth texture uploads (`glTexImage*` with `DEPTH_COMPONENT`), copies into depth textures | Core uploads depth to an `R32Float` staging texture and writes it with a draw that outputs `frag_depth`; stencil goes through `write_texture` with `StencilOnly`. Depth-to-depth copies also draw. **At bce463b:** still present: `validate_texture_copy_dst_format` in `wgpu-core/src/command/transfer.rs` still rejects `Depth24Plus`/`Depth32Float` and the depth aspect of combined formats. |
| Sampling a depth or 32-bit float texture through a filtering sampler is a validation error; the bind group layout fixes the sample type | Depth textures (no compare) and `R32F`/`RGBA32F` sampled with `NEAREST` | Per-draw bind group layout variants: the affected texture slots become `Float { filterable: false }` and their samplers `NonFiltering`; the variant list is part of the pipeline key. A linear filter on such a format makes the texture incomplete (ES 3.0 rule). **At bce463b:** still present (WebGPU rule; `guaranteed_format_features` unchanged for these formats). |
| All attachments of a render pass must have the same size | ES 3.0 framebuffers whose attachments differ in size (render area = the intersection) | Reported as `FRAMEBUFFER_UNSUPPORTED`. **At bce463b:** still present: `AttachmentsDimensionMismatch` in `wgpu-core/src/command/render.rs`. |
| RADV (HiZ/HTILE): a depth texture with more than one mip level that was written by a draw (depth uploads to `Depth24Plus`/`Depth32Float`, and any partial depth upload) samples as 0 afterwards; the depth test still sees the right values. Correct with `RADV_DEBUG=nohiz` and on lavapipe, so it is a missing depth decompression between the wgpu render pass and sampling, in wgpu's barriers or RADV. | Sampling depth textures with mipmaps after `glTex(Sub)Image` (about 12 dEQP-GLES3 cases: `texture.shadow.2d.*depth_component32f`, `texture.format.sized.2d.depth_component{24,32f}_npot`, `texture.specification.teximage2d_depth_pbo.*`) | Open; `core/tests/es3.rs` `multi_level_depth24_texture_samples_uploaded_values` (ignored) reproduces it. Next step: reproduce in plain wgpu and report upstream. Possible workaround: store `DEPTH_COMPONENT24` as `Depth32Float` and, for textures with mip levels, draw into a one-level temporary and copy whole levels texture-to-texture (allowed for `Depth32Float`). **At bce463b:** still present: the ignored test fails the same way (samples 0). The `texture.shadow.2d.*depth_component32f` and depth-upload cases in this cluster vary with what ran earlier in a dEQP session: run alone, the 30.0.2 checkpoint library and the bce463b library both fail the same 10 cases (3 runs each). |
| Colour formats without `MULTISAMPLE_RESOLVE` (e.g. `R32Float`, `Rgba32Float`) cannot be resolved | Multisampled `R32F`/`RG32F`/`RGBA32F` renderbuffers (`EXT_color_buffer_float`) | `glGetInternalformativ` reports no sample counts for them and `glRenderbufferStorageMultisample` with samples > 0 is `INVALID_OPERATION`. **At bce463b:** still present: `guaranteed_format_features` for `R32Float`/`Rg32Float`/`Rgba32Float` is unchanged (the only differences from 30.0.2 are NV12/P010 and `R64Uint`/`Rg32Uint`). |
| `max_color_attachment_bytes_per_sample` (adapter value requested; 32 by default) | Many wide colour attachments, e.g. eight `RGBA32F` | Reported as `FRAMEBUFFER_UNSUPPORTED` when the attached colour formats exceed the device budget. **At bce463b:** still present: enforced in `wgpu-core/src/command/render.rs` and at pipeline creation (`device/resource.rs`). |
| No blit with scaling, format conversion, scissor or masks; resolve needs equal sizes | `glBlitFramebuffer` | Colour blits go through the CPU (read source, nearest or bilinear, scissor and colour mask applied, write each draw buffer); multisampled sources are resolved first. Depth/stencil blits are draws (`backend/ds_blit.rs`): depth through `frag_depth`, stencil one bit per draw (write mask `1 << b`, reference 0xff, fragments with the bit clear discarded) after a zeroing draw, since a shader cannot export stencil. Nearest only, scaling and flipping supported; a multisampled source contributes sample 0 (wgpu cannot resolve depth or stencil). **At bce463b:** still present (no blit API). |
| No ETC2/EAC upload without `TEXTURE_COMPRESSION_ETC2` (native-only on desktop) | ES 3.0 mandatory ETC2/EAC formats | Decoded on the CPU (`etc.rs`) to RGBA8 (sRGB), R16F or RG16F (EAC 11-bit). **At bce463b:** still present (`TEXTURE_COMPRESSION_ETC2` is still adapter-dependent). |
| A wgpu occlusion query covers one draw in one pass; the pass needs the query set at creation | GL occlusion queries span any number of draws and passes | While a GL occlusion query is active, every draw gets its own wgpu query (sets of 1024, resolved to a mapped buffer when full and at `glEndQuery`). A pass opened while the query is active carries the set, and the pass is restarted when the query starts or stops. The result is "any draw passed a sample", read with `map_async` when it is first queried. **At bce463b:** still present (`occlusion_query_set` is still fixed at pass creation). |
| Transform feedback writes GL buffers on the GPU, while core keeps a CPU copy of every buffer | Reading captured data (map, copy, PBO, vertex conversion, uniform blocks) | Captured buffers are flagged, and the CPU copy is refreshed (a waited readback) before the next CPU use. A capturing draw runs in its own render pass, because a storage-written buffer may not be used otherwise in the same pass. `RASTERIZER_DISCARD` captures with every write masked off and a 1x1 scissor. **At bce463b:** still present (design of core, not a wgpu change). |
| Draw-time vertex/index range checks and invalid bind groups poison the whole command encoder | Out-of-range `glDrawArrays`/`glDrawElements` must not affect other draws | Core mirrors the wgpu checks (`draw_in_bounds`) and skips such draws. **At bce463b:** not re-tested in isolation; the core tests that cover `draw_in_bounds` pass. |

**Proposed fix for non-seamless cube sampling in ES 2.0** (not built): lower `samplerCube` lookups to a `texture_2d_array` of the 6 faces (report `SamplerDim::D2Array` for the slot; core then binds a `D2Array` view of the cube texture and the GL wrap modes on the sampler apply per layer). The lookup selects the face and (s, t) per ES 2.0 table 3.21 and samples with `textureSampleGrad`, taking the gradients analytically from `dpdx`/`dpdy` of the direction through the selected face's projection (seams within a 2x2 quad would otherwise give huge LODs); `textureCubeLod` and vertex-stage lookups use `textureSampleLevel`. Should be optional (an ES 3.0 context keeps native seamless cubes).

## dEQP-GLES2

`functional` plus `info`, 17491 cases: 17139 pass, 23 fail, 324 not
supported, 5 warnings. The 23 failures are the non-seamless cube cases above
(`texture.mipmap.cube.*`, `texture.vertex.cube.*` and
`shaders.texture_functions.vertex.texturecubelod`). Run the suite as
`'dEQP-GLES2.info.*' 'dEQP-GLES2.functional.*'`; `dEQP-GLES2.*` also runs the
accuracy, performance and stress groups, which take much longer.

Not-supported clusters:

| Cluster (cases) | What dEQP needs | ES 2.0 core? | Status / effort |
|---|---|---|---|
| `fbo.render` separate depth + stencil (91) | `DEPTH_COMPONENT16` and `STENCIL_INDEX8` renderbuffers attached together | Allowed to be unsupported (`FRAMEBUFFER_UNSUPPORTED`) | wgpu has one depth-stencil attachment. Emulation (a combined D24S8 shared by the paired renderbuffers, or depth/stencil copies) is large; not planned. |
| `fbo.completeness` multiple colour attachments (54) | `EXT_draw_buffers` / `NV_fbo_color_attachments` | No | ES 3.0 MRT work; medium. |
| `fbo.completeness` attachment kinds (15) | depth/stencil textures (`OES_depth_texture`, `OES_packed_depth_stencil` textures) | No | Small-medium: depth texture storage and sampling. |
| `texture.*` compressed (70) and `negative_api` compressed (9) | `OES_compressed_ETC1_RGB8_texture` | No | Small: decode ETC1 to RGBA8 on upload (wgpu ETC2 is not on desktop GPUs). |
| `texture.specification` half float (41) | `OES_texture_half_float` | No | Medium: `Rgba16Float` storage, `HALF_FLOAT_OES` unpack, filtering needs `OES_texture_half_float_linear`. |
| `multisample` (16), `multisampled_render_to_texture` (1) | EGL config with sample buffers; `EXT_multisampled_render_to_texture` | Multisampled default framebuffer: yes (config option) | Medium: MSAA default framebuffer with resolve at swap/read. |
| `clipping` (14), `rasterization` (10) | line width 5 and point size 10 or more | Wide lines/points: allowed to be 1 | Large: expand to quads (instanced), uses `writes_point_size`. |
| `clip_control` (8) | `EXT_clip_control` | No | Medium: frontend override for [0, 1] depth and Y origin. |
| `debug_marker` (3) | `EXT_debug_marker` | No | Done (no-op markers). |
| `fbo` BGRA (90, previously) | `EXT_texture_format_BGRA8888` | No | Done (BGRA stored as RGBA8; `BGRA`/`BGRA8_EXT` renderbuffers). |

## dEQP-GLES3

`functional`, 45476 cases in one dEQP session (about 8 minutes): 43653 pass,
37 fail, 1782 not supported, 4 warnings. With the 4-sample config
(`--deqp-gl-config-name=rgba8888d24s8ms4`) `functional.multisample` is 48
pass, 16 not supported.

| Group | Pass | Fail | Not supported | Largest failure cluster |
 |
| functional.texture | 4441 | 14 | 1446 | RADV depth sampling 13 (shadow.2d 8, format.sized depth 2, depth/PBO specification 3; the count varies with session history), units.2_units.only_cube.7 1; swizzle fixed (83/83); NS ASTC/ETC1 |
| functional.shaders | 21909 | 22 | 0 | shadow samplers with explicit LOD or gradient (needs comparison in the shader) |
| functional.fbo | 2011 | 1 | 65 | `completeness.size.distinct` (attachments of different sizes) |
| functional.multisample (ms0) | 32 | 0 | 32 | NS: sample counts the config lacks |
| functional.multisample (ms4 config) | 48 | 0 | 16 | NS 8 samples; 12 coverage cases fixed since 10:40 |
| functional.transform_feedback | 1212 | 0 | 108 | NS: TF component limits |
| functional.clipping | 594 | 0 | 8 | NS wide lines |
| functional.negative_api | 312 | 0 | 4 | NS |
| functional.rasterization | 84 | 0 | 20 | NS wide lines; 4 QualityWarning |
| functional.state_query | 943 | 0 | 9 | NS `EXT_draw_buffers_indexed` |
| functional.shader_api | 38 | 0 | 14 | NS program binary |
| functional.draw_buffers_indexed | 0 | 0 | 76 | NS `EXT_draw_buffers_indexed` |
| all other functional groups (27) | 12077 | 0 | 0 | all pass: fragment_ops 3176, ubo 2357, uniform_api 2182, vertex_arrays 1005, fragment_out 940, buffer 695, primitive_restart 504, draw 324, attribute_location 298, lifetime 58, and 17 smaller groups |

## WebRender wrench reftests

**Status.** WebRender's wrench reftests run with WebRender drawing through
gl-wgpu. On lavapipe, 1654 of 1735 comparisons pass. Every remaining failure
also fails, or differs by at most 2 per channel, when WebRender's own GLES
path runs on native Mesa GLES on the same rasteriser. One exception is a wrench
upload that ES does not allow (see the classification below). Pass counts are
comparisons (one per `==`/`!=` line and scale variant) as parsed by
`scripts/wrench_reftest.py`. Wrench's own `REFTEST INFO` count is smaller
because it groups them differently.

**Pieces.**
- `gl-wgpu-gleam` (`gleam/src/lib.rs`): `gleam::gl::Gl` (gleam 0.16) over
  `gl_wgpu_core::Context`. It reports `GlType::Gles`, "OpenGL ES 3.0
  gl-wgpu" and the core extension list. Slices become client addresses for
  the `_at` entry points, read through a `ClientMemory` that dereferences raw
  pointers. Methods outside ES 3.0 and the advertised extensions are
  `unimplemented!` with the method named (the ES 3.1 vertex attrib binding
  functions, map_buffer, buffer_storage, copy_image_sub_data, base_instance
  draws, KHR_blend_equation_advanced, EGL images, APPLE, CHROMIUM, ANGLE and
  QCOM functions). WebRender reaches none of them on this extension list.
  `GL_WGPU_GLEAM_LOG=1` prints each GL error, internal error and uncaptured
  wgpu error with the entry point that raised it. Each (kind, entry point)
  pair is printed at most 10 times.
- Adapter choice: `AdapterOptions::from_env()` in core reads `GL_WGPU_ADAPTER`
  (`cpu`, or any value containing `llvmpipe`/`lavapipe`, forces the fallback
  adapter, otherwise high-performance). It is the variable `gl-wgpu-egl`
  already read, moved into core so that the EGL and gleam layers share it. The
  gleam layer prints the chosen adapter to stderr.
- wrench: cargo feature `gl-wgpu` (off by default) and flag `--gl-wgpu`,
  which needs `--headless` and replaces the OSMesa context with
  `GlWgpu::new(size)`. The change to wrench is
  `patches/wrench-gl-wgpu.patch`. Readback uses wrench's normal headless path (`glReadPixels`
  on the default framebuffer).
- `scripts/wrench_reftest.py run --firefox PATH --label NAME [--adapter
  cpu|gpu] [--native-es3] [PREFIX...]` runs each directory of
  `reftests/reftest.list` in its own wrench process. When a process crashes it
  re-runs that directory's files one by one, to isolate the crash. Output goes
  to `runs/wrench/NAME/` (`summary.txt`, `results.tsv`,
  `logs/`). `compare A B` diffs two runs. `--native-es3` runs wrench's
  windowed `--renderer es3` on the system GLES driver, on XWayland at scale 1
  with XIM off; add `LIBGL_ALWAYS_SOFTWARE=1` for llvmpipe.

Build and run:
```
python3 scripts/wrench_reftest.py build --firefox ~/firefox
python3 scripts/wrench_reftest.py run --firefox ~/firefox --label lvp-2 --adapter cpu
```

**Configuration.** The runs use `--no-scissor --headless`, a 1920x1080
window and scale factor 1.0, as CI's `script/headless.py` does. Conditions in
the reftest lists: `platform(linux)` is true, `platform(swgl)` is false,
`mode` is `release`. WebRender on GLES 3.0 here has these settings:
- RGBA8 textures with a BGRA swizzle, since `EXT_texture_format_BGRA8888` is
  advertised and `EXT_texture_storage` is not;
- a CPU swizzle on BGRA readback, since `EXT_read_format_bgra` is not
  advertised;
- dual-source subpixel text, since `EXT_blend_func_extended` is advertised;
- no advanced blend equations, no `copy_image`, no `buffer_storage`.

**Results:**

| Run | Driver | Pass | Fail | Crash |
|---|---|---|---|---|
| CI baseline: OSMesa + llvmpipe, desktop GL 4.5 core, in the `dev-wrench` distrobox | Mesa 25.0.7 | 1735 | 0 | 0 |
| SWGL (`--software --headless`) | — | 1530 (all run) | 0 | 0 |
| **gl-wgpu on lavapipe** (`lvp-2`) | Mesa 26.2.4 lavapipe | **1654** | **80** | **1** |
| native GLES 3.2 on llvmpipe, WebRender's GLES path (`native-es3-llvmpipe`) | Mesa 26.2.4 llvmpipe | 1647 | 87 | 1 |
| gl-wgpu on RADV (`radv-2`) | Mesa 26.2.4 RADV, W7600 | 1570 | 164 | 1 |
| native GLES 3.2 on radeonsi (`native-es3`) | Mesa 26.2.4 radeonsi | 1576 | 157 | 1 |

Before `EXT_blend_func_extended` the lavapipe run (`lvp-1`) gave
1649/85/1. With it, `allow-subpixel` (4 comparisons) and
`compositor-surface/underlay` pass, and the subpixel text tests drop from a
maximum difference of about 95 to 1 to 3.

OSMesa had to be run by hand. `script/headless.py` looks for
`build/osmesa-src/*/out`, but cargo names the directory
`osmesa-src-<hash>`, so the script fails with "Could not find the OSMesa
build output". The script was not changed. The run used the same
environment the script sets (`GALLIUM_DRIVER=llvmpipe`, `LD_LIBRARY_PATH` to
the OSMesa build, `--no-scissor --headless reftest`).

**Lavapipe failure classification** (81 = 80 fail + 1 crash):

| Class | Count | Examples |
|---|---|---|
| WebRender's GLES path vs desktop-GL references: these also fail with native GLES on llvmpipe, mostly with the same maximum difference | 70 | boxshadow 19 (max 1–2), filters 13 (blur, drop-shadow, max 1–3), transforms 12 (perspective*, screen-space-blit, max 1–2), text 11 (subpixel text, max 2–3, the same pixel counts as native), `image/snapshot-empty` (missing-snapshot pink in both), `image/occlusion`, `compositor-surface/*mask*` |
| Wrench external images use uploads that are invalid in ES | 3 | `image/yuv`, `image/yuv-clip`: 8-bit planes are uploaded as `RGBA8` internal format with `BGRA` data, and P010 planes as `R16`/`RG16` without `EXT_texture_norm16`. gl-wgpu rejects these with INVALID_OPERATION or INVALID_VALUE, so the planes stay empty (max 255). Mesa's GLES accepts them (max 5). `image/sub-rect-clamp-external` has the same `RGBA8`/`BGRA` upload. No published ES extension allows this pair: `APPLE_texture_format_BGRA8888` allows `BGRA_EXT` with internal format `RGBA`, or `BGRA8_EXT` in ES 3.0, but not `RGBA8`. |
| `TEXTURE_RECTANGLE` external image (`image/texture-rect`) | 1 crash | WebRender on GLES panics ("ps_quad_textured TEXTURE_RECT variant not loaded"), and so does native GLES. Desktop-GL only. |
| Pass on native llvmpipe GLES, fail through gl-wgpu by 1–2 levels on a few pixels | 9 | `aa/rotated-line` (6 px, 127 vs 128), `border/border-shape-{2,4,inset}`, `border/dashed-zero-length-edge` (1 px), `boxshadow/boxshadow-spread-only`, `filters/blend-clipped-raster-root`, `mask/shaped-corners-outset`, `transforms/rotated-clip` (3 px). Not root-caused. The likely cause is code-generation differences between naga→SPIR-V→NIR and Mesa's GLSL→NIR, in anti-aliasing distance arithmetic, rounding at exactly .5 coverage. These are not missing features. |

On the 55 shared failures whose output differs from native, gl-wgpu has the
same maximum difference in all but four. The four are `yuv`×2 (above),
`near-plane-clip` (gl-wgpu 2, native 63) and `inset-downscale`/`inset-*offset`
(gl-wgpu 1, native 2). gl-wgpu usually has fewer differing pixels.

**RADV (secondary).** These figures come from comparing the run results
directly. 87 comparisons pass on lavapipe and fail on RADV. All but 10 of them
also fail with native radeonsi GLES on the same GPU, so they are rasterisation
and precision differences of the hardware relative to the llvmpipe-generated
references. The 10 that pass on radeonsi and fail through gl-wgpu on RADV are:
- `filters/backdrop-filter-half-opacity` ×4: test and reference both drawn by
  gl-wgpu; G is 127 vs 128 where the exact value is 127.5;
- `mask/checkerboard` ×2 (max 2);
- `transforms/computed-rotation-yflip` and `transforms/image-rotated-clip`
  (max 1);
- `snap/border-perspective-thickness` (max 61 on 42 px);
- `image/sub-rect-clamp-external` (the invalid upload above).

All of these except the last pass on lavapipe. They are classed as
hardware/driver rasterisation differences between RADV and radeonsi, not
gl-wgpu bugs. That is an inference: the gl-wgpu code path is the same on both
adapters. The one large difference, `border-perspective-thickness`, was not
examined further.

**Extensions added.** `GL_EXT_blend_func_extended`, advertised when the
device has wgpu `DUAL_SOURCE_BLENDING`, a WebGPU-spec optional feature that
RADV and lavapipe both have. It covers:
- frontend: ESSL 3.00 `layout(index = N)`; ESSL 1.00
  `gl_SecondaryFragColorEXT`/`gl_SecondaryFragDataEXT`, with the
  colour/data mixing rule; `gl_MaxDualSourceDrawBuffersEXT`;
  `FragmentOutput.index`; outputs at location 0 lowered to a
  `@blend_src(0)`/`@blend_src(1)` pair, with a missing index-0 output written
  as zero;
- core: the four SRC1 blend factors;
  `glBindFragDataLocationIndexedEXT`/`glBindFragDataLocationEXT`/`glGetFragDataIndexEXT`;
  `MAX_DUAL_SOURCE_DRAW_BUFFERS_EXT` = 1; INVALID_OPERATION when a SRC1
  factor is used with more than one active draw buffer; SRC1 factors are
  replaced by ZERO when the program has no index-1 output (the result is
  undefined in GL, and wgpu would reject the pipeline);
- exported from `gl-wgpu-egl` and wired in `gl-wgpu-gleam`.

Tests: `glsl` `feature_tests::blend_func_extended` and `core` `es3::dual_source_blending`.
WebRender needs this extension for subpixel text: without it,
`prefer_subpixel_aa` is false. It degrades gracefully without
`EXT_texture_norm16`, `EXT_copy_image`, `EXT_buffer_storage`,
`KHR_blend_equation_advanced`, `EXT_read_format_bgra` and
`EXT_texture_storage`; none of these is advertised.

**No-regression checks** (after the extension, RADV): `cargo test
--workspace` passes. `shader-cases run --brief` passes 6413/6413. dEQP-GLES2
(`'dEQP-GLES2.info.*' 'dEQP-GLES2.functional.*'`) and dEQP-GLES3
(`functional.*`) have no differences from the runs before it. These
dEQP modules do not test `EXT_blend_func_extended`. The unit tests above and
the wrench text tests cover it.

**Limitations and design decisions.**
- Dual-source blending in naga must be a struct holding only the two
  `@blend_src` members at location 0. A program with an index-1 output
  therefore fails to link in ESSL 3.00 if it also declares outputs at other
  locations. In ESSL 1.00, `gl_FragData[1..]` is dropped while
  `gl_SecondaryFragDataEXT` is written. In GL both are legal, as long as no
  draw uses SRC1 factors with more than one draw buffer.
- `GL_EXT_texture_norm16` is not implemented (wgpu has
  `TEXTURE_FORMAT_16BIT_NORM`). Wrench would still fail the yuv tests
  without it, because of the `RGBA8`/`BGRA` uploads.
- Contract rev 4: `LinkOptions.frag_data_bindings` is `(name, location,
  index)` and `LinkLimits` gains `max_dual_source_draw_buffers`.
