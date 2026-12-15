# gl-wgpu

A research prototype of OpenGL ES 2.0 and 3.0 implemented in Rust on top of
[wgpu](https://github.com/gfx-rs/wgpu), with its own GLSL ES 1.00/3.00
compiler that lowers to naga IR. It is "ANGLE in spirit": GL calls and GLSL
shaders go in, WebGPU-shaped rendering comes out.

It is a prototype. It runs on Linux with Vulkan only and has had a first
performance pass. An experimental patch lets Firefox's WebRender run on it on
Wayland ([Firefox](#firefox)).

## Status

All numbers are from 2026-12-14 on Mesa (RADV on an AMD GPU, and lavapipe);
the dEQP results were the same on 2026-12-15, after the performance work.

| Suite | Result |
|---|---|
| dEQP-GLES2 `functional` (VK-GL-CTS 3.2.14.1) | 17,139 pass, 23 fail, 324 not supported |
| dEQP-GLES3 `functional` | 43,653 pass, 37 fail, 1,782 not supported |
| dEQP shader-library cases, compiler alone (WebGL port) | 6,413 of 6,413 |
| WebRender wrench reftests on lavapipe | 1,654 of 1,735 (WebRender's GLES path on native Mesa llvmpipe: 1,647) |

## Layout

| Path | Contents |
|---|---|
| `glsl/` | `gl-wgpu-glsl`: preprocessor, parser, type checker, linker with reflection, lowering to `naga::Module`. Does not use naga's GLSL frontend. No GPU dependency. |
| `core/` | `gl-wgpu-core`: the GL state machine and object model. One safe `Context` method per GL entry point ([core/API.md](core/API.md)). The only crate that calls wgpu. |
| `egl/` | `gl-wgpu-egl`: a `cdylib` exporting the GLES 2.0/3.0 C ABI and a minimal EGL 1.4, loadable as `libEGL.so` and `libGLESv2.so`. |
| `gleam/` | `gl-wgpu-gleam`: a `gleam::Gl` implementation, used to run WebRender. |
| `shader-cases/` | Parser and runner for dEQP shader-library `.test` files, testing the compiler without the GL layer. |
| `scripts/` | `deqp.py` and `wrench_reftest.py` test runners, and `firefox_bench.py`, a page benchmark against native GL. |
| `patches/` | `wrench-gl-wgpu.patch` adds a `--gl-wgpu` flag to WebRender's wrench. `firefox-gl-wgpu.patch` is the experimental Firefox integration. |
| [docs/design.md](docs/design.md) | Goals, architecture, the contract between `glsl` and `core`, and design decisions. |
| [docs/limitations.md](docs/limitations.md) | Every wgpu/naga limitation hit and its workaround, and detailed test status. |
| [docs/testing.md](docs/testing.md) | Details of the test tooling. |

Shaders are passed to wgpu as naga IR (`ShaderSource::Naga`), with no WGSL
text in between. `wgpu` and `naga` are pinned to the git revision Firefox
vendors (`bce463b5`).

## What works

- **OpenGL ES 2.0 and 3.0**: all 246 entry points. This includes
  framebuffers with multiple render targets, multisampled renderbuffers and
  blits; 3D, array, integer, float, depth and ETC2/EAC textures; uniform
  buffers; instancing; transform feedback; occlusion queries; sync objects;
  samplers; pixel buffer objects; and primitive restart.
- **GLSL ES 1.00 and 3.00**, with an `Es` mode and a `WebGl` mode for the few
  places where the two specifications require different results.
- **Extensions**: `OES_packed_depth_stencil`, `OES_rgb8_rgba8`,
  `OES_depth_texture`, `EXT_texture_format_BGRA8888`, `EXT_debug_marker`,
  `EXT_color_buffer_float`, `EXT_blend_func_extended` and
  `EXT_disjoint_timer_query`. The last three
  depend on optional wgpu features.
- **EGL**: pbuffer surfaces and surfaceless contexts, enough for dEQP.

Where wgpu has no direct equivalent the behaviour is emulated: point sprites,
triangle fans and line loops, per-face stencil reference and masks, integer
texture sampling, last-vertex flat shading, client-side vertex arrays,
scaled and depth/stencil blits. [docs/limitations.md](docs/limitations.md)
lists each one.

## What does not work

- **Platforms**: Linux and Vulkan only. Window surfaces only through the
  Rust API (`Context::new_with_window`, tested on Wayland); EGL has no
  window surfaces and no share groups.
- **Wide lines**: lines are always 1 pixel.
- **Wide points** in indexed or instanced draws are 1 pixel.
- **Shadow samplers with explicit LOD, bias or gradients** sample level 0
  (22 dEQP-GLES3 failures).
- **Non-seamless cube maps**: ES 2.0 filters cube faces separately; wgpu is
  always seamless (the 23 dEQP-GLES2 failures).
- **Framebuffers** whose depth and stencil attachments are different
  objects, or whose attachments differ in size, are reported unsupported.
- **Transform feedback** needs wgpu's native-only
  `VERTEX_WRITABLE_STORAGE`. A compute fallback is designed but not built.
- **Dual-source blending** cannot be combined with other colour outputs in
  the same program.
- **Not implemented**: program binaries, ETC1 and ASTC textures,
  `EXT_texture_norm16`, `EXT_draw_buffers_indexed`, 8x multisampling.
- **Driver issue**: on RADV, depth textures with several mip levels sample
  as zero after an upload (about 12 dEQP-GLES3 failures; correct on
  lavapipe).
- **Performance**: a first pass only. Bind groups and pipelines are cached,
  per-draw data is streamed through an arena and a frame is one submission,
  but every buffer keeps a CPU copy, and colour blits and some copies go
  through the CPU. On four test pages WebRender's render thread costs about
  2 to 3 times what it does on native GL.
- **WebGL**: the compiler has a WebGL mode, but nothing connects this to
  Gecko's WebGL implementation yet.

## Building

Needs a recent stable Rust and a Vulkan driver. The first build fetches wgpu
from GitHub.

```
cargo build
cargo test --workspace
```

The tests use the GPU. Environment variables:

| Variable | Effect |
|---|---|
| `GL_WGPU_ADAPTER` | `cpu` (or a name containing `lavapipe` or `llvmpipe`) picks the software adapter. The default is the high-performance one. |
| `GL_WGPU_LOG_ERRORS=1` | Print wgpu validation errors and internal errors. |
| `GL_WGPU_GLEAM_LOG=1` | Print GL and wgpu errors seen by the gleam adapter. |
| `GL_WGPU_VK_DEBUG=1` | Keep wgpu's Vulkan debug flags on. |
| `GL_WGPU_PRESENT_MODE` | `fifo`, `mailbox` or `immediate` for window surfaces, overriding the swap interval (`set_swap_interval`; the default of 1 is `fifo`, 0 tries `mailbox` then `immediate`); falls back to `fifo` with a log line when unsupported. |
| `GL_WGPU_SURFACE_FORMAT` | Force the window surface format: `rgba8unorm`, `bgra8unorm`, `rgba8unorm-srgb` or `bgra8unorm-srgb`. |
| `GL_WGPU_PRESENT_CAPTURE=<file.ppm>` | Read back every presented surface texture and write the last one as a PPM, top row first. |
| `GL_WGPU_NO_BIND_GROUP_CACHE=1` | Create a bind group for every draw instead of reusing cached ones (for A/B measurements). |
| `GL_WGPU_NO_STREAM=1` | Draw every buffer from its own wgpu buffer instead of an arena copy (for A/B measurements). |

## Using it

From Rust, create a `gl_wgpu_core::Context` and call its methods
([core/API.md](core/API.md)), or use `gl_wgpu_gleam::GlWgpu::new(width,
height)` where a `gleam::Gl` is wanted. To show the default framebuffer in a
window, create the context with `Context::new_with_window` (or
`GlWgpu::new_with_window`) from raw-window-handle 0.6 handles and call
`present()` instead of a buffer swap; wrench does this for `--gl-wgpu`
without `--headless` on Wayland.

From C or an existing GL program, build `gl-wgpu-egl` and load
`target/release/libgl_wgpu_egl.so` as both `libEGL.so` and `libGLESv2.so`.
Create a pbuffer surface and an ES 2.0 or 3.0 context through EGL as usual.

## Running the tests

More detail on each is in [docs/testing.md](docs/testing.md).

**Compiler cases** (seconds; the `.test` files are in `shader-cases/data`):

```
cargo run --release --bin shader-cases -- run --brief
```

**dEQP** (needs cmake, make, a C++ compiler, Python 3, zlib and libpng
headers; about 4 minutes for GLES2 and 8 for GLES3):

```
python3 scripts/deqp.py fetch
python3 scripts/deqp.py build
python3 scripts/deqp.py run 'dEQP-GLES2.info.*' 'dEQP-GLES2.functional.*'
python3 scripts/deqp.py run 'dEQP-GLES3.functional.*'
python3 scripts/deqp.py compare <old-run> <new-run>
```

Run one suite at a time; some cases measure timing. Results go to
`runs/deqp/`.

**WebRender reftests** need a Firefox checkout (about 5 minutes on
lavapipe). `build` applies `patches/wrench-gl-wgpu.patch` to its
`gfx/wr/wrench` and builds wrench into `target/wrench` here:

```
python3 scripts/wrench_reftest.py build --firefox ~/firefox
python3 scripts/wrench_reftest.py run --firefox ~/firefox --label my-run --adapter cpu
```

Results go to `runs/wrench/my-run/`.

## Firefox

`patches/firefox-gl-wgpu.patch` is an experimental integration, made against
Firefox revision `4a6d5e67e2d8` (2026-12-13). It adds an `--enable-gl-wgpu`
build option, a WebRender compositor that presents through a wgpu surface
(Wayland only), the pref `gfx.webrender.gl-wgpu.enabled`, and two logging
facilities the benchmark reads (`WR_PROFILER_LOG`, `MOZ_WR_SWAP_LOG`). To try
it:

1. Copy this repository to `gfx/gl-wgpu` in a Firefox checkout and apply both
   patches with `git apply`.
2. Run `./mach vendor rust` to vendor the `wgpu` crate and its two missing
   dependencies; the patch carries the cargo-vet configuration for them.
3. Add `ac_add_options --enable-gl-wgpu` to the mozconfig and build.
4. Run with `gfx.webrender.gl-wgpu.enabled=true` and
   `widget.dmabuf.enabled=false`.

Hardware-decoded video, accelerated canvas and WebGL do not composite without
the second pref, X11 is not supported, and the native compositor is turned
off. `scripts/firefox_bench.py run --firefox <path to firefox binary>` loads
four pages on native GL and on gl-wgpu and reports CPU and GPU time per
frame; it expects Wayland and writes to `runs/firefox/`.

## Licence

MPL-2.0 ([LICENSE](LICENSE)). The shader test cases in `shader-cases/data` are
from the Khronos WebGL conformance suite (drawElements Quality Program),
under the Apache License 2.0 (`shader-cases/data/LICENSE`).
