# gl-wgpu-core public API conventions

For the C ABI layer (`gl-wgpu-egl`) and other bindings. Method names and
signatures listed here are stable; new methods are added, existing ones are
not renamed.

## Contexts

```rust
let ctx = Context::new(&AdapterOptions::default(), Some(&FramebufferConfig::rgba8(w, h)))?;
let ctx = Context::from_wgpu(adapter, device, queue, Some(&config))?; // bring your own wgpu
ctx.set_default_framebuffer(Some(&config))?;  // new surface / resize; None = surfaceless
```

- `AdapterOptions { force_fallback_adapter, high_performance }`.
  `force_fallback_adapter: true` picks lavapipe on Linux.
- `FramebufferConfig { width, height, red_bits, green_bits, blue_bits,
  alpha_bits, depth_bits, stencil_bits, samples }` describes framebuffer 0
  (the EGL surface). Supported: colour 8/8/8/8 or 8/8/8/0; depth 0, 16 or 24;
  stencil 0 or 8; samples 0. Anything else returns
  `ContextError::UnsupportedConfig`, so EGL should only advertise those configs.
  `set_default_framebuffer` with a config equal to the current one is a no-op
  (contents kept); any other call discards the contents.
- `Context` is `Send`. It is not shared between threads; the EGL layer owns
  the current-context binding. Share groups are not implemented.
- `ctx.swap_buffers()` is `eglSwapBuffers`: it ends rendering and copies
  framebuffer 0 to a front buffer, flipped to top-down rows (the only place
  any Y flip happens). The back buffer keeps its contents.
- `ctx.read_front_buffer() -> Vec<u8>`: front buffer, RGBA8, top-down.
- `unsafe Context::new_with_window(&options, WindowHandles { display, window },
  &config, version)` (raw-window-handle 0.6 handles, valid for the context's
  lifetime) presents framebuffer 0 to a wgpu surface:
  `ctx.present() -> PresentOutcome` submits and shows it, flipped like
  `swap_buffers`; `ctx.resize_window(w, h)` resizes the surface and
  framebuffer 0 (0 suspends presenting); `ctx.set_swap_interval(n)` is
  `eglSwapInterval` (0 prefers `Mailbox`, then `Immediate`; otherwise `Fifo`;
  `GL_WGPU_PRESENT_MODE` overrides it).
- `ctx.read_default_framebuffer() -> Vec<u8>`: back buffer, RGBA8, GL row
  order (row 0 = bottom), like `glReadPixels` on framebuffer 0.
- `ctx.uncaptured_wgpu_errors() -> u64` counts wgpu validation errors that
  escaped this crate (always a bug here); `last_uncaptured_wgpu_error()`
  gives the message. Set `GL_WGPU_LOG_ERRORS=1` to print them.
- `ctx.bind_group_stats() -> (created, hits, cached)` counts wgpu bind
  groups created, draws and clears that reused a cached one, and the groups
  cached now.
- `ctx.submit_stats() -> SubmitStats { submits, polls, waits }` counts queue
  submissions, device polls and the polls that blocked. `glFenceSync` does
  not submit: a fence waits for the batch open when it was created, which
  is submitted by `glFlush`, `glFinish`, a present or buffer swap, a
  readback, a full batch, or the first `glClientWaitSync` or
  `glGetSynciv(GL_SYNC_STATUS)` on the fence, whatever its flags and
  timeout.
- Vulkan debug-utils object labels are off unless `GL_WGPU_VK_DEBUG=1` (the
  Vulkan loader crashes when labels race with instance creation on another
  thread).

## Entry points

One method per GL entry point: `glFooBar` is `ctx.foo_bar(...)`, `glUniform4fv`
is `uniform_4fv`, `glUniformMatrix4fv` is `uniform_matrix_4fv`,
`glVertexAttrib4fv` is `vertex_attrib_4fv`, `glClearDepthf` is
`clear_depthf`, `glDepthRangef` is `depth_rangef`, `glTexImage2D` is
`tex_image_2d`. All take `&mut self`.

Argument types: `GLenum`/`GLuint`/`GLbitfield` -> `u32`; `GLint`/`GLsizei`
-> `i32`; `GLfloat`/`GLclampf` -> `f32`; `GLboolean` -> `bool` (non-zero is
true); `GLsizeiptr`/`GLintptr` -> `isize`.

Every method validates per the ES 2.0 (or 3.0) spec and records errors that
`get_error()` returns. Bad arguments never panic. Checks done before reaching
core (for example a negative `bufSize` in C) can record an error with
`record_gl_error(GlError)`, which follows the same first-error-wins rule.

Extension entry points take the extension suffix in snake case
(`glInsertEventMarkerEXT` is `insert_event_marker_ext`).
`GL_EXT_disjoint_timer_query` adds `gen_queries_ext`, `begin_query_ext`,
`query_counter_ext`, `get_query_objectui64v_ext` (`-> Option<u64>`) and the
rest of its functions; in an ES 3.0 context the ES 3.0 query functions also
accept `GL_TIME_ELAPSED_EXT`. Without the extension the EXT functions record
`GL_INVALID_OPERATION`.
`set_compile_options_hook(Some(f))` lets an embedder adjust the frontend's
`CompileOptions` (for example WebGL rules) for later `compile_shader` calls.

### Pointer parameters

| GL shape | Rust shape | Notes |
|---|---|---|
| count + array in (`glDeleteTextures(n, p)`, `glUniform4fv(loc, n, v)`, `glShaderSource(s, n, strs, lens)`) | `n: i32` plus slice | GL validates `n`. The slice must have at least the elements `n` implies (`4*n` floats for `uniform_4fv`); a shorter slice records `GL_INVALID_VALUE`. When `n <= 0` pass an empty slice. |
| count + array out (`glGenTextures(n, p)`) | `n: i32, out: &mut [u32]` | Fills `out[..n]`. |
| `glShaderSource` strings | `strings: &[&[u8]]` | One slice per string, already cut to its length (C: `strlen` when `length` is null or negative). Bytes, not `str`: invalid UTF-8 becomes a compile error, as GL requires. |
| names in (`glGetUniformLocation`, `glBindAttribLocation`) | `&str` | Non-UTF-8 names can never match; pass a lossy conversion. |
| pixel data in (`glTexImage2D`, `glTexSubImage2D`) | `Option<&[u8]>` / `&[u8]` | Length must be at least `ctx.client_image_size(w, h, format, type, false)`. `None` for a null pointer in `glTexImage2D`. |
| pixel data out (`glReadPixels`) | `&mut [u8]` | Length from `ctx.client_image_size(w, h, format, type, true)`. |
| `glBufferData` data | `size: isize, data: Option<&[u8]>` | `data`, when present, has `size` bytes. |
| `glCompressedTexImage2D` data | `image_size: i32, data: &[u8]` | `data` has `image_size` bytes. |
| `glVertexAttribPointer` pointer | `pointer: usize` | Byte offset if a buffer is bound to `GL_ARRAY_BUFFER`, else a client address. |
| `glDrawElements` indices | `indices: usize` | Byte offset if an element buffer is bound, else a client address. |
| `glGetVertexAttribPointerv` | `-> Option<usize>` | The value given to `vertex_attrib_pointer`. |

Client-side vertex arrays and client index pointers (ES 2.0 allows both) are
read at draw time through a `ClientMemory` implementation the binding
installs once:

```rust
pub trait ClientMemory: Send {
    fn read(&self, address: usize, len: usize) -> Option<&[u8]>;
}
ctx.set_client_memory(Some(Box::new(MyRawPointerReader)));
```

The C layer implements `read` with `slice::from_raw_parts(address as *const
u8, len)` (returning `None` for null). Core computes the exact range it needs
(vertex range from the draw, scanning indices if necessary). Without a reader,
draws that need client memory record `GL_INVALID_OPERATION`.

### Queries

| GL | Rust |
|---|---|
| `glGetError` | `get_error() -> u32` |
| `glGetIntegerv`/`Floatv`/`Booleanv` | `get_integerv(pname) -> Vec<i32>` etc. Empty on error. The C layer copies `len()` values. |
| `glGetString` | `get_string(name) -> Option<String>`. The C layer caches a `CString` per name and returns a stable pointer. |
| `glGet{Buffer,Renderbuffer,FramebufferAttachment}Parameteriv`, `glGetProgramiv`, `glGetShaderiv`, `glGetTexParameter{i,f}v` | `-> Option<i32>` / `Option<f32>` (one value). `None` on error. |
| `glGetVertexAttrib{i,f}v` | `-> Vec<_>` (4 values for `GL_CURRENT_VERTEX_ATTRIB`, else 1). |
| `glGetUniform{i,f}v` | `-> Vec<_>` with as many values as the uniform type has components. |
| `glGetActiveAttrib`/`glGetActiveUniform` | `-> Option<ActiveInfo { name, size, ty }>`. The C layer truncates `name` to `bufSize - 1` and writes `length`. |
| `glGetProgramInfoLog`, `glGetShaderInfoLog`, `glGetShaderSource` | `-> Option<String>` / `Option<Vec<u8>>`, untruncated. The C layer truncates and NUL-terminates. |
| `glGetAttachedShaders` | `get_attached_shaders(program, max_count) -> Vec<u32>` (already limited to `max_count`). |
| `glGetShaderPrecisionFormat` | `-> Option<ShaderPrecisionFormat { range, precision }>` |
| `glCheckFramebufferStatus` | `-> u32` (0 on error). |
| `glIs*`, `glCreate*` | `-> bool` / `-> u32`. |

## OpenGL ES 3.0

```rust
let ctx = Context::new_with_version(&options, Some(&config), ApiVersion::Es3)?;
let ctx = Context::from_wgpu_with_version(adapter, device, queue, Some(&config), ApiVersion::Es3)?;
ctx.api_version() // ApiVersion::Es2 or Es3
```

`new`/`from_wgpu` create ES 2.0 contexts, which keep the ES 2.0 strings,
limits and extension list. An ES 3.0 context reports `"OpenGL ES 3.0
gl-wgpu"` / `"OpenGL ES GLSL ES 3.00 gl-wgpu"`, answers `GL_MAJOR_VERSION`,
`GL_MINOR_VERSION`, `GL_NUM_EXTENSIONS` and the ES 3.0 limits, and
`get_stringi(GL_EXTENSIONS, i)` returns the entries of the `GL_EXTENSIONS`
string. Every ES 3.0 entry point exists on `Context` (see `src/es3.rs`);
those not implemented yet record `GL_INVALID_OPERATION`.

| GL shape | Rust shape |
|---|---|
| `GLsync` | `SyncHandle` (`u64`, 0 = null). `client_wait_sync(sync, flags, timeout: u64) -> u32`. |
| `GLint64`, `GLuint64` | `i64`, `u64`. `get_integer64v(pname) -> Vec<i64>`, `get_integeri_v(target, index) -> Vec<i32>`, `get_integer64i_v`. |
| `glGetStringi` | `get_stringi(name, index) -> Option<String>`. |
| Pixel pointers that may be PBO offsets (`glTexImage2D/3D`, `glTexSubImage*`, `glCompressedTex*`, `glReadPixels`) | `_at` forms taking `pixels: usize`: a byte offset into the bound `GL_PIXEL_UNPACK_BUFFER` / `GL_PIXEL_PACK_BUFFER`, else a client address read through `ClientMemory::read` (or written through `ClientMemory::read_mut` for `read_pixels_at`). Core computes the size from the pixel-store state. `tex_image_3d` etc. only have this form. |
| `glMapBufferRange` | `-> *mut u8`, null on error. Points into core's copy of the buffer; valid until `unmap_buffer`, a redefinition of the data store or deletion. Writes reach the GPU on `unmap_buffer` (or `flush_mapped_buffer_range` with `GL_MAP_FLUSH_EXPLICIT_BIT`). `get_buffer_pointerv` returns the same pointer. |
| `glGetActiveUniformsiv`, `glGetUniformIndices` | `&[u32]` indices / `&[&str]` names in, one value per entry out. |
| `glGetInternalformativ`, `glGetSynciv`, `glGetActiveUniformBlockiv` | `-> Option<Vec<i32>>` with every value; the C layer copies at most `bufSize`. |
| `glTransformFeedbackVaryings` | `(program, count, &[&str], buffer_mode)`. |
| `glClearBuffer*` | `clear_bufferfv(buffer, drawbuffer, &[f32])` etc.; `clear_bufferfi(buffer, drawbuffer, depth, stencil)`. |

## Testing hook

`ctx.install_linked_program(program, linked)` links a program object with a
prebuilt `gl_wgpu_glsl::LinkedProgram` (for example naga modules from WGSL
plus hand-written reflection), bypassing `compile`/`link`. Core's own tests
use it while the frontend matures. Not for production bindings.

## Coordinates

GL window row 0 (the bottom row) is wgpu texture row 0 for every framebuffer,
including framebuffer 0. `read_default_framebuffer` and `glReadPixels`
therefore return rows bottom-up as GL does, with no flip. The front buffer
(`swap_buffers`/`read_front_buffer`) is top-down.
