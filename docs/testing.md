# Test tooling

Details of the three test harnesses. The top-level [README](../README.md) has
the short version. Paths are relative to the workspace root.

## shader-cases

Runs the dEQP shader-library cases (`shader-cases/data/gles{2,3}/shaders/*.test`,
copied from the WebGL conformance suite) against `gl-wgpu-glsl` and draws them with
wgpu directly, with no GL layer. It follows the WebGL port's runner
(`deqp/modules/shared/glsShaderLibraryCase.js`).

```
cargo run --release --bin shader-cases -- run                 # whole corpus
cargo run --release --bin shader-cases -- run -f 'gles2.*'    # one directory
cargo run --release --bin shader-cases -- run -f constants --failures
cargo run --release --bin shader-cases -- run --no-gpu        # compile/link only
cargo run --release --bin shader-cases -- dump gles2.constants.float_input_vertex
cargo run --release --bin shader-cases -- adapters
cargo run --release --bin shader-cases -- count               # parse and count
```

`shader-cases help` prints all options. With no paths, `run`, `dump` and
`count` use the gles2 and gles3 shader directories; give files or
directories to narrow them. `conversions.test` and `swizzles.test` are
skipped when found through a directory, because they hold the same cases as
the split `conversions_*.test` and `swizzles_*.test` files (the WebGL lists
in `00_test_list.txt` run only the split files); `--all-files` keeps them.

Instance names are `<dir>.<file>.<group>.<case>`, with `_vertex` or
`_fragment` appended for a `both` case, which runs once as a vertex-stage
test and once as a fragment-stage test. Filters (`-f`, repeatable, and `-x`
to exclude) are globs over the whole name when they contain `*` or `?`, and
substrings otherwise.

### What a run does

For each instance: specialise the templates (`shader_cases::specialize`),
`compile` both stages, `link` with default options, and compare with the
expectation exactly as the reference does. `pass` cases are then drawn: the
reference's quad (two triangles over clip space) into a 128x100 RGBA8 target
cleared to (0.125, 0.25, 0.5, 1), once per value column of every value block.
Inputs are vertex attributes, named `a_<name>` for fragment-stage instances
and non-float inputs, `<name>` otherwise; matrices take one location per
column, and unsupplied inputs get (0, 0, 0, 1). Expected outputs go to
`ref_<name>` uniforms and `uniform` values to their names, written into the
default uniform block at the reflected offset, array stride and matrix
stride. Sampler uniforms get a 1x1 texture of (0, 0, 0, 1). Bind group
layouts are built from the reflection, not inferred, so a reflection that
disagrees with the module is reported as `rejected`. The pass criterion is
the reference's `checkPixels`: every pixel with x in [1, 127] and y in
[1, 99] must be exactly white in RGB. Validation, internal and OOM errors
are captured with wgpu error scopes.

### Result classes

| Class | Meaning |
|---|---|
| `pass` | Expectation met (drawn white, or failed to build as expected) |
| `built` | `--no-gpu` only: a `pass` case compiled, linked and passed naga validation |
| `mismatch` | Compile/link status differs from the expectation; the reason has the first line of the info log |
| `rejected` | naga validation (no-GPU mode) or wgpu rejected a module, pipeline or draw |
| `wrong_values` | Drew, but not all white; the reason names the value block and column, the colours seen and the values of that column |
| `crash` | Panic in the frontend or the runner, worker abort or signal, or a timeout |

### Output and options

A run prints per-group, per-file and per-directory tables of counts by class
(`--brief` drops the per-group table), the adapter used and the time taken.
`-o <path>` writes one line per instance, `name<TAB>class<TAB>reason`, and
`--compare <path>` compares with an earlier such file and lists regressions,
fixes and other class changes. `--failures` prints every instance that is
neither `pass` nor `built`.

Instances run in worker processes (`-j`, default half the CPUs, at most 16),
so an abort, a stack overflow or an infinite loop in the frontend costs one
`crash` result, not the run. `--timeout` (default 30 s) bounds each
instance. `--in-process` runs everything in the main process, which is
handier under a debugger. Each worker creates its wgpu device only when a
case first reaches drawing. `--adapter <substring>` picks an adapter by name
(or `cpu`/`gpu`); by default a hardware adapter is preferred. Vulkan is the
only backend enabled; `WGPU_BACKEND` and the `WGPU_*` instance flags
(e.g. `WGPU_VALIDATION=1` for the Vulkan validation layer) are honoured.

`dump <name>` prints, for each matching instance (exact name first,
otherwise a filter; `--max`, default 5), the specialised sources, both
compile info logs, the link log, the reflection, both naga modules, uniform
writes, and the result.

`cargo test -p shader-cases` includes a GPU test (`tests/gpu.rs`) that feeds
the runner hand-written `LinkedProgram`s (naga modules from WGSL) and checks
that a correct program passes, a wrong one is `wrong_values`, and a
reflection naming the wrong binding is `rejected`. It is skipped when wgpu
finds no adapter; `SHADER_CASES_ADAPTER` picks one.

`count` (or a bare list of paths, the old form) prints each file's group and
case counts by expectation and exits non-zero if any file fails to parse.

## gl-wgpu-egl (C ABI)

`libgl_wgpu_egl.so` exports the 142 OpenGL ES 2.0 entry points, the 104
further ES 3.0 entry points, and EGL 1.4, so one file can be loaded as both
`libEGL.so` and `libGLESv2.so`. Each GL function forwards to the
`gl_wgpu_core::Context` method of the same name (see `core/API.md`); the
pointer checks and slice building happen in `egl/src/gles2.rs` and
`egl/src/gles3.rs`, the only places GL pointers are dereferenced. Pointers
that may be buffer offsets (pixel unpack/pack, index and attribute
pointers, `glTexImage3D` and friends) are passed to core as addresses, and
core reads client memory through the `ClientMemory` implementation in
`egl/src/current.rs`. `glMapBufferRange` returns core's pointer into its
copy of the buffer. `eglGetProcAddress` returns every GL and EGL function.

EGL: one display (`eglGetDisplay` of anything), pbuffer surfaces only
(`eglCreateWindowSurface` fails with `EGL_BAD_MATCH`), configs RGB(A)8 with
depth 0/16/24, stencil 0/8, and either no multisampling or 4 samples
(`EGL_SAMPLE_BUFFERS` 1; dEQP's `rgba8888d24s8ms4`), ES 2.0 and 3.0
contexts (`EGL_CONTEXT_MAJOR_VERSION` 2 or 3, minor 0, mapped to core's
`ApiVersion`), no share groups. Viewport and scissor start at the size of
the first surface a context is made current with. Extensions: `EGL_KHR_create_context`,
`EGL_KHR_surfaceless_context`, `EGL_KHR_get_all_proc_addresses`, and the
client extensions `EGL_EXT_client_extensions` and
`EGL_KHR_client_get_all_proc_addresses`. The current context is thread
local. `GL_WGPU_ADAPTER=cpu` (or `lavapipe`/`llvmpipe`) asks core for the
software adapter.

## dEQP

dEQP-GLES2 and dEQP-GLES3 from VK-GL-CTS run headless against our library
through the stock `surfaceless` target ([design.md](design.md) explains why that
works). Everything lives in `.deqp/`, which git ignores. The script builds the
library into `target/`, or into `CARGO_TARGET_DIR` when that is set.

```
python3 scripts/deqp.py fetch      # clone VK-GL-CTS opengl-es-cts-3.2.14.1,
                                   # its external sources, and the Khronos
                                   # EGL/GLES headers at pinned commits
python3 scripts/deqp.py build      # release libgl_wgpu_egl.so, then cmake +
                                   # make deqp-gles2 and deqp-gles3
                                   # (--api es2|es3 for one)
python3 scripts/deqp.py run 'info.*'                       # dEQP-GLES2
python3 scripts/deqp.py run 'dEQP-GLES3.functional.shaders.*' --timeout 30
python3 scripts/deqp.py run --api es3 'functional.ubo.*'   # same as a dEQP-GLES3. prefix
python3 scripts/deqp.py compare es2-full <run-dir>         # regression check
```

No system EGL/GLES development packages are needed: `build` makes
`libEGL.so`/`libGLESv2.so` symlinks to the cargo output (in `.deqp/lib` for
linking and `$CARGO_TARGET_DIR/deqp-lib` for running), writes an `egl.pc`
for pkg-config, and points cmake at them and at `.deqp/khronos/include`.
It needs cmake, make, a C++ compiler, Python 3, and zlib and libpng
headers.

`run` rebuilds the library (unless `--no-build`), copies it into the run
directory for the length of the run (so a rebuild meanwhile cannot mix two
builds into one set of results), lists the module's cases,
keeps those matching the globs, and runs them in one dEQP process with
`--deqp-surface-type=pbuffer --deqp-gl-config-name=rgba8888d24s8ms0
--deqp-surface-width=256 --deqp-surface-height=256` (a `--deqp-arg` with
the same option overrides a default). The module is dEQP-GLES3 when the
patterns start with `dEQP-GLES3.` or with `--api es3`, else dEQP-GLES2;
dEQP-GLES3 creates an ES 3.0 context. If listing the cases fails, the
script prints dEQP's FATAL line: dEQP initialises a context and builds the
whole test tree before it can list anything, and its `die()` ends with
`raise(SIGKILL)`.

The script watches the `.qpa` log as it grows: a case that runs longer than
`--timeout` seconds is killed and recorded as `Timeout`, a process that
dies mid-case records `Crash`, and the run resumes with the remaining
cases. dEQP also ends its session after a case whose state reset raises a
GL error; the script then restarts it with the remaining cases, giving
each new session a case list about four times as long as the previous
session got through. `scripts/es3-reset-check.py` replays the ES 3.0 part
of that reset through the library and lists the calls that raise errors.
The summary reports how many dEQP sessions a run needed (1 when nothing went
wrong). Each run writes to its own directory,
`runs/deqp/<label>-<timestamp>/`, where the label defaults to `es2-`/`es3-` plus the first
pattern: `log.qpa` (dEQP log of all sessions), `stdout.txt`,
`summary.txt` (counts per status for each group, `--depth` name components
deep, default 3) and `results.tsv` (case, status, detail). Per-session
files are merged into these and deleted when the run ends.

`compare OLD NEW` takes run directories, `results.tsv` files or labels (a
label means the newest run with that label) and prints, per group, the
cases that were fixed (now `Pass`), regressed (were `Pass`), changed between
other statuses, added or removed, then lists the regressed and changed
cases (`--all` also lists the others, `--max N` caps each list,
`--fail-on-regression` exits 1 on any regression).
