//! Executes one case instance the way `glsShaderLibraryCase.js` does: compile,
//! link, compare with the expectation and, for `pass` cases, draw a quad per
//! value column and require every checked pixel to be exactly white.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::panic::{self, AssertUnwindSafe};

use gl_wgpu_glsl::{
    compile, link, CompileOptions, SpecMode, CompiledShader, LinkOptions, LinkedProgram, Stage, Uniform,
    UniformStorage,
};

use crate::gpu::{self, AttribData, Gpu, LazyGpu, DEFAULT_ATTRIB, HEIGHT, WIDTH};
use crate::model::*;
use crate::specialize::program_sources;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ResultClass {
    Pass,
    /// Built as expected, but not drawn (no-GPU mode).
    Built,
    /// Compile/link status differs from the expectation.
    Mismatch,
    /// naga or wgpu rejected a module or pipeline.
    Rejected,
    WrongValues,
    Crash,
}

impl ResultClass {
    pub const ALL: [ResultClass; 6] = [
        ResultClass::Pass,
        ResultClass::Built,
        ResultClass::Mismatch,
        ResultClass::Rejected,
        ResultClass::WrongValues,
        ResultClass::Crash,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ResultClass::Pass => "pass",
            ResultClass::Built => "built",
            ResultClass::Mismatch => "mismatch",
            ResultClass::Rejected => "rejected",
            ResultClass::WrongValues => "wrong_values",
            ResultClass::Crash => "crash",
        }
    }

    pub fn from_name(s: &str) -> Option<ResultClass> {
        Self::ALL.into_iter().find(|c| c.name() == s)
    }

    pub fn is_ok(self) -> bool {
        matches!(self, ResultClass::Pass | ResultClass::Built)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub class: ResultClass,
    /// One line.
    pub reason: String,
}

impl Outcome {
    fn new(class: ResultClass, reason: impl Into<String>) -> Outcome {
        let reason: String = reason.into();
        let mut reason = reason.split_whitespace().collect::<Vec<_>>().join(" ");
        if reason.len() > 300 {
            let mut end = 297;
            while !reason.is_char_boundary(end) {
                end -= 1;
            }
            reason.truncate(end);
            reason += "...";
        }
        Outcome { class, reason }
    }
}

/// Where the detailed log of a run goes (`dump` mode); `None` discards it.
pub type Trace<'a> = Option<&'a mut String>;

macro_rules! trace {
    ($t:expr, $($arg:tt)*) => {
        if let Some(t) = $t.as_deref_mut() {
            let _ = writeln!(t, $($arg)*);
        }
    };
}

thread_local! {
    static PANIC_MESSAGE: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Replaces the panic hook with one that records the message (and location)
/// for [`catch`] instead of printing it.
pub fn install_quiet_panic_hook() {
    panic::set_hook(Box::new(|info| {
        let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
            s.to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "panic".to_string()
        };
        let loc = info
            .location()
            .map(|l| format!(" at {}:{}", l.file(), l.line()))
            .unwrap_or_default();
        PANIC_MESSAGE.with(|m| *m.borrow_mut() = Some(format!("{msg}{loc}")));
    }));
}

fn catch<T>(what: &str, f: impl FnOnce() -> T) -> Result<T, Outcome> {
    PANIC_MESSAGE.with(|m| m.borrow_mut().take());
    panic::catch_unwind(AssertUnwindSafe(f)).map_err(|payload| {
        let msg = PANIC_MESSAGE
            .with(|m| m.borrow_mut().take())
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "panic".into());
        Outcome::new(ResultClass::Crash, format!("panic in {what}: {msg}"))
    })
}

fn first_line(log: &str) -> &str {
    log.lines().find(|l| !l.trim().is_empty()).unwrap_or("(empty info log)")
}

pub const SPEC_ENV: &str = "SHADER_CASES_SPEC";

/// The specification mode from `--spec` (default WebGL).
pub fn spec_mode() -> SpecMode {
    match std::env::var(SPEC_ENV).as_deref() {
        Ok("es") => SpecMode::Es,
        _ => SpecMode::WebGl,
    }
}

/// Runs one instance. With `gpu` set, `pass` cases are drawn; without it they
/// end as [`ResultClass::Built`] after naga validation.
pub fn run_instance(case: &Case, kind: CaseKind, gpu: Option<&LazyGpu>, mut trace: Trace) -> Outcome {
    let sources = program_sources(case, kind);
    trace!(trace, "=== vertex shader ===\n{}", sources.vertex);
    trace!(trace, "=== fragment shader ===\n{}", sources.fragment);

    let opts = CompileOptions {
        mode: spec_mode(),
        ..Default::default()
    };
    let vs = match catch("compile (vertex)", || compile(Stage::Vertex, &sources.vertex, &opts)) {
        Ok(r) => r,
        Err(o) => return o,
    };
    let fs = match catch("compile (fragment)", || compile(Stage::Fragment, &sources.fragment, &opts)) {
        Ok(r) => r,
        Err(o) => return o,
    };
    for (name, r) in [("vertex", &vs), ("fragment", &fs)] {
        match r {
            Ok(s) => trace!(trace, "=== {name} compile: ok ===\n{}", s.info_log()),
            Err(e) => trace!(trace, "=== {name} compile: FAILED ===\n{}", e.info_log),
        }
    }
    let compile_log = |r: &Result<CompiledShader, gl_wgpu_glsl::CompileError>, name: &str| {
        r.as_ref()
            .err()
            .map(|e| format!("{name}: {}", first_line(&e.info_log)))
    };
    let compile_error = compile_log(&vs, "vertex").or_else(|| compile_log(&fs, "fragment"));

    let linked = match (&vs, &fs) {
        (Ok(v), Ok(f)) => {
            let opts = LinkOptions::default();
            match catch("link", || link(v, f, &opts)) {
                Ok(r) => Some(r),
                Err(o) => return o,
            }
        }
        _ => None,
    };
    match &linked {
        Some(Ok(p)) => trace!(trace, "=== link: ok ===\n{}", p.info_log),
        Some(Err(e)) => trace!(trace, "=== link: FAILED ===\n{}", e.info_log),
        None => {}
    }
    let compiles_ok = compile_error.is_none();
    let links_ok = matches!(linked, Some(Ok(_)));
    let link_error = match &linked {
        Some(Err(e)) => Some(first_line(&e.info_log).to_string()),
        _ => None,
    };

    use Expectation::*;
    fn mismatch(r: impl Into<String>) -> Outcome {
        Outcome::new(ResultClass::Mismatch, r)
    }
    match case.expectation {
        Pass | BuildSuccessful => {
            if let Some(e) = compile_error {
                return mismatch(format!("expected build to succeed, compile failed: {e}"));
            }
            if let Some(e) = link_error {
                return mismatch(format!("expected build to succeed, link failed: {e}"));
            }
        }
        CompileFail => {
            if compiles_ok && !links_ok {
                return mismatch(format!(
                    "expected compile to fail, compiled but link failed: {}",
                    link_error.unwrap_or_default()
                ));
            }
            if compiles_ok {
                return mismatch("expected compile to fail, but compiled and linked");
            }
        }
        LinkFail => {
            if let Some(e) = compile_error {
                return mismatch(format!("expected link to fail, compile failed: {e}"));
            }
            if links_ok {
                return mismatch("expected link to fail, but linked");
            }
        }
        CompileOrLinkFail => {
            if compiles_ok && links_ok {
                return mismatch("expected compile or link to fail, but built");
            }
        }
    }
    let program = match linked {
        Some(Ok(p)) => p,
        _ => {
            let what = if compiles_ok { "link failed" } else { "compile failed" };
            return Outcome::new(ResultClass::Pass, what);
        }
    };
    if let Some(t) = trace.as_deref_mut() {
        describe_program(&program, t);
    }

    match gpu {
        None => {
            if let Some(e) = validate(&program) {
                return Outcome::new(ResultClass::Rejected, e);
            }
            let class = if case.expectation == BuildSuccessful {
                ResultClass::Pass
            } else {
                ResultClass::Built
            };
            Outcome::new(class, "built")
        }
        Some(_) if case.expectation == BuildSuccessful => Outcome::new(ResultClass::Pass, "built"),
        Some(lazy) => {
            let gpu = match catch("GPU initialisation", || lazy.get().map_err(|e| e.to_string())) {
                Ok(Ok(gpu)) => gpu,
                Ok(Err(e)) => return Outcome::new(ResultClass::Crash, format!("no GPU: {e}")),
                Err(o) => return o,
            };
            match catch("render", || render(case, kind, &program, gpu, trace)) {
                Ok(o) => o,
                Err(o) => o,
            }
        }
    }
}

/// naga validation of both modules, used when there is no device to do it.
pub fn validate(p: &LinkedProgram) -> Option<String> {
    for (name, module) in [("vertex", &p.vertex), ("fragment", &p.fragment)] {
        let mut v = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::default(),
        );
        if let Err(e) = v.validate(module) {
            return Some(format!("naga validation ({name}): {}", gpu::format_error(e.as_inner())));
        }
    }
    None
}

fn describe_program(p: &LinkedProgram, t: &mut String) {
    let _ = writeln!(t, "=== reflection ===");
    for a in &p.attributes {
        let _ = writeln!(t, "attribute {} {} location {}", a.ty.glsl_name(), a.name, a.location);
    }
    for u in &p.uniforms {
        let _ = writeln!(t, "uniform {} {}[{}] location {} {:?}", u.ty.glsl_name(), u.name, u.array_size, u.location, u.storage);
    }
    for b in &p.uniform_blocks {
        let _ = writeln!(t, "uniform block {} size {} {:?}", b.name, b.data_size, b.binding);
    }
    if let Some(b) = &p.default_block {
        let _ = writeln!(t, "default block {:?} size {}", b.binding, b.size);
    }
    for o in &p.fragment_outputs {
        let _ = writeln!(t, "fragment output {} {} location {}", o.ty.glsl_name(), o.name, o.location);
    }
    let _ = writeln!(t, "=== vertex module ===\n{:#?}", p.vertex);
    let _ = writeln!(t, "=== fragment module ===\n{:#?}", p.fragment);
}

/// `gl.getUniformLocation(program, name)`: the uniform entry and array element.
fn find_uniform<'a>(p: &'a LinkedProgram, name: &str) -> Option<(&'a Uniform, u32)> {
    if let Some(u) = p.uniforms.iter().find(|u| u.name == name) {
        return Some((u, 0));
    }
    let with_index = format!("{name}[0]");
    if let Some(u) = p.uniforms.iter().find(|u| u.name == with_index) {
        return Some((u, 0));
    }
    let (base, rest) = name.rsplit_once('[')?;
    let index: u32 = rest.strip_suffix(']')?.parse().ok()?;
    let u = p.uniforms.iter().find(|u| u.name == format!("{base}[0]"))?;
    (index < u.array_size).then_some((u, index))
}

/// Writes one value entry into the default-block bytes as `glUniform*` would.
fn set_uniform(
    p: &LinkedProgram,
    block: &mut [u8],
    block_data: &mut [Vec<u8>],
    name: &str,
    value: &Value,
    column: usize,
    trace: &mut Trace,
) {
    let Some((u, element)) = find_uniform(p, name) else {
        if set_block_member(p, block_data, name, value, column) {
            trace!(trace, "uniform block member {name} = {:?}", value.entry(column));
        } else {
            trace!(trace, "warning: uniform {name} has no location; not set");
        }
        return;
    };
    if u.ty.glsl_name() != value.data_type.name() {
        trace!(
            trace,
            "warning: uniform {name} is {} but the value is {}; not set",
            u.ty.glsl_name(),
            value.data_type.name()
        );
        return;
    }
    let UniformStorage::DefaultBlock {
        offset,
        array_stride,
        matrix_stride,
    } = u.storage
    else {
        trace!(trace, "warning: uniform {name} is not in the default block; not set");
        return;
    };
    let base = (offset + element * array_stride) as usize;
    let (cols, rows) = value.data_type.shape();
    let words: Vec<[u8; 4]> = match value.entry(column) {
        Elements::Float(v) => v.iter().map(|x| x.to_le_bytes()).collect(),
        Elements::Int(v) => v.iter().map(|x| x.to_le_bytes()).collect(),
        Elements::Uint(v) => v.iter().map(|x| x.to_le_bytes()).collect(),
        Elements::Bool(v) => v.iter().map(|x| (*x as u32).to_le_bytes()).collect(),
    };
    for c in 0..cols {
        for r in 0..rows {
            let at = base + c * matrix_stride as usize + r * 4;
            if at + 4 > block.len() {
                trace!(trace, "warning: uniform {name} lies outside the default block");
                return;
            }
            block[at..at + 4].copy_from_slice(&words[c * rows + r]);
        }
    }
    trace!(trace, "uniform {name} = {:?} at byte {base}", value.entry(column));
}

fn value_words(value: &Value, column: usize) -> Vec<[u8; 4]> {
    match value.entry(column) {
        Elements::Float(v) => v.iter().map(|x| x.to_le_bytes()).collect(),
        Elements::Int(v) => v.iter().map(|x| x.to_le_bytes()).collect(),
        Elements::Uint(v) => v.iter().map(|x| x.to_le_bytes()).collect(),
        Elements::Bool(v) => v.iter().map(|x| (*x as u32).to_le_bytes()).collect(),
    }
}

/// Writes a value into the first uniform block that has a member `name`
/// (`B.m`, `m`, `m[i]`); not part of the WebGL runner, which has no blocks.
fn set_block_member(p: &LinkedProgram, data: &mut [Vec<u8>], name: &str, value: &Value, column: usize) -> bool {
    let (base_name, index) = match name.rsplit_once('[') {
        Some((b, rest)) if rest.ends_with(']') => match rest[..rest.len() - 1].parse::<u32>() {
            Ok(i) => (b.to_string(), i),
            Err(_) => (name.to_string(), 0),
        },
        _ => (name.to_string(), 0),
    };
    for (bi, b) in p.uniform_blocks.iter().enumerate() {
        let m = b.members.iter().find(|m| m.name == name || m.name == format!("{name}[0]"))
            .map(|m| (m, 0))
            .or_else(|| b.members.iter().find(|m| m.name == format!("{base_name}[0]")).map(|m| (m, index)));
        let Some((m, element)) = m else { continue };
        if m.ty.glsl_name() != value.data_type.name() || element >= m.array_size {
            return false;
        }
        let words = value_words(value, column);
        let (cols, rows) = value.data_type.shape();
        let base = (m.offset + element * m.array_stride) as usize;
        for c in 0..cols {
            for r in 0..rows {
                let at = if m.row_major {
                    base + r * m.matrix_stride as usize + c * 4
                } else {
                    base + c * m.matrix_stride as usize + r * 4
                };
                if at + 4 > data[bi].len() {
                    return false;
                }
                data[bi][at..at + 4].copy_from_slice(&words[c * rows + r]);
            }
        }
        return true;
    }
    false
}

fn as_floats(e: &Elements) -> Vec<f32> {
    match e {
        Elements::Float(v) => v.clone(),
        Elements::Int(v) => v.iter().map(|x| *x as f32).collect(),
        Elements::Uint(v) => v.iter().map(|x| *x as f32).collect(),
        Elements::Bool(v) => v.iter().map(|x| *x as u32 as f32).collect(),
    }
}

fn describe_values(block: &ValueBlock, column: usize) -> String {
    block
        .values
        .iter()
        .map(|v| {
            let storage = match v.storage {
                Storage::Input => "input",
                Storage::Output => "output",
                Storage::Uniform => "uniform",
            };
            format!("{storage} {} {} = {:?}", v.data_type.name(), v.name, v.entry(column))
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Draws every value column of a built `pass` case and checks the pixels.
pub fn render(case: &Case, kind: CaseKind, p: &LinkedProgram, gpu: &Gpu, mut trace: Trace) -> Outcome {
    let prep = match gpu.prepare(p) {
        Ok(prep) => prep,
        Err(e) => return Outcome::new(ResultClass::Rejected, e),
    };
    let Some(position) = p.attributes.iter().find(|a| a.name == "dEQP_Position") else {
        return Outcome::new(ResultClass::WrongValues, "no location found for attribute 'dEQP_Position'");
    };
    let positions: AttribData = [
        [-1.0, -1.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0, 1.0],
        [1.0, -1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
    ];

    let default_size = p.default_block.map_or(0, |b| b.size as usize);
    let empty = ValueBlock::default();
    let blocks: Vec<&ValueBlock> = if case.value_blocks.is_empty() {
        vec![&empty]
    } else {
        case.value_blocks.iter().collect()
    };
    let block_count = blocks.len();
    for (block_index, block) in blocks.into_iter().enumerate() {
        let columns = block.array_length.max(1);
        for column in 0..columns {
            let mut attribs: BTreeMap<u32, AttribData> = BTreeMap::new();
            attribs.insert(position.location, positions);
            for v in block.values.iter().filter(|v| v.storage == Storage::Input) {
                let prefix = if kind == CaseKind::FragmentOnly
                    || v.data_type.scalar_type() != ScalarType::Float
                {
                    "a_"
                } else {
                    ""
                };
                let name = format!("{prefix}{}", v.name);
                let Some(attr) = p.attributes.iter().find(|a| a.name == name) else {
                    trace!(trace, "warning: no location found for attribute '{name}'");
                    continue;
                };
                let scalars = as_floats(&v.entry(column));
                let (cols, rows) = v.data_type.shape();
                for c in 0..cols {
                    let mut value = DEFAULT_ATTRIB;
                    for r in 0..rows.min(4) {
                        value[r] = scalars[c * rows + r];
                    }
                    attribs.insert(attr.location + c as u32, [value; 4]);
                }
            }
            let mut uniforms = vec![0u8; default_size];
            write_integer_sampler_state(p, &mut uniforms);
            let mut block_data: Vec<Vec<u8>> =
                p.uniform_blocks.iter().map(|b| vec![0u8; b.data_size as usize]).collect();
            for v in &block.values {
                match v.storage {
                    Storage::Output => {
                        set_uniform(p, &mut uniforms, &mut block_data, &format!("ref_{}", v.name), v, column, &mut trace)
                    }
                    Storage::Uniform => set_uniform(p, &mut uniforms, &mut block_data, &v.name, v, column, &mut trace),
                    Storage::Input => {}
                }
            }
            let pixels = match gpu.draw(&prep, &attribs, &uniforms, &block_data) {
                Ok(px) => px,
                Err(e) => return Outcome::new(ResultClass::Rejected, format!("draw: {e}")),
            };
            if let Some(failure) = check_pixels(&pixels) {
                let where_ = format!(
                    "value block {}/{}, sub-case {}/{}",
                    block_index + 1,
                    block_count,
                    column + 1,
                    columns
                );
                trace!(trace, "{where_}: {failure}\nvalues: {}", describe_values(block, column));
                return Outcome::new(
                    ResultClass::WrongValues,
                    format!("{where_}: expected white, {failure}; {}", describe_values(block, column)),
                );
            }
            trace!(trace, "value block {}, sub-case {}: white", block_index + 1, column + 1);
        }
    }
    Outcome::new(ResultClass::Pass, "rendered white")
}

/// The reference's `checkPixels` over `x` in `[minX, maxX]` and `y` in
/// `[minY, maxY]` (both ends included), comparing RGB only. GL row `y` is
/// texture row `y` under the agreed convention.
pub fn check_pixels(pixels: &[u8]) -> Option<String> {
    let (w, h) = (WIDTH as f64, HEIGHT as f64);
    let min_x = (0.0 * w + 1.0).ceil() as usize;
    let max_x = (1.0 * w - 0.5).floor() as usize;
    let min_y = (0.0 * h + 1.0).ceil() as usize;
    let max_y = (1.0 * h - 0.5).floor() as usize;
    let rgb = |x: usize, y: usize| {
        let i = (y * WIDTH as usize + x) * 4;
        [pixels[i], pixels[i + 1], pixels[i + 2]]
    };
    let mut counts: BTreeMap<[u8; 3], usize> = BTreeMap::new();
    let mut first_bad = None;
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let c = rgb(x, y);
            *counts.entry(c).or_default() += 1;
            if c != [255, 255, 255] && first_bad.is_none() {
                first_bad = Some((x, y, c));
            }
        }
    }
    let (x, y, c) = first_bad?;
    let total: usize = counts.values().sum();
    let what = if counts.len() == 1 && c == [0, 0, 0] {
        "got all black (comparison false)".to_string()
    } else if counts.len() == 1 && c == [32, 64, 128] {
        "got only the clear colour (nothing drawn)".to_string()
    } else {
        let mut by_count: Vec<_> = counts.into_iter().collect();
        by_count.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        let top: Vec<String> = by_count
            .iter()
            .take(3)
            .map(|(c, n)| format!("rgb({},{},{})x{n}", c[0], c[1], c[2]))
            .collect();
        format!(
            "first wrong pixel ({x},{y}) = rgb({},{},{}); colours {} of {total}",
            c[0],
            c[1],
            c[2],
            top.join(" ")
        )
    };
    Some(what)
}

/// Sampler state for integer samplers, by position in
/// `internal.integer_samplers`: wrap `REPEAT`, `MIRRORED_REPEAT`,
/// `CLAMP_TO_EDGE` in turn on every axis, `NEAREST_MIPMAP_NEAREST`, levels
/// 0 to 1, LOD range -1000 to 1000.
fn write_integer_sampler_state(p: &LinkedProgram, bytes: &mut [u8]) {
    for (k, s) in p.internal.integer_samplers.iter().enumerate() {
        let wrap = (k as u32 + 1) % 3;
        let words = [
            wrap | wrap << 4 | wrap << 8 | 1 << 12,
            1 << 16,
            (-1000.0f32).to_bits(),
            1000.0f32.to_bits(),
        ];
        let o = s.offset as usize;
        for (i, w) in words.iter().enumerate() {
            if let Some(d) = bytes.get_mut(o + 4 * i..o + 4 * i + 4) {
                d.copy_from_slice(&w.to_le_bytes());
            }
        }
    }
}
