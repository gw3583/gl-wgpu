use gl_wgpu_glsl::{SamplerDim, ScalarKind, UniformStorage};

use crate::format::SampleKind;

use crate::backend::types::*;
use crate::backend::Transient;
use crate::framebuffer::draw_target_of;
use crate::gl;
use crate::small_vec::SmallVec;
use crate::store::Key;
use crate::vertex::{is_packed, type_size, CurrentAttrib, VertexAttrib};
use crate::{Context, GlError};

enum Source {
    Arrays { first: u32, count: u32 },
    /// Indices prepared from client memory.
    Indices(PreparedIndices),
    /// Indices prepared from the element buffer: its `index_cache` entry.
    CachedIndices(Key, usize),
}

/// What an indexed draw draws, after restart handling, fan and loop
/// rewriting and provoking-vertex rotation.
#[derive(Clone, Copy)]
struct IndexSummary {
    topo: Topology,
    count: u32,
    /// Bound from the element buffer at this byte offset, in this format.
    direct: Option<(usize, IndexFormat)>,
    format: IndexFormat,
    /// Lowest and highest index drawn, other than restart indices.
    range: Option<(u32, u32)>,
}

pub(crate) struct PreparedIndices {
    summary: IndexSummary,
    /// The indices in `summary.format` when they are not bound directly.
    bytes: Vec<u8>,
}

/// The arguments an element buffer's indices were prepared for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct IndexKey {
    mode: u32,
    ty: u32,
    offset: usize,
    count: usize,
    restart: bool,
    flat: bool,
}

/// An element buffer's indices prepared for a draw, kept until the buffer's
/// data changes (`Buffer::index_cache`). `prepared` is `None` when nothing is
/// drawn; `upload` is the arena copy of `prepared.bytes`.
pub(crate) struct IndexCacheEntry {
    key: IndexKey,
    prepared: Option<PreparedIndices>,
    upload: Option<Transient>,
}

/// Index preparations kept per element buffer.
const INDEX_CACHE_ENTRIES: usize = 16;

/// Prepares `list` (with restart indices already `RESTART` when `restart`)
/// for drawing with `mode`. `direct` is where the element buffer could be
/// bound as is. `None` if nothing is drawn.
fn prepare_indices(mode: u32, mut list: Vec<u32>, mut direct: Option<(usize, IndexFormat)>, restart: bool, flat: bool) -> Option<PreparedIndices> {
    let mut topo = topology(mode);
    if restart && list.contains(&RESTART) {
        // wgpu restarts strips at the same fixed index as GL.
        let native = topo.is_strip() && direct.is_some();
        if !native {
            let (t, split) = split_restart(mode, &list);
            if split.is_empty() {
                return None;
            }
            topo = t;
            list = split;
            direct = None;
        }
    } else {
        // Indexed strips enable primitive restart in wgpu; without GL
        // primitive restart a 16-bit 0xFFFF must not reach wgpu as a
        // 16-bit index.
        if topo.is_strip() && list.contains(&0xffff) {
            direct = direct.filter(|d| d.1 == IndexFormat::U32);
        }
        if let Some((t, rewritten)) = rewrite(mode, &list) {
            topo = t;
            list = rewritten;
            direct = None;
        } else if matches!(mode, gl::TRIANGLE_FAN | gl::LINE_LOOP) {
            return None;
        }
    }
    if flat && topo != Topology::Points {
        let (t, rotated) = last_vertex_first(topo, &list);
        if rotated.is_empty() {
            return None;
        }
        topo = t;
        list = rotated;
        direct = None;
    }
    let mut it = list.iter().copied().filter(|&i| i != RESTART);
    let range = it.next().map(|first| it.fold((first, first), |(lo, hi), i| (lo.min(i), hi.max(i))));
    let (bytes, format) = match direct {
        Some((_, f)) => (Vec::new(), f),
        None => index_bytes(&list),
    };
    Some(PreparedIndices {
        summary: IndexSummary {
            topo,
            count: list.len() as u32,
            direct,
            format,
            range,
        },
        bytes,
    })
}

/// Decodes `count` indices of type `ty` at `offset` in `data` and prepares
/// them; `element_buffer` says whether `data` is the bound element buffer.
fn prepare_element_indices(mode: u32, data: &[u8], ty: u32, offset: usize, element_buffer: bool, restart: bool, flat: bool) -> Option<PreparedIndices> {
    let mut indices = decode_indices(data, ty);
    if restart {
        let fixed = match ty {
            gl::UNSIGNED_BYTE => 0xff,
            gl::UNSIGNED_SHORT => 0xffff,
            _ => u32::MAX,
        };
        for i in &mut indices {
            if *i == fixed {
                *i = RESTART;
            }
        }
    }
    let direct = if !element_buffer {
        None
    } else if ty == gl::UNSIGNED_SHORT && offset % 2 == 0 {
        Some((offset, IndexFormat::U16))
    } else if ty == gl::UNSIGNED_INT && offset % 4 == 0 {
        Some((offset, IndexFormat::U32))
    } else {
        None
    };
    prepare_indices(mode, indices, direct, restart, flat)
}

/// Buffers reused by every draw.
#[derive(Default)]
pub(crate) struct DrawScratch {
    layouts: VertexLayouts,
    converted: Vec<u8>,
}

/// A restart index after decoding, whatever the index type.
const RESTART: u32 = u32::MAX;

/// Where one shader input location gets its data.
#[derive(Clone, Copy)]
enum Input {
    Direct { attrib: VertexAttrib, format: VFormat },
    Convert { attrib: VertexAttrib },
    Constant(CurrentAttrib),
}

#[derive(Clone, Copy)]
struct InputSlot {
    location: u32,
    kind: ScalarKind,
    input: Input,
}

/// The largest point size drawn (`ALIASED_POINT_SIZE_RANGE`).
pub(crate) const MAX_POINT_SIZE: f32 = 256.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum DrawPass {
    Normal,
    /// Transform feedback capture without rasterization.
    CaptureOnly,
    /// Rasterization of a draw already captured.
    NoCapture,
}

pub(crate) fn vertices_per_primitive(mode: u32) -> i32 {
    match mode {
        gl::LINES => 2,
        gl::TRIANGLES => 3,
        _ => 1,
    }
}

fn is_draw_mode(mode: u32) -> bool {
    mode <= gl::TRIANGLE_FAN
}

/// The wgpu vertex format that fetches a GL array as GL would for a shader
/// input of `kind`, if there is one.
fn direct_format(a: &VertexAttrib, kind: ScalarKind) -> Option<VFormat> {
    let n = a.size as u8;
    if n == 3 && !matches!(a.ty, gl::FLOAT | gl::INT | gl::UNSIGNED_INT) {
        return None;
    }
    let int = kind == ScalarKind::Int;
    let uint = kind == ScalarKind::Uint;
    Some(match (a.ty, a.normalized, a.integer) {
        (gl::FLOAT, _, false) if !int && !uint => VFormat::Float32(n),
        (gl::HALF_FLOAT, _, false) if !int && !uint => VFormat::Float16(n),
        (gl::UNSIGNED_BYTE, true, false) if !int && !uint => VFormat::Unorm8(n),
        (gl::BYTE, true, false) if !int && !uint => VFormat::Snorm8(n),
        (gl::UNSIGNED_SHORT, true, false) if !int && !uint => VFormat::Unorm16(n),
        (gl::SHORT, true, false) if !int && !uint => VFormat::Snorm16(n),
        (gl::BYTE, _, true) if int => VFormat::Sint8(n),
        (gl::SHORT, _, true) if int => VFormat::Sint16(n),
        (gl::INT, _, true) if int => VFormat::Sint32(n),
        (gl::UNSIGNED_BYTE, _, true) if uint => VFormat::Uint8(n),
        (gl::UNSIGNED_SHORT, _, true) if uint => VFormat::Uint16(n),
        (gl::UNSIGNED_INT, _, true) if uint => VFormat::Uint32(n),
        _ => return None,
    })
}

fn half_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as f32;
    sign * match exp {
        0 => mant * 2f32.powi(-24),
        31 if mant == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + mant / 1024.0) * 2f32.powi(exp - 15),
    }
}

fn read_component(ty: u32, normalized: bool, b: &[u8]) -> f64 {
    let snorm = |v: f64, max: f64| if normalized { (v / max).max(-1.0) } else { v };
    let unorm = |v: f64, max: f64| if normalized { v / max } else { v };
    match ty {
        gl::FLOAT => f32::from_ne_bytes([b[0], b[1], b[2], b[3]]) as f64,
        gl::HALF_FLOAT => half_to_f32(u16::from_ne_bytes([b[0], b[1]])) as f64,
        gl::FIXED => i32::from_ne_bytes([b[0], b[1], b[2], b[3]]) as f64 / 65536.0,
        gl::BYTE => snorm(b[0] as i8 as f64, 127.0),
        gl::UNSIGNED_BYTE => unorm(b[0] as f64, 255.0),
        gl::SHORT => snorm(i16::from_ne_bytes([b[0], b[1]]) as f64, 32767.0),
        gl::UNSIGNED_SHORT => unorm(u16::from_ne_bytes([b[0], b[1]]) as f64, 65535.0),
        gl::INT => snorm(i32::from_ne_bytes([b[0], b[1], b[2], b[3]]) as f64, 2147483647.0),
        gl::UNSIGNED_INT => unorm(u32::from_ne_bytes([b[0], b[1], b[2], b[3]]) as f64, 4294967295.0),
        _ => 0.0,
    }
}

/// The components of one array element, before conversion to the shader
/// input type.
fn read_element(a: &VertexAttrib, b: Option<&[u8]>) -> ([f64; 4], usize) {
    let mut out = [0.0; 4];
    if is_packed(a.ty) {
        let v = b.map_or(0, |b| u32::from_ne_bytes([b[0], b[1], b[2], b[3]]));
        let bits = [10, 10, 10, 2];
        let mut shift = 0;
        for (c, &n) in bits.iter().enumerate() {
            let raw = (v >> shift) & ((1 << n) - 1);
            shift += n;
            out[c] = if a.ty == gl::UNSIGNED_INT_2_10_10_10_REV {
                let x = raw as f64;
                if a.normalized { x / ((1u32 << n) - 1) as f64 } else { x }
            } else {
                let x = ((raw << (32 - n)) as i32 >> (32 - n)) as f64;
                if a.normalized { (x / ((1u32 << (n - 1)) - 1) as f64).max(-1.0) } else { x }
            };
        }
        return (out, 4);
    }
    let esize = type_size(a.ty).unwrap() as usize;
    for (c, v) in out.iter_mut().enumerate().take(a.size as usize) {
        *v = b
            .and_then(|b| b.get(c * esize..(c + 1) * esize))
            .map_or(0.0, |b| read_component(a.ty, a.normalized, b));
    }
    (out, a.size as usize)
}

fn converted_bytes(kind: ScalarKind, v: f64) -> [u8; 4] {
    match kind {
        ScalarKind::Int => (v as i64 as i32).to_ne_bytes(),
        ScalarKind::Uint => (v as i64 as u32).to_ne_bytes(),
        _ => (v as f32).to_ne_bytes(),
    }
}

fn converted_format(kind: ScalarKind, n: u8) -> VFormat {
    match kind {
        ScalarKind::Int => VFormat::Sint32(n),
        ScalarKind::Uint => VFormat::Uint32(n),
        _ => VFormat::Float32(n),
    }
}

fn converted_components(a: &VertexAttrib) -> u32 {
    if is_packed(a.ty) {
        4
    } else {
        a.size
    }
}

fn decode_indices(data: &[u8], ty: u32) -> Vec<u32> {
    match ty {
        gl::UNSIGNED_BYTE => data.iter().map(|&b| b as u32).collect(),
        gl::UNSIGNED_SHORT => data
            .chunks_exact(2)
            .map(|c| u16::from_ne_bytes([c[0], c[1]]) as u32)
            .collect(),
        _ => data
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    }
}

/// Rewrites fans and loops as lists and strips.
fn rewrite(mode: u32, indices: &[u32]) -> Option<(Topology, Vec<u32>)> {
    match mode {
        gl::TRIANGLE_FAN => {
            if indices.len() < 3 {
                return None;
            }
            let mut out = Vec::with_capacity((indices.len() - 2) * 3);
            for i in 1..indices.len() - 1 {
                out.extend_from_slice(&[indices[0], indices[i], indices[i + 1]]);
            }
            Some((Topology::Triangles, out))
        }
        gl::LINE_LOOP => {
            if indices.len() < 2 {
                return None;
            }
            let mut out = indices.to_vec();
            out.push(indices[0]);
            Some((Topology::LineStrip, out))
        }
        _ => None,
    }
}

fn topology(mode: u32) -> Topology {
    match mode {
        gl::POINTS => Topology::Points,
        gl::LINES => Topology::Lines,
        gl::LINE_STRIP => Topology::LineStrip,
        gl::TRIANGLES => Topology::Triangles,
        _ => Topology::TriangleStrip,
    }
}

/// Rewrites a primitive list so that each primitive starts with GL's
/// provoking (last) vertex, keeping the winding: wgpu flat inputs take the
/// first vertex. Strips become lists.
fn last_vertex_first(topo: Topology, indices: &[u32]) -> (Topology, Vec<u32>) {
    let mut out = Vec::new();
    for seg in indices.split(|&i| i == RESTART) {
        match topo {
            Topology::Triangles => {
                for t in seg.chunks_exact(3) {
                    out.extend_from_slice(&[t[2], t[0], t[1]]);
                }
            }
            Topology::TriangleStrip => {
                for i in 0..seg.len().saturating_sub(2) {
                    let (a, b, c) = if i % 2 == 0 {
                        (seg[i], seg[i + 1], seg[i + 2])
                    } else {
                        (seg[i + 1], seg[i], seg[i + 2])
                    };
                    out.extend_from_slice(&[c, a, b]);
                }
            }
            Topology::Lines => {
                for l in seg.chunks_exact(2) {
                    out.extend_from_slice(&[l[1], l[0]]);
                }
            }
            Topology::LineStrip => {
                for w in seg.windows(2) {
                    out.extend_from_slice(&[w[1], w[0]]);
                }
            }
            Topology::Points => out.extend_from_slice(seg),
        }
    }
    let topo = match topo {
        Topology::TriangleStrip => Topology::Triangles,
        Topology::LineStrip => Topology::Lines,
        t => t,
    };
    (topo, out)
}

/// Index data for wgpu; `RESTART` becomes the format's restart value.
fn index_bytes(indices: &[u32]) -> (Vec<u8>, IndexFormat) {
    if indices.iter().all(|&i| i < 0xffff || i == RESTART) {
        (indices.iter().flat_map(|&i| (i as u16).to_ne_bytes()).collect(), IndexFormat::U16)
    } else {
        (indices.iter().flat_map(|&i| i.to_ne_bytes()).collect(), IndexFormat::U32)
    }
}

/// Splits an index list at restart indices into the primitives GL draws:
/// list topologies drop incomplete primitives per segment, fans and loops are
/// rewritten per segment, and strips keep `RESTART` between segments.
fn split_restart(mode: u32, indices: &[u32]) -> (Topology, Vec<u32>) {
    let topo = match mode {
        gl::LINE_LOOP => Topology::LineStrip,
        gl::TRIANGLE_FAN => Topology::Triangles,
        m => topology(m),
    };
    let mut out = Vec::new();
    for seg in indices.split(|&i| i == RESTART) {
        match mode {
            gl::POINTS => out.extend_from_slice(seg),
            gl::LINES => out.extend_from_slice(&seg[..seg.len() / 2 * 2]),
            gl::TRIANGLES => out.extend_from_slice(&seg[..seg.len() / 3 * 3]),
            gl::TRIANGLE_FAN => {
                if let Some((_, r)) = rewrite(mode, seg) {
                    out.extend(r);
                }
            }
            _ => {
                let seg = if mode == gl::LINE_LOOP {
                    match rewrite(mode, seg) {
                        Some((_, r)) => r,
                        None => continue,
                    }
                } else {
                    seg.to_vec()
                };
                if seg.is_empty() {
                    continue;
                }
                if !out.is_empty() {
                    out.push(RESTART);
                }
                out.extend(seg);
            }
        }
    }
    (topo, out)
}

impl Context {
    fn has_complete_framebuffer(&mut self) -> bool {
        let ok = self.draw_target().is_ok();
        if !ok {
            self.record_error(GlError::InvalidFramebufferOperation);
        }
        ok
    }

    /// Clips the scissor box to the target; `None` if nothing is inside.
    pub(crate) fn scissor_rect(&self, width: u32, height: u32) -> Option<[u32; 4]> {
        if !self.state.scissor_test {
            return Some([0, 0, width, height]);
        }
        let s = self.state.scissor;
        let (_, (x, y), (w, h)) = crate::framebuffer::clip_rect(s.x, s.y, s.width, s.height, width, height)?;
        Some([x, y, w, h])
    }

    pub fn clear(&mut self, mask: u32) {
        if mask & !(gl::COLOR_BUFFER_BIT | gl::DEPTH_BUFFER_BIT | gl::STENCIL_BUFFER_BIT) != 0 {
            return self.record_error(GlError::InvalidValue);
        }
        if !self.has_complete_framebuffer() || self.state.rasterizer_discard {
            return;
        }
        let target = draw_target_of!(self).unwrap();
        if target.colors.iter().all(|c| c.is_none()) && target.depth_stencil.is_none() {
            return;
        }
        let Some(scissor) = self.scissor_rect(target.width, target.height) else {
            return;
        };
        let full = scissor == [0, 0, target.width, target.height];
        let s = &self.state;
        let mut ops = ClearOps {
            color_mask: s.color_mask,
            stencil_write_mask: s.stencil_front.write_mask,
            scissor,
            ..Default::default()
        };
        if mask & gl::COLOR_BUFFER_BIT != 0 {
            ops.colors = target
                .colors
                .iter()
                .map(|c| {
                    let c = (*c)?;
                    let mut v = s.clear_color.map(|x| x as f64);
                    let mut m = s.color_mask;
                    if c.alpha_masked {
                        v[3] = 1.0;
                        m[3] = true;
                    }
                    if m.iter().all(|x| *x) && full {
                        Some(ClearAspect::Full(v))
                    } else if m[..3].iter().any(|x| *x) || (m[3] && !c.alpha_masked) {
                        Some(ClearAspect::Partial(v))
                    } else {
                        None
                    }
                })
                .collect();
        }
        if mask & gl::DEPTH_BUFFER_BIT != 0 && target.has_depth() && s.depth_mask {
            let d = s.clear_depth;
            ops.depth = Some(if full { ClearAspect::Full(d) } else { ClearAspect::Partial(d) });
        }
        if mask & gl::STENCIL_BUFFER_BIT != 0 && target.has_stencil() {
            let wm = s.stencil_front.write_mask & 0xff;
            let v = (s.clear_stencil as u32) & 0xff;
            if wm == 0xff && full {
                ops.stencil = Some(ClearAspect::Full(v));
            } else if wm != 0 {
                ops.stencil = Some(ClearAspect::Partial(v));
            }
        }
        self.gpu.clear(&target, &ops);
    }

    pub fn flush(&mut self) {
        self.gpu.submit();
    }

    pub fn finish(&mut self) {
        self.gpu.finish();
    }

    pub fn draw_arrays(&mut self, mode: u32, first: i32, count: i32) {
        self.draw_arrays_impl(mode, first, count, 1)
    }

    pub(crate) fn draw_arrays_impl(&mut self, mode: u32, first: i32, count: i32, instances: i32) {
        if !is_draw_mode(mode) {
            return self.record_error(GlError::InvalidEnum);
        }
        if first < 0 || count < 0 || instances < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        if self.tf_active_unpaused() && mode != self.tf.primitive_mode {
            return self.record_error(GlError::InvalidOperation);
        }
        let count = if self.tf_active_unpaused() { count - count % vertices_per_primitive(mode) } else { count };
        if !self.draw_prechecks() || count == 0 || instances == 0 {
            return;
        }
        self.pull_draw_buffers();
        if (first as u64 + count as u64) > u32::MAX as u64 {
            return;
        }
        self.draw_common(
            mode,
            Source::Arrays {
                first: first as u32,
                count: count as u32,
            },
            instances as u32,
        );
    }

    pub fn draw_elements(&mut self, mode: u32, count: i32, ty: u32, indices: usize) {
        self.draw_elements_impl(mode, count, ty, indices, 1)
    }

    pub(crate) fn draw_elements_impl(&mut self, mode: u32, count: i32, ty: u32, indices: usize, instances: i32) {
        if !is_draw_mode(mode) {
            return self.record_error(GlError::InvalidEnum);
        }
        if count < 0 || instances < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        if self.tf_active_unpaused() {
            return self.record_error(GlError::InvalidOperation);
        }
        let size = match ty {
            gl::UNSIGNED_BYTE => 1,
            gl::UNSIGNED_SHORT => 2,
            gl::UNSIGNED_INT if self.es3 => 4,
            _ => return self.record_error(GlError::InvalidEnum),
        };
        if !self.draw_prechecks() || count == 0 || instances == 0 {
            return;
        }
        let len = count as usize * size;
        if self.vao.element_buffer.is_none() && self.client_memory.as_ref().and_then(|m| m.read(indices, len)).is_none() {
            return self.record_error(GlError::InvalidOperation);
        }
        self.pull_draw_buffers();
        let restart = self.state.primitive_restart_fixed_index;
        let flat = self.current_executable().is_some_and(|e| e.linked.has_flat_varyings);
        let source = match self.vao.element_buffer {
            Some(k) => {
                let key = IndexKey {
                    mode,
                    ty,
                    offset: indices,
                    count: count as usize,
                    restart,
                    flat,
                };
                let b = self.buffers.get_mut(k).unwrap();
                let entry = match b.index_cache.iter().position(|e| e.key == key) {
                    Some(i) => i,
                    None => {
                        let Some(data) = indices.checked_add(len).and_then(|end| b.data.get(indices..end)) else {
                            return;
                        };
                        let prepared = prepare_element_indices(mode, data, ty, indices, true, restart, flat);
                        if b.index_cache.len() >= INDEX_CACHE_ENTRIES {
                            b.index_cache.remove(0);
                        }
                        b.index_cache.push(IndexCacheEntry {
                            key,
                            prepared,
                            upload: None,
                        });
                        b.index_cache.len() - 1
                    }
                };
                Source::CachedIndices(k, entry)
            }
            None => {
                let data = self.client_memory.as_ref().and_then(|m| m.read(indices, len)).unwrap();
                match prepare_element_indices(mode, data, ty, indices, false, restart, flat) {
                    Some(p) => Source::Indices(p),
                    None => return,
                }
            }
        };
        self.draw_common(mode, source, instances as u32);
    }

    fn draw_prechecks(&mut self) -> bool {
        let mapped = self.is_mapped(self.vao.element_buffer)
            || self.vao.attribs.iter().any(|a| a.enabled && self.is_mapped(a.buffer));
        if mapped {
            self.record_error(GlError::InvalidOperation);
            return false;
        }
        if !self.has_complete_framebuffer() {
            return false;
        }
        let s = &self.state;
        let dual_source = s.blend
            && [s.blend_src_rgb, s.blend_dst_rgb, s.blend_src_alpha, s.blend_dst_alpha]
                .iter()
                .any(|f| crate::state::is_src1_factor(*f));
        if dual_source && self.draw_target().is_ok_and(|t| t.colors.iter().flatten().count() > 1) {
            self.record_error(GlError::InvalidOperation);
            return false;
        }
        let Some(exec) = self.bindings.executable else {
            return false;
        };
        if self.sampler_conflict(exec).is_some() {
            self.record_error(GlError::InvalidOperation);
            return false;
        }
        true
    }

    /// Picks a source for every shader input location.
    fn vertex_inputs(&self) -> SmallVec<InputSlot, 16> {
        let exec = self.current_executable().unwrap();
        let mut inputs: SmallVec<InputSlot, 16> = SmallVec::new();
        for a in &exec.linked.attributes {
            let (cols, _) = a.ty.shape().unwrap_or((1, 4));
            let kind = match a.ty.scalar_kind() {
                Some(k @ (ScalarKind::Int | ScalarKind::Uint)) => k,
                _ => ScalarKind::Float,
            };
            let n = cols * a.array_size.max(1);
            for loc in a.location..a.location + n {
                if inputs.iter().any(|i| i.location == loc) {
                    continue;
                }
                let Some(attrib) = self.vao.attribs.get(loc as usize).copied() else {
                    continue;
                };
                let input = if !attrib.enabled {
                    Input::Constant(self.current_attribs[loc as usize])
                } else {
                    let stride = attrib.effective_stride();
                    let direct = direct_format(&attrib, kind).filter(|_| {
                        attrib.buffer.is_some()
                            && attrib.divisor <= 1
                            && attrib.pointer % 4 == 0
                            && stride % 4 == 0
                            && stride >= attrib.element_size()
                            && stride <= self.gpu.limits.max_vertex_buffer_array_stride
                    });
                    match direct {
                        Some(format) => Input::Direct { attrib, format },
                        None => Input::Convert { attrib },
                    }
                };
                inputs.push(InputSlot { location: loc, kind, input });
            }
        }
        let max_direct = self.gpu.limits.max_vertex_buffers.saturating_sub(3) as usize;
        let mut direct = 0;
        for slot in inputs.iter_mut() {
            if let Input::Direct { attrib, .. } = slot.input {
                direct += 1;
                if direct > max_direct {
                    slot.input = Input::Convert { attrib };
                }
            }
        }
        inputs
    }

    /// Converts `attrib`'s elements `lo..=hi` to 32-bit components of
    /// `kind`, writing element `element_of(row)` at `offset` in each
    /// `row_size`-byte row of `out`.
    #[allow(clippy::too_many_arguments)]
    fn convert_attrib(
        &self,
        attrib: &VertexAttrib,
        kind: ScalarKind,
        lo: u32,
        hi: u32,
        out: &mut [u8],
        row_size: usize,
        offset: usize,
        element_of: impl Fn(usize) -> u32,
    ) -> Result<(), ()> {
        let stride = attrib.effective_stride() as usize;
        let elem = attrib.element_size() as usize;
        let start = attrib.pointer + lo as usize * stride;
        let len = (hi - lo) as usize * stride + elem;
        let data: &[u8] = match attrib.buffer {
            Some(k) => {
                let b = &self.buffers.get(k).unwrap().data;
                b.get(start.min(b.len())..(start + len).min(b.len())).unwrap_or(&[])
            }
            None => self
                .client_memory
                .as_ref()
                .and_then(|m| m.read(start, len))
                .ok_or(())?,
        };
        for (row, dst) in out.chunks_exact_mut(row_size).enumerate() {
            let o = (element_of(row) - lo) as usize * stride;
            let (values, n) = read_element(attrib, data.get(o..o + elem));
            for (i, v) in values[..n].iter().enumerate() {
                dst[offset + i * 4..offset + i * 4 + 4].copy_from_slice(&converted_bytes(kind, *v));
            }
        }
        Ok(())
    }

    /// `glInsertEventMarkerEXT` (`GL_EXT_debug_marker`); markers are ignored.
    pub fn insert_event_marker_ext(&mut self, _marker: &str) {}

    pub fn push_group_marker_ext(&mut self, _marker: &str) {}

    pub fn pop_group_marker_ext(&mut self) {}

    fn draw_common(&mut self, mode: u32, source: Source, instances: u32) {
        let capturing = self.tf_active_unpaused()
            && self.current_executable().is_some_and(|e| e.gpu.tf_entry.is_some())
            && matches!(source, Source::Arrays { .. });
        let sprite_program = self.current_executable().is_some_and(|e| {
            e.linked.point.as_ref().is_some_and(|p| e.linked.writes_point_size || p.point_coord_location.is_some())
        });
        if capturing && mode == gl::POINTS && sprite_program && !self.state.rasterizer_discard {
            // Points with feedback: a capture-only draw, then the point quads.
            if let Source::Arrays { first, count } = source {
                self.draw_pass(mode, Source::Arrays { first, count }, instances, DrawPass::CaptureOnly);
                self.draw_pass(mode, Source::Arrays { first, count }, instances, DrawPass::NoCapture);
            }
            return;
        }
        self.draw_pass(mode, source, instances, DrawPass::Normal)
    }

    fn draw_pass(&mut self, mode: u32, source: Source, instances: u32, pass: DrawPass) {
        let capturing = pass != DrawPass::NoCapture
            && self.tf_active_unpaused()
            && self.current_executable().is_some_and(|e| e.gpu.tf_entry.is_some())
            && matches!(source, Source::Arrays { .. });
        let discard = self.state.rasterizer_discard || pass == DrawPass::CaptureOnly;
        if discard && !capturing {
            return;
        }
        self.gpu.submit_full_batch();
        let (target_w, target_h, attachment_ids, ds_format, has_color, target_samples, has_depth, has_stencil) = {
            let t = self.draw_target().unwrap();
            let ids: SmallVec<u64, 9> = t
                .colors
                .iter()
                .flatten()
                .chain(t.depth_stencil.iter())
                .map(|a| a.texture.id)
                .collect();
            (t.width, t.height, ids, t.depth_stencil_format(), t.colors.iter().any(|c| c.is_some()), t.samples, t.has_depth(), t.has_stencil())
        };
        if attachment_ids.is_empty() {
            return;
        }
        let s = &self.state;
        let mut v = s.viewport;
        let scissor = if discard {
            v.width = v.width.max(1);
            v.height = v.height.max(1);
            [0, 0, 1, 1]
        } else {
            if v.width == 0 || v.height == 0 {
                return;
            }
            let Some(scissor) = self.scissor_rect(target_w, target_h) else {
                return;
            };
            scissor
        };
        let mut topo = topology(mode);
        let cull = if s.cull_face { s.cull_mode } else { 0 };
        let polygons = matches!(mode, gl::TRIANGLES | gl::TRIANGLE_STRIP | gl::TRIANGLE_FAN);
        if cull == gl::FRONT_AND_BACK && polygons && !capturing {
            return;
        }

        let (arrays_first, arrays_count) = match source {
            Source::Arrays { first, count } => (first, count),
            _ => (0, 0),
        };
        let flat = self.current_executable().is_some_and(|e| e.linked.has_flat_varyings);
        let source = match source {
            Source::Arrays { first, count } if matches!(mode, gl::TRIANGLE_FAN | gl::LINE_LOOP) || (flat && topo != Topology::Points) => {
                match prepare_indices(mode, (first..first + count).collect(), None, false, flat) {
                    Some(p) => Source::Indices(p),
                    None => return,
                }
            }
            s => s,
        };
        let indices = match &source {
            Source::Arrays { .. } => None,
            Source::Indices(p) => Some(p.summary),
            Source::CachedIndices(k, i) => {
                match self.buffers.get(*k).and_then(|b| b.index_cache.get(*i)).map(|e| e.prepared.as_ref().map(|p| p.summary)) {
                    Some(Some(summary)) => Some(summary),
                    _ => return,
                }
            }
        };
        if let Some(i) = &indices {
            topo = i.topo;
        }

        let inputs = self.vertex_inputs();
        let per_vertex_convert =
            |i: &InputSlot| matches!(&i.input, Input::Convert { attrib } if attrib.divisor == 0);
        let needs_range = inputs.iter().any(per_vertex_convert);
        let (lo, hi) = if !needs_range {
            (0, 0)
        } else if let Some(i) = &indices {
            let Some(range) = i.range else {
                return;
            };
            range
        } else {
            (arrays_first, arrays_first + arrays_count - 1)
        };
        if needs_range && hi - lo > 1 << 24 {
            return;
        }
        let instanced_convert = inputs
            .iter()
            .any(|i| matches!(&i.input, Input::Convert { attrib } if attrib.divisor > 0));
        if instanced_convert && instances > 1 << 24 {
            return;
        }

        let mut layouts = std::mem::take(&mut self.draw_scratch.layouts);
        layouts.clear();
        let mut buffers: SmallVec<(Option<Key>, usize, Option<Transient>), 20> = SmallVec::new();
        let mut converted_attrs: SmallVec<VertexAttributeKey, 16> = SmallVec::new();
        let mut converted_stride = 0;
        let mut per_instance_attrs: SmallVec<VertexAttributeKey, 16> = SmallVec::new();
        let mut per_instance_stride = 0;
        let mut constants: SmallVec<u8, 256> = SmallVec::new();
        let mut constant_attrs: SmallVec<VertexAttributeKey, 16> = SmallVec::new();
        for slot in &inputs {
            let loc = slot.location;
            match &slot.input {
                Input::Direct { attrib, format } => {
                    let instance = attrib.divisor > 0;
                    let stride = attrib.effective_stride();
                    let attribute = VertexAttributeKey {
                        format: *format,
                        offset: 0,
                        location: loc,
                    };
                    layouts.push(stride, instance, &[attribute]);
                    let first = if instance { 0 } else { lo as usize };
                    buffers.push((attrib.buffer, attrib.pointer + first * stride as usize, None));
                }
                Input::Convert { attrib } => {
                    let n = converted_components(attrib);
                    let (attrs, stride) = if attrib.divisor > 0 {
                        (&mut per_instance_attrs, &mut per_instance_stride)
                    } else {
                        (&mut converted_attrs, &mut converted_stride)
                    };
                    attrs.push(VertexAttributeKey {
                        format: converted_format(slot.kind, n as u8),
                        offset: *stride,
                        location: loc,
                    });
                    *stride += n * 4;
                }
                Input::Constant(c) => {
                    constant_attrs.push(VertexAttributeKey {
                        format: converted_format(slot.kind, 4),
                        offset: constants.len() as u32,
                        location: loc,
                    });
                    match (slot.kind, *c) {
                        (ScalarKind::Int | ScalarKind::Uint, CurrentAttrib::Int(v)) => {
                            constants.extend(v.iter().flat_map(|x| x.to_ne_bytes()))
                        }
                        (ScalarKind::Int | ScalarKind::Uint, CurrentAttrib::Uint(v)) => {
                            constants.extend(v.iter().flat_map(|x| x.to_ne_bytes()))
                        }
                        (kind, c) => {
                            for v in c.as_f64() {
                                constants.extend(converted_bytes(kind, v));
                            }
                        }
                    }
                }
            }
        }
        let mut data = std::mem::take(&mut self.draw_scratch.converted);
        for (attrs, row_size, instance) in [(&converted_attrs, converted_stride, false), (&per_instance_attrs, per_instance_stride, true)] {
            if attrs.is_empty() {
                continue;
            }
            let rows = if instance { instances } else { hi - lo + 1 } as usize;
            data.clear();
            data.resize(rows * row_size as usize, 0);
            let mut offset = 0;
            for slot in &inputs {
                let Input::Convert { attrib } = &slot.input else { continue };
                if (attrib.divisor > 0) != instance {
                    continue;
                }
                let converted = if instance {
                    let d = attrib.divisor;
                    self.convert_attrib(attrib, slot.kind, 0, (instances - 1) / d, &mut data, row_size as usize, offset, |r| r as u32 / d)
                } else {
                    self.convert_attrib(attrib, slot.kind, lo, hi, &mut data, row_size as usize, offset, |r| lo + r as u32)
                };
                if converted.is_err() {
                    return self.record_error(GlError::InvalidOperation);
                }
                offset += converted_components(attrib) as usize * 4;
            }
            let t = self.gpu.transient(&data, 4);
            layouts.push(row_size, instance, attrs);
            buffers.push((None, 0, Some(t)));
        }
        self.draw_scratch.converted = data;
        if !constant_attrs.is_empty() {
            let t = self.gpu.transient(&constants, 4);
            layouts.push(0, false, &constant_attrs);
            buffers.push((None, 0, Some(t)));
        }

        let sprites = topo == Topology::Points
            && !capturing
            && instances == 1
            && indices.is_none()
            && !instanced_convert
            && !inputs.iter().any(|i| matches!(&i.input, Input::Direct { attrib, .. } if attrib.divisor > 0))
            && self.current_executable().is_some_and(|e| {
                e.linked.point.as_ref().is_some_and(|p| e.linked.writes_point_size || p.point_coord_location.is_some())
            });
        if sprites {
            layouts.set_all_instance();
        }
        let base_vertex = -(lo as i64);
        let (range, index) = match (indices, &source) {
            (Some(IndexSummary { direct: Some((offset, format)), count, .. }), Source::CachedIndices(k, _)) => {
                let isz = if format == IndexFormat::U16 { 2 } else { 4 };
                (
                    DrawRange::Indexed {
                        first: (offset / isz) as u32,
                        count,
                        base_vertex: base_vertex as i32,
                    },
                    Some((Some(*k), None, format)),
                )
            }
            (Some(IndexSummary { count, format, .. }), source) => {
                let t = match source {
                    Source::Indices(p) => self.gpu.transient(&p.bytes, 4),
                    Source::CachedIndices(k, i) => {
                        let e = &mut self.buffers.get_mut(*k).unwrap().index_cache[*i];
                        match e.upload {
                            Some(t) if self.gpu.transient_valid(&t) => t,
                            _ => {
                                let t = self.gpu.transient(&e.prepared.as_ref().unwrap().bytes, 4);
                                e.upload = Some(t);
                                t
                            }
                        }
                    }
                    Source::Arrays { .. } => unreachable!(),
                };
                (
                    DrawRange::Indexed {
                        first: 0,
                        count,
                        base_vertex: base_vertex as i32,
                    },
                    Some((None, Some(t), format)),
                )
            }
            (None, _) if sprites => (DrawRange::Vertices { first: 0, count: 4 }, None),
            (None, _) => (
                DrawRange::Vertices {
                    first: arrays_first - lo,
                    count: arrays_count,
                },
                None,
            ),
        };
        let (first_instance, instances) = if sprites { (arrays_first - lo, arrays_count) } else { (0, instances) };

        let mut used_buffers: SmallVec<Key, 20> = buffers.iter().filter_map(|b| b.0).collect();
        if let Some((Some(k), _, _)) = &index {
            used_buffers.push(*k);
        }
        let mut streams: SmallVec<(Key, Option<Transient>), 20> = SmallVec::new();
        for &k in &used_buffers {
            if streams.iter().any(|s| s.0 == k) {
                continue;
            }
            let Some(source) = self.buffers.get_mut(k).unwrap().prepare_draw(&mut self.gpu) else {
                return;
            };
            streams.push((k, source));
        }
        let stream_of = |k: Key| streams.iter().find(|s| s.0 == k).and_then(|s| s.1);

        let exec_id = self.bindings.executable.unwrap();
        let mut texture_units: SmallVec<_, 16> = SmallVec::new();
        {
            let exec = &self.executables[&exec_id];
            for (u, units) in exec.linked.uniforms.iter().zip(&exec.sampler_units) {
                let UniformStorage::Sampler { slots } = &u.storage else { continue };
                let Some(info) = u.ty.sampler_info() else { continue };
                let dim = match info.dim {
                    SamplerDim::Cube => TexDim::Cube,
                    SamplerDim::D3 => TexDim::D3,
                    SamplerDim::D2Array => TexDim::D2Array,
                    _ => TexDim::D2,
                };
                let kind = if info.shadow {
                    None
                } else {
                    Some(match info.kind {
                        ScalarKind::Int => SampleKind::Int,
                        ScalarKind::Uint => SampleKind::Uint,
                        _ => SampleKind::Float,
                    })
                };
                for (slot, unit) in slots.iter().zip(units) {
                    texture_units.push((*slot, *unit, dim, kind));
                }
            }
        }
        let mut texture_keys: SmallVec<_, 16> = SmallVec::new();
        for (slot, unit, dim, kind) in &texture_units {
            let prepared = self.prepare_texture_unit(*unit, *dim);
            let integer = matches!(kind, Some(SampleKind::Int | SampleKind::Uint));
            let view_dim = if integer && *dim == TexDim::Cube { TexDim::D2Array } else { *dim };
            texture_keys.push((*slot, *unit, prepared, view_dim, *kind));
        }
        let integer_params: Vec<(u32, [u32; 4])> = {
            let exec = &self.executables[&exec_id];
            exec.linked
                .internal
                .integer_samplers
                .iter()
                .map(|p| {
                    let words = texture_keys
                        .iter()
                        .find(|(slot, ..)| slot.texture == p.texture)
                        .and_then(|(_, unit, prepared, _, _)| {
                            let (k, _, levels) = (*prepared)?;
                            let sp = self.unit_sampler(*unit, self.textures.get(k)?);
                            let wrap = |w: u32| match w {
                                gl::REPEAT => 1,
                                gl::MIRRORED_REPEAT => 2,
                                _ => 0,
                            };
                            let mipmap = (sp.min_filter == gl::NEAREST_MIPMAP_NEAREST) as u32;
                            Some([
                                wrap(sp.wrap_s) | wrap(sp.wrap_t) << 4 | wrap(sp.wrap_r) << 8 | mipmap << 12,
                                levels.saturating_sub(1) << 16,
                                sp.min_lod.to_bits(),
                                sp.max_lod.to_bits(),
                            ])
                        })
                        .unwrap_or_default();
                    (p.offset, words)
                })
                .collect()
        };

        let uniforms = {
            let exec = &self.executables[&exec_id];
            let align = self.gpu.limits.min_uniform_buffer_offset_alignment as u64;
            let [near, far] = self.state.depth_range;
            exec.linked.default_block.is_some().then(|| {
                self.gpu.transient_with(exec.uniform_data.len(), align, |d| {
                    d.copy_from_slice(&exec.uniform_data);
                    for (off, words) in &integer_params {
                        if let Some(dst) = d.get_mut(*off as usize..*off as usize + 16) {
                            for (dst, w) in dst.chunks_exact_mut(4).zip(words) {
                                dst.copy_from_slice(&w.to_le_bytes());
                            }
                        }
                    }
                    if let Some(off) = exec.linked.internal.depth_range {
                        if let Some(dst) = d.get_mut(off as usize..off as usize + 12) {
                            for (dst, v) in dst.chunks_exact_mut(4).zip([near, far, far - near]) {
                                dst.copy_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                })
            })
        };
        let viewport = [v.x as f32, v.y as f32, v.width as f32, v.height as f32];
        let point_params = self.executables[&exec_id].linked.point.is_some().then(|| {
            let p = [1.0 / viewport[2].max(1.0), 1.0 / viewport[3].max(1.0), 1.0, MAX_POINT_SIZE, 1.0, 1.0, 0.0, 0.0f32];
            let align = self.gpu.limits.min_uniform_buffer_offset_alignment as u64;
            self.gpu.transient_with(32, align, |d| {
                for (dst, x) in d.chunks_exact_mut(4).zip(p) {
                    dst.copy_from_slice(&x.to_le_bytes());
                }
            })
        });
        let uniform_blocks: Vec<Transient> = {
            let exec = &self.executables[&exec_id];
            let align = self.gpu.limits.min_uniform_buffer_offset_alignment as u64;
            let mut out = Vec::new();
            for (block, &binding) in exec.linked.uniform_blocks.iter().zip(&exec.block_bindings) {
                let size = (block.data_size as usize).next_multiple_of(16).max(16);
                let bound = self.bindings.uniform_buffers.get(binding as usize).copied().unwrap_or_default();
                let buffers = &self.buffers;
                out.push(self.gpu.transient_with(size, align, |bytes| {
                    bytes.fill(0);
                    if let Some(b) = bound.buffer.and_then(|k| buffers.get(k)) {
                        let start = bound.offset.min(b.data.len());
                        let end = if bound.size == 0 { b.data.len() } else { (bound.offset + bound.size).min(b.data.len()) };
                        let n = end.saturating_sub(start).min(size);
                        bytes[..n].copy_from_slice(&b.data[start..start + n]);
                    }
                }));
            }
            out
        };

        let dual_output = self.executables[&exec_id].linked.fragment_outputs.iter().any(|o| o.index == 1);
        let factor = |f: u32| if !dual_output && crate::state::is_src1_factor(f) { gl::ZERO } else { f };
        let s = &self.state;
        let blend = (s.blend && has_color).then_some(BlendKey {
            eq_rgb: s.blend_eq_rgb,
            eq_alpha: s.blend_eq_alpha,
            src_rgb: factor(s.blend_src_rgb),
            dst_rgb: factor(s.blend_dst_rgb),
            src_alpha: factor(s.blend_src_alpha),
            dst_alpha: factor(s.blend_dst_alpha),
        });
        let blend_passes = blend_passes(blend, s.blend_color);
        let blend_constant = blend_passes[0].1;
        let color_write = s.color_mask;
        let face = |f: &crate::state::StencilFace| StencilFaceKey {
            func: f.func,
            fail: f.fail,
            zfail: f.zfail,
            zpass: f.zpass,
        };
        let offset = s.polygon_offset_fill && topo.is_triangles();
        let face_masks = |f: &crate::state::StencilFace| {
            (f.reference.clamp(0, 255) as u32, f.value_mask & 0xff, f.write_mask & 0xff)
        };
        let front_masks = face_masks(&s.stencil_front);
        let back_masks = face_masks(&s.stencil_back);
        let stencil_active = s.stencil_test && has_stencil;
        let raster_cull = if polygons { cull } else { 0 };
        // wgpu shares the reference and masks between faces: when they differ,
        // each face is drawn separately with the other face culled.
        let face_passes: SmallVec<(u32, (u32, u32, u32)), 2> = if !stencil_active || !polygons || front_masks == back_masks {
            [(raster_cull, front_masks)].into_iter().collect()
        } else {
            match raster_cull {
                gl::BACK => [(gl::BACK, front_masks)].into_iter().collect(),
                gl::FRONT => [(gl::FRONT, back_masks)].into_iter().collect(),
                _ => [(gl::BACK, front_masks), (gl::FRONT, back_masks)].into_iter().collect(),
            }
        };
        let mut raster = RasterState {
            topology: topo,
            strip_index_format: index.as_ref().map(|i| i.2).filter(|_| topo.is_strip()),
            cull: raster_cull,
            front_ccw: s.front_face == gl::CCW,
            blend,
            color_write,
            depth: (s.depth_test && has_depth).then_some((s.depth_func, s.depth_mask)),
            stencil: (s.stencil_test && has_stencil).then(|| StencilKey {
                front: face(&s.stencil_front),
                back: face(&s.stencil_back),
                read_mask: s.stencil_front.value_mask & 0xff,
                write_mask: s.stencil_front.write_mask & 0xff,
            }),
            // One hardware unit on 16-bit depth can vanish in rounding (RADV),
            // so a GL unit (r, implementation-defined) is two of them there.
            depth_bias: if offset {
                let r = if ds_format == Some(crate::format::StorageFormat::Depth16) { 2.0 } else { 1.0 };
                (s.polygon_offset[1] * r).round() as i32
            } else {
                0
            },
            depth_bias_slope_bits: if offset { s.polygon_offset[0].to_bits() } else { 0 },
            alpha_to_coverage: s.sample_alpha_to_coverage && target_samples > 1,
            sample_mask: if s.sample_coverage && target_samples > 1 {
                let all = (1u32 << target_samples) - 1;
                let n = (s.sample_coverage_value.clamp(0.0, 1.0) * target_samples as f32).round() as u32;
                let mask = (1u32 << n) - 1;
                if s.sample_coverage_invert { !mask & all } else { mask }
            } else {
                !0
            },
            depth_reversed: s.depth_range[0] > s.depth_range[1],
            point_sprites: sprites,
            tf_capture: false,
            discard: false,
        };
        let depth_range = s.depth_range;

        let capture = if capturing { self.tf_capture_plan(mode, arrays_first - lo, arrays_count, instances) } else { None };
        if discard && capture.is_none() {
            return;
        }
        let unit_samplers: SmallVec<Option<crate::sampler::SamplerParams>, 16> = texture_keys
            .iter()
            .map(|(_, unit, prepared, _, _)| {
                let (k, _, _) = (*prepared)?;
                Some(self.unit_sampler(*unit, self.textures.get(k)?))
            })
            .collect();
        let target = draw_target_of!(self).unwrap();
        let textures: SmallVec<TextureBinding, 16> = texture_keys
            .iter()
            .zip(&unit_samplers)
            .map(|((slot, _, prepared, dim, kind), params)| {
                let texture_slot = (slot.texture.group, slot.texture.binding);
                let sampler_slot = (slot.sampler.group, slot.sampler.binding);
                let incomplete_kind = match kind {
                    None => IncompleteKind::Depth,
                    Some(SampleKind::Int) => IncompleteKind::Sint,
                    Some(SampleKind::Uint) => IncompleteKind::Uint,
                    Some(SampleKind::Float) => IncompleteKind::Float,
                };
                let incomplete = |k: IncompleteKind| TextureBinding {
                    texture_slot,
                    sampler_slot,
                    source: TexSource::Incomplete(*dim, k),
                    sampler: SamplerKey {
                        compare: if k == IncompleteKind::Depth { gl::LEQUAL } else { 0 },
                        ..SamplerKey::nearest()
                    },
                    unfilterable: false,
                };
                let Some((key, base, levels)) = *prepared else {
                    return incomplete(incomplete_kind);
                };
                let t = self.textures.get(key).unwrap();
                let params = params.unwrap();
                let Some(storage) = t.storage.as_ref().filter(|s| !attachment_ids.contains(&s.id)) else {
                    return incomplete(incomplete_kind);
                };
                let format = t.image(0, base).unwrap().format;
                match crate::texture::sample_binding(*kind, &format, params.compare_mode) {
                    Ok(unfilterable) => TextureBinding {
                        texture_slot,
                        sampler_slot,
                        source: TexSource::Texture {
                            texture: storage,
                            dim: *dim,
                            base_level: base - t.storage_base,
                            mip_count: levels,
                            swizzle: crate::texture::view_swizzle(&format, t.params.swizzle),
                        },
                        sampler: crate::texture::sampler_key(&params, kind.is_none()),
                        unfilterable,
                    },
                    Err(k) => incomplete(k),
                }
            })
            .collect();
        let vertex_buffers: SmallVec<BufferRef, 20> = buffers
            .iter()
            .map(|(k, offset, t)| match (k, t) {
                (Some(k), _) => match stream_of(*k) {
                    Some(s) => BufferRef::Transient(s.at(*offset as u64)),
                    None => BufferRef::Gpu(self.buffers.get(*k).unwrap().gpu.as_ref().unwrap(), *offset as u64),
                },
                (None, Some(t)) => BufferRef::Transient(*t),
                _ => unreachable!(),
            })
            .collect();
        let index = index.map(|(k, t, format)| {
            let r = match (k, t) {
                (Some(k), _) => match stream_of(k) {
                    Some(s) => BufferRef::Transient(s),
                    None => BufferRef::Gpu(self.buffers.get(k).unwrap().gpu.as_ref().unwrap(), 0),
                },
                (None, Some(t)) => BufferRef::Transient(t),
                _ => unreachable!(),
            };
            (r, format)
        });
        let tf = capture.as_ref().map(|c| TfCapture {
            buffers: c.buffers.iter().map(|k| self.buffers.get(*k).unwrap().gpu.as_ref().unwrap()).collect(),
            params: c.params,
        });
        raster.tf_capture = tf.is_some();
        raster.discard = discard;
        if discard {
            raster.color_write = [false; 4];
            raster.blend = None;
            raster.depth = None;
            raster.stencil = None;
        }
        let exec = &self.executables[&exec_id];
        let (stencil_reference, read_mask, write_mask) = face_passes[0].1;
        if let Some(st) = &mut raster.stencil {
            st.read_mask = read_mask;
            st.write_mask = write_mask;
        }
        let mut call = DrawCall {
            target,
            program: &exec.gpu,
            raster,
            vertex_layouts: &layouts,
            vertex_buffers,
            index,
            range,
            uniforms,
            uniform_blocks,
            textures,
            viewport,
            depth_range,
            scissor,
            stencil_reference,
            blend_constant,
            instance_count: instances,
            first_instance,
            point_params,
            tf,
        };
        let mut base = call.raster;
        for &(cull, (reference, read_mask, write_mask)) in &face_passes {
            for &(blend, constant, pre_pass) in &blend_passes {
                call.raster = base;
                call.raster.cull = cull;
                call.raster.blend = blend;
                if let Some(st) = &mut call.raster.stencil {
                    st.read_mask = read_mask;
                    st.write_mask = if pre_pass { 0 } else { write_mask };
                }
                if pre_pass {
                    call.raster.depth = call.raster.depth.map(|(f, _)| (f, false));
                }
                call.stencil_reference = reference;
                call.blend_constant = constant;
                self.gpu.draw(&call);
                if call.tf.take().is_some() {
                    if discard {
                        break;
                    }
                }
                call.raster.tf_capture = false;
                base.tf_capture = false;
            }
            if discard {
                break;
            }
        }
        drop(call);
        self.draw_scratch.layouts = layouts;
        if let Some(c) = capture {
            self.finish_capture(&c);
        }
    }
}

/// Blend states and constants to draw with. wgpu has one blend constant, so
/// an RGB source factor using the constant colour and an RGB destination
/// factor using the constant alpha (or the reverse) are drawn in two passes:
/// the first scales the destination colour (no depth or stencil writes, the
/// `bool`), the second applies the source factor with an RGB destination
/// factor of one and the original alpha blend. In the alpha slot both
/// constant factors give the constant alpha, and the source RGB factor is a
/// constant, so neither pass reads a destination value the other changed.
fn blend_passes(blend: Option<BlendKey>, color: [f32; 4]) -> SmallVec<(Option<BlendKey>, [f32; 4], bool), 2> {
    let class = |f: u32| match f {
        gl::CONSTANT_COLOR | gl::ONE_MINUS_CONSTANT_COLOR => 1,
        gl::CONSTANT_ALPHA | gl::ONE_MINUS_CONSTANT_ALPHA => 2,
        _ => 0,
    };
    let constant_for = |c: u32| if c == 2 { [color[3]; 4] } else { color };
    let Some(b) = blend else {
        return [(None, color, false)].into_iter().collect();
    };
    let (src, dst) = (class(b.src_rgb), class(b.dst_rgb));
    if src == 0 || dst == 0 || src == dst || !matches!(b.eq_rgb, gl::FUNC_ADD | gl::FUNC_SUBTRACT | gl::FUNC_REVERSE_SUBTRACT) {
        return [(blend, constant_for(src.max(dst)), false)].into_iter().collect();
    }
    let scale_dst = BlendKey {
        eq_rgb: gl::FUNC_ADD,
        eq_alpha: gl::FUNC_ADD,
        src_rgb: gl::ZERO,
        src_alpha: gl::ZERO,
        dst_alpha: gl::ONE,
        ..b
    };
    let add_src = BlendKey { dst_rgb: gl::ONE, ..b };
    [(Some(scale_dst), constant_for(dst), true), (Some(add_src), constant_for(src), false)].into_iter().collect()
}
