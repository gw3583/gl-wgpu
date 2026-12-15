use std::ops::Range;

use crate::backend::{Gpu, GpuBuffer, Transient};
use crate::gl;
use crate::store::Key;
use crate::{Context, GlError};

/// Largest buffer a draw may read from a copy in the transient arena.
const STREAM_MAX: usize = 1 << 20;

/// Above this size a small update to an idle GPU copy is written in place
/// rather than copying the whole buffer to the arena.
const PATCH_MIN: usize = 1 << 16;

/// A `glMapBufferRange` mapping.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mapping {
    pub offset: usize,
    pub length: usize,
    pub access: u32,
}

/// A GL buffer object. The data is kept on the CPU (index scans, vertex
/// format conversion, client reads and mapping need it). Draws read it from
/// one of two GPU copies, made lazily: a wgpu buffer of its own (`gpu`), or
/// a copy in the transient arena (`stream`) for data that changes between
/// draws, which costs no wgpu buffer and no staging write per draw.
#[derive(Default)]
pub(crate) struct Buffer {
    pub data: Vec<u8>,
    pub usage: u32,
    pub gpu: Option<GpuBuffer>,
    /// Bytes of `data` that `gpu` does not have yet.
    dirty: Option<Range<usize>>,
    /// A copy of the current `data` in the transient arena. Kept after the
    /// arena recycles it, as a sign that the data stopped changing.
    stream: Option<Transient>,
    /// Draws since one last found the data unchanged.
    uploads: u8,
    /// Index lists prepared from the data for draws; cleared when the data
    /// changes.
    pub index_cache: Vec<crate::draw::IndexCacheEntry>,
    pub mapping: Option<Mapping>,
    /// The GPU copy was written by transform feedback after `data` was last
    /// synced.
    pub gpu_written: bool,
}

/// An indexed binding (`glBindBufferRange`); `size` 0 means the whole buffer
/// (`glBindBufferBase`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct IndexedBuffer {
    pub buffer: Option<Key>,
    pub offset: usize,
    pub size: usize,
}

impl Buffer {
    fn new() -> Self {
        Buffer {
            usage: gl::STATIC_DRAW,
            ..Default::default()
        }
    }

    pub fn mark_dirty(&mut self, range: Range<usize>) {
        self.index_cache.clear();
        self.stream = None;
        self.dirty = Some(match self.dirty.take() {
            Some(d) => d.start.min(range.start)..d.end.max(range.end),
            None => range,
        });
    }

    /// `data` was replaced from the GPU copy, or the GPU copy was written.
    pub fn forget_stream(&mut self) {
        self.stream = None;
    }

    /// Makes a GPU copy of the data available to a draw recorded next: the
    /// arena copy when it returns `Some(Some(_))`, `gpu` when
    /// `Some(None)`. `None` if the buffer cannot be created.
    pub fn prepare_draw(&mut self, gpu: &mut Gpu) -> Option<Option<Transient>> {
        if let Some(t) = self.stream {
            if gpu.transient_valid(&t) {
                gpu.stats.streamed_draws += 1;
                return Some(Some(t));
            }
            // Unchanged for as long as the arena kept the copy.
            self.stream = None;
            self.uploads = 0;
            self.sync(gpu)?;
            return Some(None);
        }
        let size = (self.data.len() as u64).max(4).next_multiple_of(4);
        let resident = self.gpu.as_ref().filter(|g| g.size == size);
        if resident.is_some() && self.dirty.is_none() {
            self.uploads = 0;
            return Some(None);
        }
        self.uploads = self.uploads.saturating_add(1);
        let busy = resident.is_some_and(|g| gpu.buffer_busy(g));
        let patch = resident.is_some()
            && !busy
            && self.data.len() > PATCH_MIN
            && self.dirty.as_ref().is_some_and(|d| d.len() < self.data.len() / 4);
        let streamed_usage = !matches!(self.usage, gl::STATIC_DRAW | gl::STATIC_READ | gl::STATIC_COPY);
        let stream = self.data.len() <= STREAM_MAX && !patch && (streamed_usage || busy || self.uploads > 1);
        if stream && !streaming_disabled() {
            let t = gpu.transient(&self.data, 4);
            gpu.stats.streamed_draws += 1;
            gpu.stats.stream_copies += 1;
            gpu.stats.stream_bytes += self.data.len() as u64;
            self.stream = Some(t);
            return Some(Some(t));
        }
        self.sync(gpu)?;
        Some(None)
    }

    /// Makes the wgpu buffer match the CPU data.
    pub fn sync(&mut self, gpu: &mut Gpu) -> Option<&GpuBuffer> {
        let needed = (self.data.len() as u64).max(4).next_multiple_of(4);
        if self.gpu.as_ref().is_none_or(|g| g.size != needed) {
            self.gpu = Some(gpu.create_buffer(needed));
            self.dirty = Some(0..self.data.len());
        }
        if let Some(d) = self.dirty.take() {
            let start = d.start / 4 * 4;
            let end = d.end.next_multiple_of(4);
            let mut chunk = self.data[start..d.end.min(self.data.len())].to_vec();
            chunk.resize(end - start, 0);
            gpu.write_buffer(self.gpu.as_ref().unwrap(), start as u64, &chunk);
        }
        self.gpu.as_ref()
    }
}

/// `GL_WGPU_NO_STREAM` set: draws always read buffers from their own wgpu
/// buffer, for comparisons.
fn streaming_disabled() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| std::env::var_os("GL_WGPU_NO_STREAM").is_some())
}

fn is_usage(usage: u32, es3: bool) -> bool {
    match usage {
        gl::STREAM_DRAW | gl::STATIC_DRAW | gl::DYNAMIC_DRAW => true,
        gl::STREAM_READ | gl::STREAM_COPY | gl::STATIC_READ | gl::STATIC_COPY | gl::DYNAMIC_READ
        | gl::DYNAMIC_COPY => es3,
        _ => false,
    }
}

impl Context {
    /// Brings a buffer's CPU data up to date with transform feedback writes.
    pub(crate) fn pull_buffer(&mut self, key: Option<Key>) {
        let Some(b) = key.and_then(|k| self.buffers.get_mut(k)) else { return };
        if !b.gpu_written {
            return;
        }
        b.gpu_written = false;
        let Some(g) = b.sync(&mut self.gpu).cloned() else { return };
        let bytes = self.gpu.read_buffer(&g, 0, g.size);
        let b = self.buffers.get_mut(key.unwrap()).unwrap();
        let n = b.data.len().min(bytes.len());
        b.data[..n].copy_from_slice(&bytes[..n]);
        b.index_cache.clear();
        b.forget_stream();
    }

    /// Pulls the buffers a draw reads on the CPU or binds.
    pub(crate) fn pull_draw_buffers(&mut self) {
        for i in 0..self.vao.attribs.len() {
            let a = self.vao.attribs[i];
            if a.enabled {
                self.pull_buffer(a.buffer);
            }
        }
        self.pull_buffer(self.vao.element_buffer);
        for i in 0..self.bindings.uniform_buffers.len() {
            self.pull_buffer(self.bindings.uniform_buffers[i].buffer);
        }
    }

    pub(crate) fn buffer_target(&mut self, target: u32) -> Option<&mut Option<Key>> {
        let es3_target = matches!(
            target,
            gl::COPY_READ_BUFFER
                | gl::COPY_WRITE_BUFFER
                | gl::PIXEL_PACK_BUFFER
                | gl::PIXEL_UNPACK_BUFFER
                | gl::UNIFORM_BUFFER
                | gl::TRANSFORM_FEEDBACK_BUFFER
        );
        if !(matches!(target, gl::ARRAY_BUFFER | gl::ELEMENT_ARRAY_BUFFER) || (es3_target && self.es3)) {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        let b = &mut self.bindings;
        Some(match target {
            gl::ARRAY_BUFFER => &mut b.array_buffer,
            gl::ELEMENT_ARRAY_BUFFER => &mut self.vao.element_buffer,
            gl::COPY_READ_BUFFER => &mut b.copy_read_buffer,
            gl::COPY_WRITE_BUFFER => &mut b.copy_write_buffer,
            gl::PIXEL_PACK_BUFFER => &mut b.pixel_pack_buffer,
            gl::PIXEL_UNPACK_BUFFER => &mut b.pixel_unpack_buffer,
            gl::UNIFORM_BUFFER => &mut b.uniform_buffer,
            _ => &mut b.transform_feedback_buffer,
        })
    }

    pub(crate) fn bound_buffer(&mut self, target: u32) -> Option<Key> {
        let binding = *self.buffer_target(target)?;
        if binding.is_none() {
            self.record_error(GlError::InvalidOperation);
        }
        binding
    }

    pub(crate) fn is_mapped(&self, key: Option<Key>) -> bool {
        key.and_then(|k| self.buffers.get(k)).is_some_and(|b| b.mapping.is_some())
    }

    pub fn gen_buffers(&mut self, n: i32, buffers: &mut [u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        for b in buffers.iter_mut().take(n as usize) {
            *b = self.buffers.gen_name();
        }
    }

    pub fn delete_buffers(&mut self, n: i32, buffers: &[u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        for &name in buffers.iter().take(n as usize) {
            if name == 0 {
                continue;
            }
            let Some(key) = self.buffers.key(name) else {
                self.buffers.delete_name(name);
                continue;
            };
            let b = &mut self.bindings;
            for slot in [
                &mut b.array_buffer,
                &mut b.copy_read_buffer,
                &mut b.copy_write_buffer,
                &mut b.pixel_pack_buffer,
                &mut b.pixel_unpack_buffer,
                &mut b.uniform_buffer,
                &mut b.transform_feedback_buffer,
            ] {
                if *slot == Some(key) {
                    *slot = None;
                }
            }
            for i in b.uniform_buffers.iter_mut() {
                if i.buffer == Some(key) {
                    *i = IndexedBuffer::default();
                }
            }
            for i in b.transform_feedback_buffers.iter_mut() {
                if i.buffer == Some(key) {
                    *i = IndexedBuffer::default();
                    self.buffers.release(key);
                }
            }
            if self.vao.element_buffer == Some(key) {
                self.vao.element_buffer = None;
                self.buffers.release(key);
            }
            for i in 0..self.vao.attribs.len() {
                if self.vao.attribs[i].buffer == Some(key) {
                    self.vao.attribs[i].buffer = None;
                    self.buffers.release(key);
                }
            }
            if let Some(b) = self.buffers.get_mut(key) {
                b.mapping = None;
            }
            self.buffers.delete_name(name);
        }
    }

    pub fn bind_buffer(&mut self, target: u32, buffer: u32) {
        if self.buffer_target(target).is_none() {
            return;
        }
        let key = (buffer != 0).then(|| self.buffers.get_or_create(buffer, Buffer::new));
        if target == gl::ELEMENT_ARRAY_BUFFER {
            if let Some(k) = key {
                self.buffers.add_ref(k);
            }
            if let Some(old) = self.vao.element_buffer {
                self.buffers.release(old);
            }
        }
        *self.buffer_target(target).unwrap() = key;
    }

    pub fn is_buffer(&mut self, buffer: u32) -> bool {
        self.buffers.is_object(buffer)
    }

    pub fn buffer_data(&mut self, target: u32, size: isize, data: Option<&[u8]>, usage: u32) {
        if self.buffer_target(target).is_none() {
            return;
        }
        if !is_usage(usage, self.es3) {
            return self.record_error(GlError::InvalidEnum);
        }
        if size < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        let size = size as usize;
        if data.is_some_and(|d| d.len() < size) {
            return self.record_error(GlError::InvalidValue);
        }
        let Some(key) = self.bound_buffer(target) else {
            return;
        };
        if size as u64 > self.gpu.limits.max_buffer_size {
            return self.record_error(GlError::OutOfMemory);
        }
        let mut new = Vec::new();
        if new.try_reserve_exact(size).is_err() {
            return self.record_error(GlError::OutOfMemory);
        }
        match data {
            Some(d) => new.extend_from_slice(&d[..size]),
            None => new.resize(size, 0),
        }
        let b = self.buffers.get_mut(key).unwrap();
        b.data = new;
        b.usage = usage;
        b.gpu = None;
        b.mapping = None;
        b.gpu_written = false;
        b.mark_dirty(0..size);
    }

    pub fn buffer_sub_data(&mut self, target: u32, offset: isize, size: isize, data: &[u8]) {
        if self.buffer_target(target).is_none() {
            return;
        }
        let Some(key) = self.bound_buffer(target) else {
            return;
        };
        if offset < 0 || size < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        let (offset, size) = (offset as usize, size as usize);
        let b = self.buffers.get_mut(key).unwrap();
        let Some(end) = offset.checked_add(size).filter(|e| *e <= b.data.len()) else {
            return self.record_error(GlError::InvalidValue);
        };
        if b.mapping.is_some() {
            return self.record_error(GlError::InvalidOperation);
        }
        if data.len() < size {
            return self.record_error(GlError::InvalidValue);
        }
        b.data[offset..end].copy_from_slice(&data[..size]);
        if size > 0 {
            b.mark_dirty(offset..end);
        }
    }

    fn buffer_param(&mut self, target: u32, pname: u32) -> Option<i64> {
        if self.buffer_target(target).is_none() {
            return None;
        }
        let es3 = self.es3;
        let known = match pname {
            gl::BUFFER_SIZE | gl::BUFFER_USAGE => true,
            gl::BUFFER_ACCESS_FLAGS | gl::BUFFER_MAPPED | gl::BUFFER_MAP_LENGTH | gl::BUFFER_MAP_OFFSET => es3,
            _ => false,
        };
        if !known {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        let key = self.bound_buffer(target)?;
        let b = self.buffers.get(key)?;
        let m = b.mapping;
        Some(match pname {
            gl::BUFFER_SIZE => b.data.len() as i64,
            gl::BUFFER_USAGE => b.usage as i64,
            gl::BUFFER_ACCESS_FLAGS => m.map_or(0, |m| m.access as i64),
            gl::BUFFER_MAPPED => m.is_some() as i64,
            gl::BUFFER_MAP_LENGTH => m.map_or(0, |m| m.length as i64),
            _ => m.map_or(0, |m| m.offset as i64),
        })
    }

    pub fn get_buffer_parameteriv(&mut self, target: u32, pname: u32) -> Option<i32> {
        self.buffer_param(target, pname).map(|v| v.min(i32::MAX as i64) as i32)
    }

    pub(crate) fn get_buffer_parameteri64v_impl(&mut self, target: u32, pname: u32) -> Option<i64> {
        self.buffer_param(target, pname)
    }

    pub(crate) fn map_buffer_range_impl(&mut self, target: u32, offset: isize, length: isize, access: u32) -> *mut u8 {
        let null = std::ptr::null_mut();
        if self.buffer_target(target).is_none() {
            return null;
        }
        let all = gl::MAP_READ_BIT
            | gl::MAP_WRITE_BIT
            | gl::MAP_INVALIDATE_RANGE_BIT
            | gl::MAP_INVALIDATE_BUFFER_BIT
            | gl::MAP_FLUSH_EXPLICIT_BIT
            | gl::MAP_UNSYNCHRONIZED_BIT;
        if offset < 0 || length < 0 || access & !all != 0 {
            self.record_error(GlError::InvalidValue);
            return null;
        }
        let Some(key) = self.bound_buffer(target) else {
            return null;
        };
        self.pull_buffer(Some(key));
        let (offset, length) = (offset as usize, length as usize);
        let b = self.buffers.get_mut(key).unwrap();
        if offset.checked_add(length).is_none_or(|e| e > b.data.len()) {
            self.record_error(GlError::InvalidValue);
            return null;
        }
        let read = access & gl::MAP_READ_BIT != 0;
        let write = access & gl::MAP_WRITE_BIT != 0;
        let read_forbidden =
            gl::MAP_INVALIDATE_RANGE_BIT | gl::MAP_INVALIDATE_BUFFER_BIT | gl::MAP_UNSYNCHRONIZED_BIT;
        if length == 0
            || b.mapping.is_some()
            || (!read && !write)
            || (read && access & read_forbidden != 0)
            || (!write && access & gl::MAP_FLUSH_EXPLICIT_BIT != 0)
        {
            self.record_error(GlError::InvalidOperation);
            return null;
        }
        b.mapping = Some(Mapping { offset, length, access });
        b.data[offset..].as_mut_ptr()
    }

    fn mapped_buffer(&mut self, target: u32) -> Option<(Key, Mapping)> {
        let key = self.bound_buffer(target)?;
        match self.buffers.get(key).and_then(|b| b.mapping) {
            Some(m) => Some((key, m)),
            None => {
                self.record_error(GlError::InvalidOperation);
                None
            }
        }
    }

    pub(crate) fn flush_mapped_buffer_range_impl(&mut self, target: u32, offset: isize, length: isize) {
        if self.buffer_target(target).is_none() {
            return;
        }
        if offset < 0 || length < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        let Some((key, m)) = self.mapped_buffer(target) else { return };
        if m.access & gl::MAP_FLUSH_EXPLICIT_BIT == 0 {
            return self.record_error(GlError::InvalidOperation);
        }
        let (offset, length) = (offset as usize, length as usize);
        if offset + length > m.length {
            return self.record_error(GlError::InvalidValue);
        }
        if length > 0 {
            let start = m.offset + offset;
            self.buffers.get_mut(key).unwrap().mark_dirty(start..start + length);
        }
    }

    pub(crate) fn unmap_buffer_impl(&mut self, target: u32) -> bool {
        if self.buffer_target(target).is_none() {
            return false;
        }
        let Some((key, m)) = self.mapped_buffer(target) else { return false };
        let b = self.buffers.get_mut(key).unwrap();
        b.mapping = None;
        if m.access & gl::MAP_WRITE_BIT != 0 && m.access & gl::MAP_FLUSH_EXPLICIT_BIT == 0 {
            b.mark_dirty(m.offset..m.offset + m.length);
        }
        true
    }

    pub(crate) fn get_buffer_pointerv_impl(&mut self, target: u32, pname: u32) -> *mut u8 {
        if self.buffer_target(target).is_none() {
            return std::ptr::null_mut();
        }
        if pname != gl::BUFFER_MAP_POINTER {
            self.record_error(GlError::InvalidEnum);
            return std::ptr::null_mut();
        }
        let Some(key) = self.bound_buffer(target) else {
            return std::ptr::null_mut();
        };
        let b = self.buffers.get_mut(key).unwrap();
        match b.mapping {
            Some(m) => b.data[m.offset..].as_mut_ptr(),
            None => std::ptr::null_mut(),
        }
    }

    pub(crate) fn copy_buffer_sub_data_impl(
        &mut self,
        read_target: u32,
        write_target: u32,
        read_offset: isize,
        write_offset: isize,
        size: isize,
    ) {
        if self.buffer_target(read_target).is_none() || self.buffer_target(write_target).is_none() {
            return;
        }
        let Some(src) = self.bound_buffer(read_target) else { return };
        let Some(dst) = self.bound_buffer(write_target) else { return };
        self.pull_buffer(Some(src));
        self.pull_buffer(Some(dst));
        if read_offset < 0 || write_offset < 0 || size < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        if self.is_mapped(Some(src)) || self.is_mapped(Some(dst)) {
            return self.record_error(GlError::InvalidOperation);
        }
        let (ro, wo, n) = (read_offset as usize, write_offset as usize, size as usize);
        let src_len = self.buffers.get(src).unwrap().data.len();
        let dst_len = self.buffers.get(dst).unwrap().data.len();
        if ro + n > src_len || wo + n > dst_len || (src == dst && ro < wo + n && wo < ro + n) {
            return self.record_error(GlError::InvalidValue);
        }
        if n == 0 {
            return;
        }
        let bytes = self.buffers.get(src).unwrap().data[ro..ro + n].to_vec();
        let b = self.buffers.get_mut(dst).unwrap();
        b.data[wo..wo + n].copy_from_slice(&bytes);
        b.mark_dirty(wo..wo + n);
    }

    fn indexed_bindings(&mut self, target: u32) -> Option<&mut Vec<IndexedBuffer>> {
        match target {
            gl::UNIFORM_BUFFER => Some(&mut self.bindings.uniform_buffers),
            gl::TRANSFORM_FEEDBACK_BUFFER => Some(&mut self.bindings.transform_feedback_buffers),
            _ => {
                self.record_error(GlError::InvalidEnum);
                None
            }
        }
    }

    /// `glBindBufferRange`, or `glBindBufferBase` when `range` is `None`.
    pub(crate) fn bind_buffer_range_impl(&mut self, target: u32, index: u32, buffer: u32, range: Option<(isize, isize)>) {
        let len = match self.indexed_bindings(target) {
            Some(v) => v.len(),
            None => return,
        };
        if index as usize >= len {
            return self.record_error(GlError::InvalidValue);
        }
        if target == gl::TRANSFORM_FEEDBACK_BUFFER && self.tf.active {
            return self.record_error(GlError::InvalidOperation);
        }
        let (offset, size) = range.unwrap_or((0, 0));
        if buffer != 0 && range.is_some() {
            if size <= 0 || offset < 0 {
                return self.record_error(GlError::InvalidValue);
            }
            let align = if target == gl::UNIFORM_BUFFER {
                self.caps.uniform_buffer_offset_alignment as isize
            } else {
                4
            };
            if offset % align != 0 || (target == gl::TRANSFORM_FEEDBACK_BUFFER && size % 4 != 0) {
                return self.record_error(GlError::InvalidValue);
            }
        }
        let key = (buffer != 0).then(|| self.buffers.get_or_create(buffer, Buffer::new));
        *self.buffer_target(target).unwrap() = key;
        let old = std::mem::replace(
            &mut self.indexed_bindings(target).unwrap()[index as usize],
            IndexedBuffer {
                buffer: key,
                offset: offset.max(0) as usize,
                size: size.max(0) as usize,
            },
        );
        if target == gl::TRANSFORM_FEEDBACK_BUFFER {
            if let Some(k) = key {
                self.buffers.add_ref(k);
            }
            if let Some(k) = old.buffer {
                self.buffers.release(k);
            }
        }
    }

    /// `glGetIntegeri_v` / `glGetInteger64i_v`.
    pub(crate) fn indexed_buffer_param(&mut self, target: u32, index: u32) -> Option<i64> {
        let (list, what) = match target {
            gl::UNIFORM_BUFFER_BINDING => (gl::UNIFORM_BUFFER, 0),
            gl::UNIFORM_BUFFER_START => (gl::UNIFORM_BUFFER, 1),
            gl::UNIFORM_BUFFER_SIZE => (gl::UNIFORM_BUFFER, 2),
            gl::TRANSFORM_FEEDBACK_BUFFER_BINDING => (gl::TRANSFORM_FEEDBACK_BUFFER, 0),
            gl::TRANSFORM_FEEDBACK_BUFFER_START => (gl::TRANSFORM_FEEDBACK_BUFFER, 1),
            gl::TRANSFORM_FEEDBACK_BUFFER_SIZE => (gl::TRANSFORM_FEEDBACK_BUFFER, 2),
            _ => {
                self.record_error(GlError::InvalidEnum);
                return None;
            }
        };
        let Some(b) = self.indexed_bindings(list).unwrap().get(index as usize).copied() else {
            self.record_error(GlError::InvalidValue);
            return None;
        };
        Some(match what {
            0 => b.buffer.map_or(0, |k| self.buffers.name_of(k)) as i64,
            1 => b.offset as i64,
            _ => b.size as i64,
        })
    }
}
