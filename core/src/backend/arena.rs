//! The transient arena: per-draw data (converted attributes, uniforms,
//! streamed GL buffers) sub-allocated from large wgpu buffers.
//!
//! Each chunk keeps a CPU copy that is appended to while commands are
//! recorded; at submission only the bytes added since the previous
//! submission are uploaded, with one `Queue::write_buffer` per chunk. Data
//! uploaded earlier stays valid until its chunk is recycled, so a
//! `Transient` can be bound again in later submissions while
//! `transient_valid` says so. A chunk is recycled only when nothing in the
//! open batch or the GL draw being recorded reads it; the queue orders the next upload after the earlier
//! submissions that read it, so recycling never waits for the GPU.

use super::{Chunk, Gpu, Transient};

pub(super) const CHUNK_SIZE: usize = 1 << 22;

/// Arena bytes a batch may add before the next draw submits it.
const BATCH_BUDGET: usize = 1 << 25;

/// Submissions after which an unused chunk at the end of the ring is freed.
const IDLE_SUBMITS: u64 = 120;

/// Chunks kept however long they are idle.
const KEEP_CHUNKS: usize = 2;

/// Counters for measuring uploads.
#[derive(Clone, Copy, Debug, Default)]
pub struct UploadStats {
    /// wgpu buffers created for GL buffer objects.
    pub buffers_created: u64,
    /// `Queue::write_buffer` calls (each allocates a staging buffer).
    pub queue_writes: u64,
    pub queue_write_bytes: u64,
    /// Arena chunks created.
    pub chunks_created: u64,
    /// Bytes of arena chunks alive now, and the most there have been.
    pub arena_bytes: u64,
    pub arena_peak: u64,
    /// GL buffers drawn from an arena copy, and those copies.
    pub streamed_draws: u64,
    pub stream_copies: u64,
    pub stream_bytes: u64,
    pub submits: u64,
}

impl Transient {
    /// The same bytes from `offset` on.
    pub fn at(&self, offset: u64) -> Transient {
        Transient {
            offset: self.offset + offset,
            size: self.size.saturating_sub(offset),
            ..*self
        }
    }
}

impl Gpu {
    /// Copies `data` into the arena. The result is valid for commands
    /// recorded before the next submission, and after that while
    /// `transient_valid` holds.
    pub fn transient(&mut self, data: &[u8], align: u64) -> Transient {
        self.transient_with(data.len(), align, |d| d.copy_from_slice(data))
    }

    /// As `transient` for `len` bytes that `fill` writes.
    pub fn transient_with(&mut self, len: usize, align: u64, fill: impl FnOnce(&mut [u8])) -> Transient {
        let align = align.max(4) as usize;
        let size = len.next_multiple_of(4).max(4);
        let fits = |c: &Chunk| c.used.next_multiple_of(align) + size <= c.data.len();
        let batch = self.batch;
        let draw = self.arena_draw;
        if !self.chunks.get(self.current_chunk).is_some_and(fits) {
            // The lowest free chunk, so that the ring stays as small as the
            // batches need and idle chunks at its end can be freed. Oversized
            // chunks are only reused for oversized data, so that they idle.
            let current = self.current_chunk;
            let free = (0..self.chunks.len()).find(|&i| {
                let c = &self.chunks[i];
                let len = c.data.len();
                i != current && c.batch != batch && c.draw != draw && len >= size && (len == CHUNK_SIZE || size > CHUNK_SIZE)
            });
            self.current_chunk = match free {
                Some(i) => {
                    self.generation += 1;
                    let c = &mut self.chunks[i];
                    c.used = 0;
                    c.flushed = 0;
                    c.generation = self.generation;
                    i
                }
                None => self.new_chunk(size.max(CHUNK_SIZE)),
            };
        }
        let chunk = &mut self.chunks[self.current_chunk];
        let offset = chunk.used.next_multiple_of(align);
        fill(&mut chunk.data[offset..offset + len]);
        chunk.used = offset + size;
        chunk.batch = batch;
        chunk.draw = draw;
        self.batch_bytes += size;
        Transient {
            chunk: self.current_chunk,
            offset: offset as u64,
            size: size as u64,
            generation: chunk.generation,
        }
    }

    fn new_chunk(&mut self, cap: usize) -> usize {
        let buffer = self.dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gl-wgpu transient"),
            size: cap as u64,
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::INDEX
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let id = self.alloc_id();
        self.generation += 1;
        let chunk = Chunk {
            id,
            buffer,
            data: vec![0; cap],
            used: 0,
            flushed: 0,
            generation: self.generation,
            batch: self.batch,
            draw: self.arena_draw,
        };
        self.stats.chunks_created += 1;
        self.stats.arena_bytes += cap as u64;
        self.stats.arena_peak = self.stats.arena_peak.max(self.stats.arena_bytes);
        match self.chunks.iter().position(|c| c.data.is_empty()) {
            Some(i) => {
                self.chunks[i] = chunk;
                i
            }
            None => {
                self.chunks.push(chunk);
                self.chunks.len() - 1
            }
        }
    }

    /// Whether `t` still holds what was copied into it. If so, its chunk
    /// is kept for the open batch, so `t` may be bound by the next draw.
    pub fn transient_valid(&mut self, t: &Transient) -> bool {
        let (batch, draw) = (self.batch, self.arena_draw);
        match self.chunks.get_mut(t.chunk) {
            Some(c) if c.generation == t.generation => {
                c.batch = batch;
                c.draw = draw;
                true
            }
            _ => false,
        }
    }

    /// Whether the open batch has added enough to the arena that it should
    /// be submitted before the next draw.
    pub(super) fn arena_over_budget(&self) -> bool {
        self.batch_bytes >= BATCH_BUDGET
    }

    /// Uploads what the open batch added to the arena, and frees chunks at
    /// the end of the ring that have been idle for a while. Called just
    /// before a submission.
    pub(super) fn flush_arena(&mut self) {
        for chunk in &mut self.chunks {
            if chunk.used > chunk.flushed {
                self.dev
                    .queue
                    .write_buffer(&chunk.buffer, chunk.flushed as u64, &chunk.data[chunk.flushed..chunk.used]);
                self.stats.queue_writes += 1;
                self.stats.queue_write_bytes += (chunk.used - chunk.flushed) as u64;
                chunk.flushed = chunk.used;
            }
        }
        for i in 0..self.chunks.len() {
            let c = &mut self.chunks[i];
            let idle = self.batch.saturating_sub(c.batch) >= IDLE_SUBMITS;
            if i == self.current_chunk || c.data.is_empty() || !idle || (i < KEEP_CHUNKS && c.data.len() <= CHUNK_SIZE) {
                continue;
            }
            self.stats.arena_bytes -= c.data.len() as u64;
            c.data = Vec::new();
            c.used = 0;
            c.flushed = 0;
            c.buffer.destroy();
            self.generation += 1;
            c.generation = self.generation;
            self.bind_groups.graveyard.bury(c.id);
        }
        while self.chunks.len() > self.current_chunk + 1 && self.chunks.last().is_some_and(|c| c.data.is_empty()) {
            self.chunks.pop();
        }
        self.batch += 1;
        // Allocations continue in the current chunk, and a draw being
        // recorded across this submission may still bind what it has.
        let batch = self.batch;
        if let Some(c) = self.chunks.get_mut(self.current_chunk) {
            c.batch = batch;
        }
        // Go on in the first chunks, without recycling them, so that the
        // later ones can idle and be freed.
        if self.current_chunk >= KEEP_CHUNKS {
            let low = (0..KEEP_CHUNKS).find(|&i| self.chunks.get(i).is_some_and(|c| c.data.len() == CHUNK_SIZE));
            if let Some(i) = low {
                self.current_chunk = i;
            }
        }
        self.batch_bytes = 0;
        self.stats.submits += 1;
    }
}
