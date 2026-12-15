//! Timestamps for GL timer queries. Timestamps are written into pages of a
//! wgpu timestamp query set, resolved into a buffer just before the commands
//! that wrote them are submitted, and read back with `map_async`, so results
//! arrive without the CPU waiting for the GPU. Pages and their buffers are
//! reused once read back.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};

use super::{wgpu, Gpu};

const PAGE_SIZE: u32 = 256;
const MAX_FREE_PAGES: usize = 16;

/// Where a timestamp can be written, from the device's features.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimestampMode {
    /// `TIMESTAMP_QUERY_INSIDE_PASSES`: written in place, inside a render
    /// pass or between passes.
    InsidePasses,
    /// `TIMESTAMP_QUERY_INSIDE_ENCODERS`: written between passes; an open
    /// render pass is ended first.
    Encoder,
    /// `TIMESTAMP_QUERY` only: an open render pass is ended and the
    /// timestamp is the end-of-pass write of an empty compute pass.
    PassBoundary,
}

impl TimestampMode {
    pub fn from_features(f: wgpu::Features) -> Option<Self> {
        use wgpu::Features as F;
        if !f.contains(F::TIMESTAMP_QUERY) {
            None
        } else if f.contains(F::TIMESTAMP_QUERY_INSIDE_PASSES | F::TIMESTAMP_QUERY_INSIDE_ENCODERS) {
            Some(TimestampMode::InsidePasses)
        } else if f.contains(F::TIMESTAMP_QUERY_INSIDE_ENCODERS) {
            Some(TimestampMode::Encoder)
        } else {
            Some(TimestampMode::PassBoundary)
        }
    }
}

struct Page {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
}

/// The values of one use of a page, set once its readback finishes (`None`
/// if the readback failed).
#[derive(Default)]
struct PageValues {
    submitted: AtomicBool,
    values: OnceLock<Option<Vec<u64>>>,
}

/// A timestamp written into the command stream.
#[derive(Clone)]
pub struct Stamp {
    page: Arc<PageValues>,
    index: u32,
}

impl std::fmt::Debug for Stamp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Stamp({})", self.index)
    }
}

struct Recording {
    page: Page,
    used: u32,
    values: Arc<PageValues>,
}

const MAP_PENDING: u8 = 0;
const MAP_OK: u8 = 1;
const MAP_FAILED: u8 = 2;

struct InFlight {
    page: Page,
    used: u32,
    values: Arc<PageValues>,
    status: Arc<AtomicU8>,
    submission: Option<wgpu::SubmissionIndex>,
}

pub(crate) struct Timers {
    mode: TimestampMode,
    /// `(period * 2^24)` rounded: ticks to nanoseconds in 40.24 fixed point.
    period_fixed: u128,
    free: Vec<Page>,
    /// Pages written by the commands not yet submitted; the last one takes
    /// new timestamps.
    recording: Vec<Recording>,
    in_flight: VecDeque<InFlight>,
    /// Set when a result had to be made up (failed readback, counter going
    /// backwards); cleared by `GL_GPU_DISJOINT_EXT`.
    disjoint: bool,
}

enum Ticks {
    Pending,
    Ready(u64),
    Lost,
}

impl Gpu {
    pub fn timestamp_mode(&self) -> Option<TimestampMode> {
        TimestampMode::from_features(self.features)
    }

    fn timers(&mut self) -> Option<&mut Timers> {
        if self.timers.is_none() {
            let mode = self.timestamp_mode()?;
            let period = self.dev.queue.get_timestamp_period() as f64;
            self.timers = Some(Timers {
                mode,
                period_fixed: (period * (1u64 << 24) as f64).round() as u128,
                free: Vec::new(),
                recording: Vec::new(),
                in_flight: VecDeque::new(),
                disjoint: false,
            });
        }
        self.timers.as_mut()
    }

    fn new_timer_page(&self) -> Page {
        let size = PAGE_SIZE as u64 * wgpu::QUERY_SIZE as u64;
        Page {
            set: self.dev.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("gl-wgpu timer queries"),
                ty: wgpu::QueryType::Timestamp,
                count: PAGE_SIZE,
            }),
            resolve: self.dev.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: self.dev.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }

    /// Records a timestamp at the current point of the command stream:
    /// once everything recorded before it has finished on the GPU. `None`
    /// if the device cannot write timestamps.
    pub fn write_timestamp(&mut self) -> Option<Stamp> {
        let full = self.timers()?.recording.last().is_none_or(|r| r.used == PAGE_SIZE);
        if full {
            let page = match self.timers.as_mut().unwrap().free.pop() {
                Some(p) => p,
                None => self.new_timer_page(),
            };
            self.timers.as_mut().unwrap().recording.push(Recording {
                page,
                used: 0,
                values: Arc::default(),
            });
        }
        let timers = self.timers.as_mut().unwrap();
        let mode = timers.mode;
        let r = timers.recording.last_mut().unwrap();
        let index = r.used;
        r.used += 1;
        let set = r.page.set.clone();
        let stamp = Stamp {
            page: r.values.clone(),
            index,
        };
        match mode {
            TimestampMode::InsidePasses => match self.pass.as_mut() {
                Some(pass) => pass.write_timestamp(&set, index),
                None => self.encoder().write_timestamp(&set, index),
            },
            TimestampMode::Encoder => {
                self.end_pass();
                self.encoder().write_timestamp(&set, index);
            }
            TimestampMode::PassBoundary => {
                self.end_pass();
                let _pass = self.encoder().begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: &set,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(index),
                    }),
                });
            }
        }
        Some(stamp)
    }

    /// Resolves the pages written by the open encoder into their readback
    /// buffers. Called by `submit` with no render pass open.
    pub(super) fn resolve_timestamps(&mut self) {
        let Some(timers) = self.timers.as_mut() else { return };
        if timers.recording.is_empty() {
            return;
        }
        let recording = std::mem::take(&mut timers.recording);
        let encoder = self.encoder();
        for r in &recording {
            let bytes = r.used as u64 * wgpu::QUERY_SIZE as u64;
            encoder.resolve_query_set(&r.page.set, 0..r.used, &r.page.resolve, 0);
            encoder.copy_buffer_to_buffer(&r.page.resolve, 0, &r.page.readback, 0, bytes);
        }
        self.timers.as_mut().unwrap().recording = recording;
    }

    /// Starts reading back the pages resolved by the submission `index`.
    pub(super) fn timestamps_submitted(&mut self, index: Option<wgpu::SubmissionIndex>) {
        let Some(timers) = self.timers.as_mut() else { return };
        for r in timers.recording.drain(..) {
            r.values.submitted.store(true, Ordering::Release);
            let status = Arc::new(AtomicU8::new(MAP_PENDING));
            let s = status.clone();
            let bytes = r.used as u64 * wgpu::QUERY_SIZE as u64;
            r.page.readback.slice(..bytes).map_async(wgpu::MapMode::Read, move |res| {
                s.store(if res.is_ok() { MAP_OK } else { MAP_FAILED }, Ordering::Release);
            });
            timers.in_flight.push_back(InFlight {
                page: r.page,
                used: r.used,
                values: r.values,
                status,
                submission: index.clone(),
            });
        }
    }

    /// Takes the values of pages whose readback has finished, oldest first,
    /// without waiting.
    fn collect_timestamps(&mut self) {
        let Some(timers) = self.timers.as_mut() else { return };
        while let Some(f) = timers.in_flight.front() {
            let status = f.status.load(Ordering::Acquire);
            if status == MAP_PENDING {
                break;
            }
            let f = timers.in_flight.pop_front().unwrap();
            let bytes = f.used as u64 * wgpu::QUERY_SIZE as u64;
            let values = if status == MAP_OK {
                match f.page.readback.slice(..bytes).get_mapped_range() {
                    Ok(data) => Some(data.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()),
                    Err(_) => None,
                }
            } else {
                None
            };
            if values.is_none() {
                timers.disjoint = true;
            }
            let _ = f.values.values.set(values);
            if status == MAP_OK {
                f.page.readback.unmap();
                if timers.free.len() < MAX_FREE_PAGES {
                    timers.free.push(f.page);
                }
            }
        }
    }

    fn stamp_ticks(&mut self, s: &Stamp, wait: bool) -> Ticks {
        let lookup = |s: &Stamp| match s.page.values.get() {
            None => Ticks::Pending,
            Some(None) => Ticks::Lost,
            Some(Some(v)) => Ticks::Ready(v[s.index as usize]),
        };
        if let t @ (Ticks::Ready(_) | Ticks::Lost) = lookup(s) {
            return t;
        }
        if !s.page.submitted.load(Ordering::Acquire) {
            self.submit();
        }
        let _ = self.poll_device(wgpu::PollType::Poll);
        self.collect_timestamps();
        if !wait {
            return lookup(s);
        }
        loop {
            if let t @ (Ticks::Ready(_) | Ticks::Lost) = lookup(s) {
                return t;
            }
            let timers = self.timers.as_ref().unwrap();
            let Some(f) = timers.in_flight.iter().find(|f| Arc::ptr_eq(&f.values, &s.page)) else {
                return Ticks::Lost;
            };
            let submission_index = f.submission.clone();
            let _ = self.poll_device(wgpu::PollType::Wait {
                submission_index,
                timeout: None,
            });
            self.collect_timestamps();
        }
    }

    fn ticks_to_ns(&self, ticks: u64) -> u64 {
        let p = self.timers.as_ref().map_or(1 << 24, |t| t.period_fixed);
        ((ticks as u128 * p) >> 24).min(u64::MAX as u128) as u64
    }

    /// Nanoseconds between two timestamps, or `None` while the GPU has not
    /// produced them (with `wait`, blocks until it has). Polling submits the
    /// commands that write them if they are still being recorded.
    pub fn elapsed_ns(&mut self, begin: &Stamp, end: &Stamp, wait: bool) -> Option<u64> {
        let e = match self.stamp_ticks(end, wait) {
            Ticks::Pending => return None,
            Ticks::Lost => return Some(0),
            Ticks::Ready(t) => t,
        };
        let b = match self.stamp_ticks(begin, true) {
            Ticks::Ready(t) => t,
            _ => return Some(0),
        };
        if e < b {
            self.timers.as_mut().unwrap().disjoint = true;
            return Some(0);
        }
        Some(self.ticks_to_ns(e - b))
    }

    /// The GPU time of a timestamp in nanoseconds, as `elapsed_ns`.
    pub fn timestamp_ns(&mut self, s: &Stamp, wait: bool) -> Option<u64> {
        match self.stamp_ticks(s, wait) {
            Ticks::Pending => None,
            Ticks::Lost => Some(0),
            Ticks::Ready(t) => Some(self.ticks_to_ns(t)),
        }
    }

    /// The GPU time once all work recorded so far has finished; waits for it.
    pub fn current_timestamp_ns(&mut self) -> u64 {
        match self.write_timestamp() {
            Some(s) => self.timestamp_ns(&s, true).unwrap_or(0),
            None => 0,
        }
    }

    /// Returns and clears the disjoint flag.
    pub fn take_timer_disjoint(&mut self) -> bool {
        self.timers.as_mut().is_some_and(|t| std::mem::take(&mut t.disjoint))
    }
}
